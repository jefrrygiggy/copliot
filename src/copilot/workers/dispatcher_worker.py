"""Outbox dispatcher worker entrypoint.

Run as a dedicated process:

    python -m copilot.workers.dispatcher_worker

Owns its asyncio main loop, signal-based graceful shutdown
(SIGINT/SIGTERM -> finish current poll cycle, then stop), and a lightweight
readiness flag (``ReadyFlag``). It is NOT a router and does NOT live under
``copilot.interfaces/``; it does NOT touch ``main.py``.

The web process is NOT the sole owner of background jobs: this is the separate
dispatcher service (synthesis wires docker-compose + Makefile ``make dispatcher``).

Dependency wiring is lazy and injectable:

* In production, ``main()`` builds the real ``OutboxDispatcher`` from the shared
  session factory + ``OutboxRepository`` (t1) + ``RabbitMQPublisher`` (t2) +
  ``settings``.
* In tests (t6 worker-lifecycle), ``run(stop_event, dispatcher=...)`` accepts an
  injected dispatcher (or its outbox_repo/publisher/session_factory) so fakes
  drive the loop without any live cloud. That seam is the testable surface.
* ``--dry-run`` / ``--check`` imports topology + the dispatcher class and exits 0
  WITHOUT connecting to anything - used by the hermetic compose-validation test.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import signal
import sys
from typing import TYPE_CHECKING, Any

from copilot.workers.health import ReadyFlag

if TYPE_CHECKING:
    from copilot.infrastructure.messaging.outbox_dispatcher import OutboxDispatcher

logger = logging.getLogger(__name__)


def _install_signal_handlers(stop_event: asyncio.Event) -> None:
    """Flip ``stop_event`` on SIGINT/SIGTERM so the loop drains and exits.

    Uses ``loop.add_signal_handler`` on POSIX and falls back to the default
    ``signal`` handling on Windows (where SIGTERM via add_signal_handler is
    unavailable). On Windows, KeyboardInterrupt (SIGINT) is handled by the
    standard asyncio runner; we additionally register a SIGINT handler that
    flips the event so Ctrl-C triggers a clean drain rather than a hard kill.
    """

    def _flip(*_: Any) -> None:
        if not stop_event.is_set():
            logger.info("Dispatcher worker received shutdown signal; draining current cycle")
            stop_event.set()

    loop = asyncio.get_running_loop()
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, _flip)
    except (NotImplementedError, RuntimeError, AttributeError):
        # Windows / non-main-thread: fall back to the stdlib signal API.
        # SIGTERM may not exist on all platforms; guard each registration.
        for sig_name in ("SIGINT", "SIGTERM"):
            resolved = getattr(signal, sig_name, None)
            if resolved is not None:
                with contextlib.suppress(ValueError, OSError):
                    signal.signal(resolved, lambda *_: _flip())


async def run(
    stop_event: asyncio.Event | None = None,
    *,
    dispatcher: OutboxDispatcher | None = None,
    ready: ReadyFlag | None = None,
) -> int:
    """Run the outbox dispatcher loop until ``stop_event`` is set.

    This is the testable seam: t6 injects a ``dispatcher`` (built from fakes)
    and a ``stop_event`` to drive a bounded lifecycle. In production ``main()``
    leaves ``dispatcher=None`` and builds the real one from shared infra.

    Returns an exit code (0 for clean shutdown, non-zero for a fatal wiring
    error). Never raises on graceful shutdown.
    """
    if stop_event is None:
        stop_event = asyncio.Event()
    if ready is None:
        ready = ReadyFlag()

    if dispatcher is None:
        dispatcher = _build_dispatcher()
        if dispatcher is None:
            # Wiring (t1 repo / t2 publisher) not yet available in this
            # environment. This is a hard failure for the real worker, not a
            # silent skip - the operator must see it.
            logger.error("Cannot build outbox dispatcher: sibling wiring unavailable")
            return 2

    _install_signal_handlers(stop_event)

    logger.info("Starting outbox dispatcher worker")
    try:
        # The first successful poll cycle flips readiness. We cannot await the
        # loop's internal state, so we wrap: set ready after the first cycle by
        # running an initial dispatch_once before entering the steady loop.
        try:
            await dispatcher.dispatch_once()
            ready.set()
        except Exception:
            logger.exception("Initial outbox dispatch cycle failed; readiness stays false")
            # Keep running - transient infra errors should not kill the worker.

        await dispatcher.loop(stop_event)
    except asyncio.CancelledError:
        logger.info("Outbox dispatcher worker cancelled")
        raise
    finally:
        ready.clear()
        ready.mark_dead()
        logger.info("Outbox dispatcher worker stopped")

    return 0


def _build_dispatcher() -> OutboxDispatcher | None:
    """Construct the real OutboxDispatcher from shared infra.

    Imports are lazy so this module imports cleanly even before the sibling
    subtasks (t1 outbox repo/port, t2 publisher/topology) land. Returns None
    if any sibling is missing - ``run`` then returns exit code 2.

    Wiring: the concrete ``OutboxRepository`` (t1) takes an ``AsyncSession`` -
    NOT a session factory - and only flushes (never commits). So the
    dispatcher owns the session lifecycle per poll cycle: it is built with
    ``session_factory`` + ``outbox_repo_factory(session) -> repo``. Each
    ``dispatch_once`` cycle opens a session, builds the repo bound to it,
    claims (FOR UPDATE SKIP LOCKED), publishes (publisher confirms, t2), and
    marks DISPATCHED / FAILED inside ONE transaction that the worker commits
    after the cycle. The publish happens inside the dispatcher's OWN
    transaction (never a consumer's), so a PublishError leaves the row
    PENDING for retry.
    """
    try:
        # Lazy imports so this module imports cleanly before siblings land.
        # rabbitmq_publisher is the module-level singleton (publisher with
        # confirms, t2); if synthesis wires a factory, prefer it via getattr.
        from copilot.config import settings
        from copilot.infrastructure.database.connection import async_session_factory
        from copilot.infrastructure.messaging.outbox_dispatcher import OutboxDispatcher
        from copilot.infrastructure.messaging.ports import PublishPort
        from copilot.infrastructure.rabbitmq.publisher import rabbitmq_publisher
        from copilot.infrastructure.repositories.outbox import OutboxRepository

        publisher: PublishPort = rabbitmq_publisher

        # outbox_repo_factory(session) -> OutboxRepository bound to that session.
        # The dispatcher calls this once per cycle so claim/mark share the
        # cycle's transaction (which the dispatcher commits).
        def _outbox_repo_factory(session: Any) -> OutboxRepository:
            return OutboxRepository(session)

        return OutboxDispatcher(
            session_factory=async_session_factory,
            outbox_repo=None,
            publisher=publisher,
            settings=settings,
            outbox_repo_factory=_outbox_repo_factory,
        )
    except ImportError as exc:
        logger.warning("Sibling wiring not yet available, cannot build dispatcher: %s", exc)
        return None
    except Exception:
        logger.exception("Failed to build outbox dispatcher")
        return None


def _dry_run() -> int:
    """Validate the import + topology surface without any network.

    Imports the dispatcher class, the shared topology module (t2), the events
    module (t1), and the publisher/topology constants - then exits 0. This is
    the path the hermetic compose-validation test uses: it must NOT connect to
    RabbitMQ / MySQL / anything. Returns 0 on success, non-zero on import
    failure (so the test sees the wiring gap).
    """
    failures: list[str] = []
    for mod, attr in (
        ("copilot.infrastructure.messaging.outbox_dispatcher", "OutboxDispatcher"),
        ("copilot.workers.health", "ReadyFlag"),
    ):
        try:
            imported = __import__(mod, fromlist=[attr])
            getattr(imported, attr)
        except Exception as exc:  # noqa: BLE001 - report any import gap
            failures.append(f"{mod}.{attr}: {exc!r}")

    # Sibling-owned topology/events/publisher are imported best-effort: they
    # may not be present yet. We log their absence but do NOT fail the dry run
    # for our OWN surface - the contract is "our entrypoint + dispatcher class
    # import cleanly". A missing sibling is reported so synthesis can see it,
    # but is not fatal to our dry-run (the test asserts our surface; siblings
    # are asserted by their own subtasks).
    for mod, attr in (
        ("copilot.infrastructure.rabbitmq.topology", "ROUTING_KEYS"),
        ("copilot.infrastructure.messaging.events", "DocumentEvent"),
        ("copilot.infrastructure.repositories.outbox", "OutboxRepository"),
        ("copilot.application.ports", "OutboxRepositoryPort"),
    ):
        try:
            imported = __import__(mod, fromlist=[attr])
            getattr(imported, attr)
        except Exception as exc:  # noqa: BLE001 - report sibling gaps non-fatally
            logger.info("dry-run: sibling %s.%s not available yet: %r", mod, attr, exc)

    if failures:
        for f in failures:
            logger.error("dry-run FAILED: %s", f)
        return 1
    logger.info("dispatcher-worker dry-run OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m copilot.workers.dispatcher_worker",
        description="Outbox dispatcher worker (poll PENDING rows, publish with confirms, backoff).",
    )
    parser.add_argument(
        "--dry-run",
        "--check",
        dest="dry_run",
        action="store_true",
        help="Validate imports/topology without connecting to any service; exit 0.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.dry_run:
        return _dry_run()

    return asyncio.run(run())


if __name__ == "__main__":
    sys.exit(main())
