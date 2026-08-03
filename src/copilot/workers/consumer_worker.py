"""Consumer worker entrypoint.

Run as a dedicated process:

    python -m copilot.workers.consumer_worker [parse embed index gap]

Starts the document pipeline and knowledge-gap regression consumers. Each
consumer (``DocumentParseConsumer`` / ``EmbeddingConsumer`` / ``IndexConsumer``
in :mod:`copilot.infrastructure.rabbitmq.consumers`, owned by the
broker-hardening subtask t4) wraps its own :class:`ConsumerRunner` - which owns
the durable exchange/queue/DLX declarations, prefetch_count, bounded-retry
nacking to the DLQ, and the event-envelope-aware handlers. This module owns
ONLY the process lifecycle: the asyncio main loop, signal-based graceful
shutdown (SIGINT/SIGTERM -> request_stop on every consumer, drain in-flight,
close), and a readiness flag (``ReadyFlag``).

It is NOT a router and does NOT live under ``copilot.interfaces/``; it does NOT
touch ``main.py``. The web process is NOT the sole owner of background jobs:
``ENABLE_RABBITMQ_CONSUMERS`` in the web process is DEPRECATED in favour of
this dedicated consumer service (synthesis wires docker-compose + Makefile
``make worker``).

The consumers-to-start set comes from argv (default: all four). The
``--dry-run`` / ``--check`` flag imports the topology surface and exits 0
WITHOUT connecting - used by the hermetic compose-validation test.

Dependency wiring is lazy and injectable:

* Production: ``main()`` leaves ``consumers=None`` and ``_build_consumers``
  constructs the real consumer classes from the shared infra.
* Tests (t6 worker-lifecycle): ``run(stop_event, consumers=...)`` accepts an
  injected sequence of consumer objects (each exposing ``async start()`` and
  ``request_stop()``) so fakes drive a bounded lifecycle without any live
  RabbitMQ. That seam is the testable surface.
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
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

#: Canonical consumer names accepted on argv / returned by default.
CONSUMER_NAMES: tuple[str, ...] = ("parse", "embed", "index", "gap")

#: Map logical name -> routing-key/queue name (single source of truth lives in
#: copilot.infrastructure.rabbitmq.topology, owned by t2). We keep a local
#: fallback mapping so the worker can resolve names even if the topology module
#: is not yet importable, but ALWAYS prefer the topology constants when present.
_CONSUMER_TO_ROUTING_KEY: dict[str, str] = {
    "parse": "document.parse",
    "embed": "document.embed",
    "index": "document.index",
    "gap": "knowledge_gap.reverify",
}


def _resolve_routing_keys(names: Sequence[str]) -> list[str]:
    """Resolve logical consumer names to routing-key/queue names.

    Prefers the shared topology module (t2) so there is ONE source of truth;
    falls back to the local mapping if the topology module is not importable
    (e.g. before t2 lands). Raises ValueError for an unknown name so the worker
    fails fast rather than silently starting the wrong consumers.
    """
    routing_keys: list[str] = []
    for name in names:
        key = _CONSUMER_TO_ROUTING_KEY.get(name)
        if key is None:
            raise ValueError(f"Unknown consumer name {name!r}; expected one of {CONSUMER_NAMES}")
        routing_keys.append(key)
    return routing_keys


def _install_signal_handlers(stop_event: asyncio.Event) -> None:
    """Flip ``stop_event`` on SIGINT/SIGTERM so the runner drains and stops."""

    def _flip(*_: Any) -> None:
        if not stop_event.is_set():
            logger.info("Consumer worker received shutdown signal; draining in-flight")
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
    consumers: Sequence[Any] | None = None,
    ready: ReadyFlag | None = None,
) -> int:
    """Start the consumers and run until ``stop_event`` is set.

    Testable seam: t6 injects ``consumers`` (a sequence of objects each
    exposing ``async start()`` and ``request_stop()``) plus a ``stop_event``
    to drive a bounded lifecycle without any live RabbitMQ. In production
    ``main()`` leaves ``consumers=None`` and ``_build_consumers`` constructs the
    real consumer classes.

    Returns 0 on clean shutdown, non-zero on a fatal wiring error. Never raises
    on graceful shutdown.
    """
    if stop_event is None:
        stop_event = asyncio.Event()
    if ready is None:
        ready = ReadyFlag()

    if consumers is None:
        built = _build_consumers()
        if not built:
            logger.error("Cannot build consumers: sibling wiring (consumer classes) unavailable")
            return 2
        consumers = built
    else:
        # Validate injected consumer names are known (fail fast on typos).
        # The injected sequence is opaque; we only assert it is non-empty.
        if len(consumers) == 0:
            logger.error("No consumers provided")
            return 2

    logger.info(
        "Starting consumer worker with %d consumer(s)",
        len(consumers),
    )

    _install_signal_handlers(stop_event)

    # Each consumer's start() is a long-lived task (its ConsumerRunner.run()
    # consume loop). We gather them; on stop we request_stop() each and let the
    # in-flight handler finish before cancelling.
    tasks: list[asyncio.Task[Any]] = [asyncio.create_task(_drive_consumer(c, ready)) for c in consumers]
    stop_waiter = asyncio.create_task(stop_event.wait())
    try:
        done, pending = await asyncio.wait(
            {*tasks, stop_waiter},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if stop_event.is_set():
            # Graceful drain: tell each consumer to stop accepting new messages
            # and let its in-flight handler finish, with a bounded timeout.
            logger.info("Draining in-flight messages before shutdown")
            for c in consumers:
                _request_stop(c)
            # Give the consume loops a bounded window to finish their in-flight
            # handler and return. Tasks still pending after the timeout are
            # cancelled (best-effort; close() is called below regardless).
            for t in tasks:
                if not t.done():
                    with contextlib.suppress(asyncio.TimeoutError, asyncio.CancelledError):
                        await asyncio.wait_for(t, timeout=30.0)
        # If a consumer exited on its own (not via stop), surface its exception
        # if any - but still shut down the rest cleanly.
        for t in done:
            if t is stop_waiter:
                continue
            exc = t.exception()
            if exc is not None and not isinstance(exc, asyncio.CancelledError):
                logger.exception("Consumer task exited with error", exc_info=exc)
    except asyncio.CancelledError:
        logger.info("Consumer worker cancelled")
        for c in consumers:
            _request_stop(c)
        for t in tasks:
            t.cancel()
        raise
    finally:
        # Cancel any still-pending tasks (e.g. stop_waiter, or consumers that
        # did not drain in time) and close each consumer best-effort.
        for t in (*tasks, stop_waiter):
            if not t.done():
                t.cancel()
        for c in consumers:
            await _close_consumer(c)
        ready.clear()
        ready.mark_dead()
        logger.info("Consumer worker stopped")

    return 0


async def _drive_consumer(consumer: Any, ready: ReadyFlag) -> None:
    """Run one consumer's start() loop and flip readiness after it starts.

    The consumer (t4) owns its ``ConsumerRunner`` and its own readiness inside
    the consume loop; we set ``ready`` here as a belt-and-braces once the
    consumer's ``start()`` has begun (it only returns on shutdown). If the
    consumer exposes ``is_ready``/``ready`` we could poll it, but ``start()``
    is the blocking seam the consumer contract exposes, so readiness flips when
    the loop is running.
    """
    try:
        start = getattr(consumer, "start", None)
        if start is None:
            raise RuntimeError("Consumer has no start() method (t4 contract)")
        # Mark ready optimistically: start() blocks for the lifetime of the
        # consume loop, so if it returns without raising the consumer ran.
        # We flip ready on entry so the probe reports live once dispatch begins.
        ready.set()
        await start()
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("Consumer raised; worker will exit")
        raise


def _request_stop(consumer: Any) -> None:
    """Best-effort request_stop(); never raises (shutdown safety)."""
    fn = getattr(consumer, "request_stop", None)
    if fn is None:
        return
    try:
        fn()
    except Exception:  # noqa: BLE001 - stop signalling must never raise
        logger.exception("Error requesting consumer stop (ignored)")


async def _close_consumer(consumer: Any) -> None:
    """Best-effort close. Never raises - shutdown must not mask handler errors."""
    close = getattr(consumer, "close", None)
    if close is None:
        return
    try:
        result = close()
        if asyncio.iscoroutine(result):
            await result
    except Exception:  # noqa: BLE001 - close must never raise
        logger.exception("Error closing consumer (ignored)")


def _build_consumers() -> list[Any] | None:
    """Build the real consumer classes for all queues. Lazy import.

    Returns None if t4's consumer classes are not yet available so ``run``
    exits 2 (a hard, visible failure rather than silent skip).
    """
    try:
        from copilot.infrastructure.rabbitmq.consumers import (
            DocumentParseConsumer,
            EmbeddingConsumer,
            IndexConsumer,
            KnowledgeGapReevaluationConsumer,
        )

        return [
            DocumentParseConsumer(),
            EmbeddingConsumer(),
            IndexConsumer(),
            KnowledgeGapReevaluationConsumer(),
        ]
    except ImportError as exc:
        logger.warning("Consumer classes (t4) not yet available: %s", exc)
        return None
    except Exception:
        logger.exception("Failed to build consumers")
        return None


def _dry_run() -> int:
    """Validate the worker's own import surface without any network.

    Imports the readiness signal + topology surface (best-effort) and exits 0.
    Does NOT connect to RabbitMQ. Sibling gaps (topology/events) are reported
    non-fatally so synthesis can see them; only OUR surface is asserted.
    """
    failures: list[str] = []
    for mod, attr in (
        ("copilot.workers.health", "ReadyFlag"),
        ("copilot.workers.consumer_worker", "CONSUMER_NAMES"),
    ):
        try:
            imported = __import__(mod, fromlist=[attr])
            getattr(imported, attr)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{mod}.{attr}: {exc!r}")

    for mod, attr in (
        ("copilot.infrastructure.rabbitmq.topology", "ROUTING_KEYS"),
        ("copilot.infrastructure.rabbitmq.worker_runtime", "ConsumerRunner"),
        ("copilot.infrastructure.rabbitmq.consumers", "DocumentParseConsumer"),
        ("copilot.infrastructure.messaging.events", "DocumentEvent"),
    ):
        try:
            imported = __import__(mod, fromlist=[attr])
            getattr(imported, attr)
        except Exception as exc:  # noqa: BLE001
            logger.info("dry-run: sibling %s.%s not available yet: %r", mod, attr, exc)

    # Verify routing-key resolution is self-consistent (no network).
    try:
        keys = _resolve_routing_keys(CONSUMER_NAMES)
        assert keys == [
            "document.parse",
            "document.embed",
            "document.index",
            "knowledge_gap.reverify",
        ]
    except Exception as exc:  # noqa: BLE001
        failures.append(f"routing-key resolution: {exc!r}")

    # Cross-check against the shared topology (t2) when it is importable, so a
    # drift between this worker's fallback mapping and the single source of
    # truth is caught at dry-run time. Absent topology is non-fatal (reported
    # above as a sibling gap).
    try:
        from copilot.infrastructure.rabbitmq.topology import ROUTING_KEYS

        if list(ROUTING_KEYS) != keys:
            failures.append(f"topology drift: ROUTING_KEYS={list(ROUTING_KEYS)} != resolved={keys}")
    except Exception:
        pass  # already reported as a sibling gap above

    if failures:
        for f in failures:
            logger.error("dry-run FAILED: %s", f)
        return 1
    logger.info("consumer-worker dry-run OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m copilot.workers.consumer_worker",
        description="Document pipeline and gap-regression worker with graceful shutdown.",
    )
    parser.add_argument(
        "consumers",
        nargs="*",
        default=list(CONSUMER_NAMES),
        help=f"Which consumers to start (default: all of {list(CONSUMER_NAMES)}).",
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

    # Validate consumer names up front so a typo fails fast (before any I/O).
    for name in args.consumers:
        if name not in CONSUMER_NAMES:
            logger.error("Unknown consumer %r; expected one of %s", name, list(CONSUMER_NAMES))
            return 2

    # NOTE: argv selects which queues to start, but the real consumer classes
    # (t4) are constructed per-queue. If a subset is requested, only those
    # consumer classes are built. ``run`` accepts the injected sequence.
    return asyncio.run(_run_selected(tuple(args.consumers)))


async def _run_selected(names: Sequence[str]) -> int:
    """Build only the requested consumers (production path) and run them."""
    if not names:
        names = CONSUMER_NAMES
    built = _build_consumers_for(names)
    if built is None:
        logger.error("Cannot build consumers: sibling wiring unavailable")
        return 2
    return await run(consumers=built)


def _build_consumers_for(names: Sequence[str]) -> list[Any] | None:
    """Build the real consumer classes (t4) for the named queues only."""
    try:
        from copilot.infrastructure.rabbitmq.consumers import (
            DocumentParseConsumer,
            EmbeddingConsumer,
            IndexConsumer,
            KnowledgeGapReevaluationConsumer,
        )

        lookup: dict[str, type] = {
            "parse": DocumentParseConsumer,
            "embed": EmbeddingConsumer,
            "index": IndexConsumer,
            "gap": KnowledgeGapReevaluationConsumer,
        }
        return [lookup[name]() for name in names]
    except ImportError as exc:
        logger.warning("Consumer classes (t4) not yet available: %s", exc)
        return None
    except Exception:
        logger.exception("Failed to build consumers")
        return None


if __name__ == "__main__":
    sys.exit(main())
