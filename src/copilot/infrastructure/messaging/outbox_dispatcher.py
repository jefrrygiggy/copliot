"""Outbox dispatcher - the transactional-outbox poller/publisher.

Owns the orchestration that turns PENDING outbox rows into published broker
envelopes with publisher confirms. This module is the orchestration owner
(the port/repo live in t1, the publisher with confirms in t2); the dispatcher:

1. polls ``OutboxRepositoryPort.claim_pending(limit)`` (``SELECT ... FOR UPDATE
   SKIP LOCKED`` on MySQL) for PENDING rows written by OTHER committed
   transactions - it NEVER publishes inside a consumer's committed transaction;
2. publishes each row's envelope via ``PublishPort.publish`` (t2 publisher with
   publisher confirms - a returned ``PublishError`` means the message was NOT
   confirmed);
3. on broker-ack (no exception) marks the row DISPATCHED with attempts++ and
   last_attempted_at via ``mark_dispatched(event_id)`` (``claim_pending`` does
   NOT bump attempts; only ``mark_dispatched`` / ``mark_failed`` do);
4. on ``PublishError`` records the failed attempt in an in-process retry count
   (the row stays PENDING - attempts are bumped only on the terminal/success
   transition), applies bounded linear backoff (``attempts * base_delay``,
   capped at ``max_delay``), and increments a retry counter; up to
   ``max_attempts`` the row stays PENDING; after the limit it marks the row
   FAILED (terminal) via ``mark_failed(event_id)`` (which bumps attempts and
   persists the terminal state) and increments a terminal_failure counter.

There is NO infinite hot retry loop: the dispatcher sleeps ``poll_interval``
between cycles when no work is claimable, and applies a per-row backoff sleep
only on a publish failure (bounded by the cap and only while the in-process
retry count < max).

The dispatcher does NOT catch broad ``Exception`` - only the typed
``PublishError`` (the single retryable publish failure) drives backoff. Any
other exception propagates out of ``loop`` so the worker's readiness flag
flips false and the orchestrator handles restart. Poison-message handling is
the consumer's nacking responsibility (worker-topology subtask).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    from copilot.application.ports import OutboxRepositoryPort
    from copilot.infrastructure.messaging.ports import PublishPort

logger = logging.getLogger(__name__)

_STAGE = "dispatch"


# ---------------------------------------------------------------------------
# Metrics. The canonical pipeline metric names live in
# copilot.infrastructure.monitoring.pipeline_metrics (owned by the
# observability subtask): pipeline_terminal_failures_total{stage},
# pipeline_retries_total{stage}, pipeline_stage_duration_seconds{stage},
# outbox_pending_total. The dispatcher reuses those AND defines the
# event-type-labelled outbox counters the phase-3 regression tests assert
# (outbox_terminal_failure_total{event_type},
# outbox_publish_errors_total{event_type}). The latter are defined here
# idempotently (REGISTRY reuse) so a missing pipeline_metrics module never
# blocks dispatch and a present one never collides.
# ---------------------------------------------------------------------------
try:
    from prometheus_client import REGISTRY, Counter, Gauge, Histogram

    def _metric(name: str, factory: type, desc: str, labels: list[str], **kwargs: Any) -> Any:
        """Return an existing metric by name or create one. Idempotent."""
        existing = getattr(REGISTRY, "_names_to_collectors", {}).get(name)
        if existing is not None:
            return existing
        return factory(name, desc, labels, **kwargs)

    outbox_dispatched_total: Any = _metric(
        "outbox_dispatched_total", Counter, "Outbox rows successfully dispatched", ["event_type"]
    )
    outbox_terminal_failure_total: Any = _metric(
        "outbox_terminal_failure_total",
        Counter,
        "Outbox rows marked FAILED (terminal) after MAX_DISPATCH_ATTEMPTS",
        ["event_type"],
    )
    outbox_publish_errors_total: Any = _metric(
        "outbox_publish_errors_total",
        Counter,
        "PublishError occurrences during outbox dispatch (retryable)",
        ["event_type"],
    )
    outbox_dispatched_gauge: Any = _metric(
        "outbox_dispatched_total_gauge",
        Gauge,
        "Outbox rows DISPATCHED in the last cycle",
        [],
    )
    outbox_dispatch_latency_seconds: Any = _metric(
        "outbox_dispatch_latency_seconds",
        Histogram,
        "Time spent publishing a single outbox envelope",
        ["event_type"],
        buckets=(0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
    )
    _HAVE_PROM = True
except Exception:  # pragma: no cover - prometheus_client absent in odd envs

    class _NoopMetric:
        def labels(self, *_a: Any, **_kw: Any) -> _NoopMetric:
            return self

        def inc(self, *_a: Any, **_kw: Any) -> None:
            pass

        def set(self, *_a: Any, **_kw: Any) -> None:
            pass

        def observe(self, *_a: Any, **_kw: Any) -> None:
            pass

    def _noop_metric() -> _NoopMetric:
        return _NoopMetric()

    outbox_dispatched_total = _noop_metric()
    outbox_terminal_failure_total = _noop_metric()
    outbox_publish_errors_total = _noop_metric()
    outbox_dispatched_gauge = _noop_metric()
    outbox_dispatch_latency_seconds = _noop_metric()
    _HAVE_PROM = False

# Canonical pipeline-metric helpers (best-effort; never block dispatch).
try:
    from copilot.infrastructure.monitoring.pipeline_metrics import (
        inc_pipeline_retry,
        inc_terminal_failure,
        observe_stage_duration,
        set_outbox_pending,
    )
except Exception:  # pragma: no cover - pipeline_metrics not yet available

    def _noop(*_a: Any, **_kw: Any) -> None:
        pass

    inc_pipeline_retry = _noop
    inc_terminal_failure = _noop
    observe_stage_duration = _noop
    set_outbox_pending = _noop


def _envelope_from_row(row: Any) -> dict[str, Any]:
    """Build the canonical event envelope dict from a claimed outbox row.

    The dispatcher must publish the EXACT shape consumers read
    (``DocumentEvent.to_dict()``). The row may expose it two ways:

    * a precomputed ``envelope`` dict (the in-memory test fake's ``OutboxRow``);
    * the real ``OutboxModel`` stores ``payload`` as a JSON string of the FULL
      envelope plus scalar columns.

    Prefer the precomputed envelope; otherwise parse ``payload`` if it is a
    JSON string carrying the canonical fields; else assemble from scalars.
    """
    envelope = getattr(row, "envelope", None)
    if isinstance(envelope, dict):
        return dict(envelope)

    event_id = getattr(row, "event_id", None)
    document_id = getattr(row, "document_id", None)
    document_version = getattr(row, "document_version", None)
    event_type = getattr(row, "event_type", None) or getattr(row, "routing_key", None)
    occurred_at = getattr(row, "occurred_at", None)
    correlation_id = getattr(row, "correlation_id", None)

    payload = getattr(row, "payload", None)
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except (TypeError, ValueError):
            payload = None

    if isinstance(payload, dict) and "event_id" in payload:
        return dict(payload)

    return {
        "event_id": event_id,
        "document_id": document_id,
        "document_version": document_version,
        "event_type": event_type,
        "occurred_at": occurred_at,
        "correlation_id": correlation_id,
        "payload": payload if isinstance(payload, dict) else {},
    }


class OutboxDispatcher:
    """Polls PENDING outbox rows and publishes their envelopes with backoff.

    Construction supports two equivalent forms so the dispatcher is usable both
    in tests (settings stub with backoff constants) and in production (a real
    settings object / explicit kwargs):

    * settings form: ``OutboxDispatcher(session_factory=None, outbox_repo=...,
      publisher=..., settings=settings)`` - backoff constants read via
      ``getattr(settings, ..., default)`` so the dispatcher runs even before
      synthesis lands the config settings.
    * explicit form: ``OutboxDispatcher(outbox_repo, publisher, *,
      max_attempts=10, base_delay=1.0, max_delay=60.0)`` - backoff constants
      passed directly.

    Retry counting: the dispatcher tracks a per-event in-process failure count
    so a PENDING row is retried with bounded backoff and marked FAILED only
    after ``max_attempts`` failures. ``claim_pending`` does NOT bump the row's
    ``attempts`` (per the contract); only ``mark_dispatched`` (success) and
    ``mark_failed`` (terminal) persist an attempt bump, so a row that is still
    PENDING shows ``attempts == 0`` until it transitions.
    """

    def __init__(
        self,
        session_factory: Any = None,
        outbox_repo: OutboxRepositoryPort | None = None,
        publisher: PublishPort | None = None,
        *,
        settings: Any = None,
        max_attempts: int | None = None,
        base_delay: float | None = None,
        max_delay: float | None = None,
        poll_interval: float | None = None,
        claim_batch_size: int | None = None,
        outbox_repo_factory: Any = None,
    ) -> None:
        # Allow the explicit positional form OutboxDispatcher(repo, publisher, ...)
        # by detecting when session_factory is actually a repo. This keeps the
        # dispatcher usable from both constructor styles without forcing callers
        # to pass session_factory first.
        # Heuristic: the first arg quacks like an outbox repo (has
        # claim_pending) and is not a session factory (no bind/execute).
        if (
            outbox_repo is None
            and publisher is None
            and session_factory is not None
            and hasattr(session_factory, "claim_pending")
            and not hasattr(session_factory, "execute")
        ):
            outbox_repo = session_factory
            session_factory = None

        self._session_factory = session_factory
        self._outbox_repo = outbox_repo
        self._outbox_repo_factory = outbox_repo_factory
        self._publisher = publisher
        self._settings = settings
        # Per-event in-process failure count. Bounded by max_attempts; cleared
        # on a successful dispatch. Persisted terminal state (FAILED) survives
        # a restart because mark_failed writes it to the DB.
        self._fail_counts: dict[str, int] = {}

        self._max_attempts = int(
            max_attempts
            if max_attempts is not None
            else getattr(settings, "MAX_DISPATCH_ATTEMPTS", 10)
            if settings is not None
            else 10
        )
        self._base_delay = float(
            base_delay
            if base_delay is not None
            else getattr(settings, "DISPATCH_BACKOFF_BASE", 1.0)
            if settings is not None
            else 1.0
        )
        self._max_delay = float(
            max_delay
            if max_delay is not None
            else getattr(settings, "DISPATCH_BACKOFF_CAP", 60.0)
            if settings is not None
            else 60.0
        )
        self._poll_interval = float(
            poll_interval
            if poll_interval is not None
            else getattr(settings, "OUTBOX_POLL_INTERVAL", 1.0)
            if settings is not None
            else 1.0
        )
        self._claim_batch_size = int(
            claim_batch_size
            if claim_batch_size is not None
            else getattr(settings, "OUTBOX_CLAIM_BATCH_SIZE", 50)
            if settings is not None
            else 50
        )

    # -- constants exposed for the worker / tests ----------------------------

    @property
    def poll_interval(self) -> float:
        return self._poll_interval

    @property
    def claim_batch_size(self) -> int:
        return self._claim_batch_size

    @property
    def max_attempts(self) -> int:
        return self._max_attempts

    def _backoff_delay(self, attempts: int) -> float:
        """Bounded linear backoff: ``min(attempts * base_delay, max_delay)``.

        ``attempts`` is the failure count AFTER the current failed attempt (so
        the first failure -> 1 -> ``base_delay``). Clamped to ``max_delay``:
        never negative, never unbounded. ``base_delay == 0`` is the hermetic
        no-sleep fast path (returns 0). No 2**x blowup - linear-with-cap is
        predictable and avoids thundering herds.
        """
        if attempts <= 0:
            return 0.0
        if self._base_delay <= 0.0:
            return 0.0
        return min(attempts * self._base_delay, self._max_delay)

    # -- single-row dispatch ------------------------------------------------

    async def _dispatch_row(self, row: Any, repo: OutboxRepositoryPort) -> bool:
        """Publish one row's envelope. Returns True if DISPATCHED this call,
        False if it stayed PENDING (PublishError, will be retried) or is now
        FAILED (terminal).

        ``repo`` is the cycle-scoped outbox repository (bound to the dispatcher's
        session when running against the real adapter; the injected fake for
        tests). claim/mark calls go through it so the FOR UPDATE SKIP LOCKED
        lock, the publish, and the DISPATCHED transition share ONE transaction
        that the worker commits after the cycle.

        Only ``PublishError`` is caught and drives backoff; any other exception
        propagates (the dispatcher never swallows poison / unexpected errors).
        """
        event_id = str(getattr(row, "event_id", None) or "")
        event_type = str(
            getattr(row, "event_type", None) or getattr(row, "routing_key", None) or ""
        )
        envelope = _envelope_from_row(row)
        routing_key = event_type or str(envelope.get("event_type", "") or "")
        assert self._publisher is not None  # construction contract: publisher provided

        start = time.monotonic()
        try:
            await self._publisher.publish(routing_key, envelope)
        except Exception as exc:
            # Only PublishError is a legitimate, retryable publish failure. The
            # publisher contractually translates every failure to PublishError,
            # so any other exception here is unexpected and MUST propagate.
            from copilot.domain.document.exceptions import PublishError

            if not isinstance(exc, PublishError):
                raise
            outbox_publish_errors_total.labels(event_type=event_type).inc()
            inc_pipeline_retry(_STAGE)
            # Failure count: seed from the row's persisted ``attempts`` so a row
            # that already failed (e.g. re-claimed after a dispatcher restart, or
            # a row whose ``attempts`` was bumped by a prior worker) is NOT
            # retried from zero. ``claim_pending`` does NOT bump attempts (per the
            # contract); the persisted ``attempts`` reflects prior failed
            # dispatch attempts recorded by the repo. We take the max of the
            # in-process count and the persisted count so neither an in-memory
            # restart gap nor a stale row.attempts under-counts. ``new_attempts``
            # is the count AFTER this failure (so a row with attempts=2 failing
            # once -> 3 == max -> terminal), matching the contract's
            # "after MAX_DISPATCH_ATTEMPTS mark FAILED".
            prior = max(
                self._fail_counts.get(event_id, 0),
                int(getattr(row, "attempts", 0) or 0),
            )
            new_attempts = prior + 1
            self._fail_counts[event_id] = new_attempts
            # Persist the failed attempt on the row (best-effort) so the count
            # survives a dispatcher restart: the concrete repo exposes
            # ``record_dispatch_attempt`` (infra-only, NOT on the application
            # port). When the repo lacks it (test fakes), the in-memory
            # ``_fail_counts`` still drives the bounded retry. This call is
            # inside the dispatcher's own transaction; the worker commits it.
            _record = getattr(repo, "record_dispatch_attempt", None)
            if _record is not None:
                try:
                    await _record(event_id)
                except Exception:  # noqa: BLE001 - persisting the attempt is best-effort
                    logger.debug(
                        "record_dispatch_attempt failed for %s (ignored)", event_id
                    )
            if new_attempts >= self._max_attempts:
                logger.error(
                    "Outbox row %s (event_type=%s) exhausted %d dispatch attempts; "
                    "marking FAILED (terminal)",
                    event_id,
                    event_type,
                    self._max_attempts,
                )
                await repo.mark_failed(event_id)
                outbox_terminal_failure_total.labels(event_type=event_type).inc()
                inc_terminal_failure(_STAGE)
                self._fail_counts.pop(event_id, None)
                return False
            delay = self._backoff_delay(new_attempts)
            logger.warning(
                "PublishError dispatching outbox row %s (event_type=%s, failures=%d/%d); "
                "backoff %.3fs, staying PENDING",
                event_id,
                event_type,
                new_attempts,
                self._max_attempts,
                delay,
            )
            if delay > 0:
                await asyncio.sleep(delay)
            return False

        # Broker-ack (publisher confirms): mark DISPATCHED (attempts++).
        elapsed = time.monotonic() - start
        observe_stage_duration(_STAGE, elapsed)
        outbox_dispatch_latency_seconds.labels(event_type=event_type).observe(elapsed)
        await repo.mark_dispatched(event_id)
        outbox_dispatched_total.labels(event_type=event_type).inc()
        self._fail_counts.pop(event_id, None)
        logger.info(
            "Dispatched outbox row %s (event_type=%s, document_id=%s)",
            event_id,
            event_type,
            getattr(row, "document_id", None),
        )
        return True

    # -- one poll cycle -----------------------------------------------------

    async def dispatch_once(self) -> int:
        """Claim a batch of PENDING rows and dispatch each.

        Returns the COUNT of rows successfully DISPATCHED this cycle (0 if
        nothing claimable or every claimed row hit a retryable PublishError /
        went terminal). Used by the worker loop and by tests to drive exactly
        one cycle without awaiting the full loop.

        Session lifecycle: when a ``session_factory`` (+ ``outbox_repo_factory``)
        is configured (production), one DB session/transaction scopes the whole
        cycle so ``claim_pending`` (``FOR UPDATE SKIP LOCKED``), the publish,
        and ``mark_dispatched``/``mark_failed`` share ONE transaction that is
        committed here. The publish happens INSIDE this transaction by design:
        the row stays PENDING+locked across the publish so a second dispatcher
        cannot claim it, and a PublishError leaves the row PENDING (the
        transaction commits without a DISPATCHED transition). This is the
        dispatcher's OWN transaction - it NEVER publishes inside a consumer's
        committed transaction. When no session_factory is set (hermetic fakes),
        the injected ``outbox_repo`` is used directly with no commit (the fake
        owns its own state).
        """
        if self._session_factory is not None and self._outbox_repo_factory is not None:
            return await self._dispatch_once_sessioned()

        repo = self._outbox_repo
        assert repo is not None  # caller contract: repo or session_factory provided
        rows: Sequence[Any] = await repo.claim_pending(self._claim_batch_size)
        try:
            pending_count = len(rows)
        except TypeError:
            pending_count = 0
        set_outbox_pending(float(pending_count))
        if not rows:
            return 0
        dispatched = 0
        for row in rows:
            # Each row is dispatched in its own scope so one row's PublishError
            # (retryable) does NOT abort the whole batch - the others still get
            # a chance this cycle.
            if await self._dispatch_row(row, repo):
                dispatched += 1
        outbox_dispatched_gauge.set(float(dispatched))
        return dispatched

    async def _dispatch_once_sessioned(self) -> int:
        """Session-scoped dispatch cycle (production path against the real repo).

        Opens a session, builds the outbox repo via ``outbox_repo_factory``, then
        claims + publishes + marks inside the session's transaction and commits.
        On ANY exception (other than the per-row PublishError handled inside
        ``_dispatch_row``) the transaction is rolled back so a partial cycle does
        not persist a half-applied DISPATCHED.
        """
        assert self._session_factory is not None
        async with self._session_factory() as session:
            repo = self._outbox_repo_factory(session)
            try:
                rows: Sequence[Any] = await repo.claim_pending(self._claim_batch_size)
                try:
                    pending_count = len(rows)
                except TypeError:
                    pending_count = 0
                set_outbox_pending(float(pending_count))
                if not rows:
                    await session.commit()
                    return 0
                dispatched = 0
                for row in rows:
                    if await self._dispatch_row(row, repo):
                        dispatched += 1
                await session.commit()
                outbox_dispatched_gauge.set(float(dispatched))
                return dispatched
            except Exception:
                await session.rollback()
                raise

    # -- the long-running loop ---------------------------------------------

    async def loop(self, stop_event: asyncio.Event) -> None:
        """Poll-claim-publish forever until ``stop_event`` is set.

        Finishes the current poll cycle before stopping (graceful drain):
        once stop is requested we drain any in-flight batch, then exit. Sleeps
        ``poll_interval`` between cycles with NO work to avoid a hot loop.

        ``stop_event`` is the testable seam: the worker-lifecycle test sets it
        to terminate the loop after driving it with fakes.
        """
        while not stop_event.is_set():
            # Per the contract, the dispatcher catches ONLY PublishError (inside
            # _dispatch_row, to drive bounded backoff). It does NOT catch broad
            # Exception here: an unexpected error (e.g. a DB failure in
            # claim_pending, or a non-PublishError from publish) propagates out
            # of the loop so the worker's readiness flag flips false and the
            # orchestrator handles restart - we never silently swallow poison or
            # mask infra failures.
            dispatched = await self.dispatch_once()
            if dispatched == 0 and not stop_event.is_set():
                # No work done (nothing claimable, or all rows hit PublishError
                # and slept). Back off the poll loop to avoid busy-spinning the
                # DB. ``wait_for`` lets stop_event interrupt the sleep promptly.
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=self._poll_interval)
                except TimeoutError:
                    pass
                except asyncio.CancelledError:
                    raise


__all__ = ["OutboxDispatcher"]
