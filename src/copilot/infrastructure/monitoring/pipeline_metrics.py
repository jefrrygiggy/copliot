"""Phase-3 pipeline observability metrics (transactional outbox + worker topology).

This is the SINGLE home for the Prometheus instruments the phase-3 reliable
pipeline reports against. The dispatcher (``copilot.infrastructure.messaging.
outbox_dispatcher.OutboxDispatcher``) and the consumer topology
(``copilot.workers.consumer_worker``) import these names so the whole
parse -> embed -> index pipeline is observable end-to-end:

* ``pipeline_stage_duration_seconds{stage}`` Histogram
    Wall-clock duration of a pipeline stage (parse / embed / index / dispatch).
* ``pipeline_retries_total{stage}`` Counter
    Retries triggered by bounded backoff (dispatcher PublishError retries and
    consumer requeue-before-DLQ retries).
* ``pipeline_dlq_total{stage}`` Counter
    Messages that landed in the dead-letter queue after exhausting
    ``MAX_CONSUMER_ATTEMPTS`` (poison messages).
* ``pipeline_terminal_failures_total{stage}`` Counter
    Terminal failures: outbox rows marked FAILED after
    ``MAX_DISPATCH_ATTEMPTS`` AND consumer poison messages routed to the DLQ.
* ``outbox_dispatch_lag_seconds`` Gauge
    Lag between an outbox row's ``occurred_at`` and the moment it is
    dispatched (queue dwell time in the outbox).
* ``outbox_pending_total`` Gauge
    Number of outbox rows still in PENDING (un-dispatched).
* ``stale_events_total`` Counter
    Redelivered events rejected because their ``document_version`` is older
    than the document's current version.
* ``queue_lag_seconds{queue}`` Gauge
    Per-queue consumer lag (oldest unacked message age) - populated by a
    management-API probe owned by the worker subtask.

Idempotency
-----------
``prometheus_client`` raises ``ValueError: Duplicated timeseries`` when the
same metric name is registered twice on the default ``REGISTRY``. The test
suite imports this module from several files and the web process also imports
it; every instrument is therefore created through :func:`_safe` which returns
the existing collector if one with the same name is already registered. This
keeps registration idempotent without weakening the metric definitions.

We deliberately do NOT edit ``copilot.infrastructure.monitoring.metrics`` -
that module is in the dirty worktree and is shared with the RAG metrics. The
synthesis agent may re-export these names from ``metrics.py`` if desired, but
this module owns the authoritative definitions.
"""

from __future__ import annotations

from typing import Any

from prometheus_client import REGISTRY, Counter, Gauge, Histogram

__all__ = [
    "PIPELINE_STAGES",
    "pipeline_stage_duration_seconds",
    "pipeline_retries_total",
    "pipeline_dlq_total",
    "pipeline_terminal_failures_total",
    "outbox_dispatch_lag_seconds",
    "outbox_pending_total",
    "stale_events_total",
    "queue_lag_seconds",
    "observe_stage_duration",
    "inc_pipeline_retry",
    "inc_dlq",
    "inc_terminal_failure",
    "inc_stale_event",
    "set_outbox_pending",
    "set_outbox_dispatch_lag",
    "set_queue_lag",
]

# Stage label values shared across the pipeline instruments. Centralised so a
# typo in a label cannot silently spawn a new series.
PIPELINE_STAGES: tuple[str, ...] = ("parse", "embed", "index", "dispatch")

_DURATION_BUCKETS = (
    0.01,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
    120.0,
)


def _safe(factory: type, name: str, *args: Any, **kwargs: Any) -> Any:
    """Return the already-registered collector for ``name`` if present.

    ``prometheus_client`` registers a new collector at construction time on the
    default ``REGISTRY``. Re-importing this module (which happens when several
    test files each import it, and when the web process also imports it) would
    otherwise raise ``ValueError: Duplicated timeseries``. We look the name up
    first and return the existing collector, falling back to constructing a new
    one. The fallback catches ``ValueError`` defensively in case a concurrent
    import raced the lookup (rare, but the test runner can import in parallel).
    """
    existing = REGISTRY._names_to_collectors.get(name)
    if existing is not None:
        return existing
    try:
        return factory(name, *args, **kwargs)
    except ValueError:
        # Lost a registration race OR the name collides with an externally
        # registered metric; return whatever is now registered.
        return REGISTRY._names_to_collectors.get(name)


# ---------------------------------------------------------------------------
# Instruments
# ---------------------------------------------------------------------------
pipeline_stage_duration_seconds: Histogram = _safe(
    Histogram,
    "pipeline_stage_duration_seconds",
    "Wall-clock duration of a pipeline stage (parse/embed/index/dispatch) in seconds",
    ["stage"],
    buckets=_DURATION_BUCKETS,
)

pipeline_retries_total: Counter = _safe(
    Counter,
    "pipeline_retries_total",
    "Retries triggered by bounded backoff (dispatcher PublishError retries "
    "and consumer requeue-before-DLQ retries)",
    ["stage"],
)

pipeline_dlq_total: Counter = _safe(
    Counter,
    "pipeline_dlq_total",
    "Messages routed to the dead-letter queue after exhausting "
    "MAX_CONSUMER_ATTEMPTS (poison messages)",
    ["stage"],
)

pipeline_terminal_failures_total: Counter = _safe(
    Counter,
    "pipeline_terminal_failures_total",
    "Terminal pipeline failures: outbox rows FAILED after "
    "MAX_DISPATCH_ATTEMPTS and consumer poison messages routed to the DLQ",
    ["stage"],
)

outbox_dispatch_lag_seconds: Gauge = _safe(
    Gauge,
    "outbox_dispatch_lag_seconds",
    "Lag between an outbox row's occurred_at and its dispatch time in seconds",
)

outbox_pending_total: Gauge = _safe(
    Gauge,
    "outbox_pending_total",
    "Number of outbox rows still PENDING (un-dispatched)",
)

stale_events_total: Counter = _safe(
    Counter,
    "stale_events_total",
    "Redelivered events rejected because their document_version is older "
    "than the document's current version",
)

queue_lag_seconds: Gauge = _safe(
    Gauge,
    "queue_lag_seconds",
    "Per-queue consumer lag (oldest unacked message age) in seconds",
    ["queue"],
)


# ---------------------------------------------------------------------------
# Thin convenience wrappers
# ---------------------------------------------------------------------------
# These keep the call sites in the dispatcher / consumers one-liners and
# centralise the label normalisation so a stage name not in PIPELINE_STAGES is
# still recorded (it is a free label, not an enum) but documented.


def observe_stage_duration(stage: str, seconds: float) -> None:
    """Record a stage's wall-clock duration. Negative values are clamped to 0."""
    if seconds < 0:  # pragma: no cover - defensive against clock skew
        seconds = 0.0
    pipeline_stage_duration_seconds.labels(stage=stage).observe(seconds)


def inc_pipeline_retry(stage: str, amount: float = 1.0) -> None:
    pipeline_retries_total.labels(stage=stage).inc(amount)


def inc_dlq(stage: str, amount: float = 1.0) -> None:
    pipeline_dlq_total.labels(stage=stage).inc(amount)
    # A DLQ routing is also a terminal failure: keep the two counters aligned
    # so an alert on terminal_failures catches poison messages too.
    pipeline_terminal_failures_total.labels(stage=stage).inc(amount)


def inc_terminal_failure(stage: str, amount: float = 1.0) -> None:
    pipeline_terminal_failures_total.labels(stage=stage).inc(amount)


def inc_stale_event(amount: float = 1.0) -> None:
    stale_events_total.inc(amount)


def set_outbox_pending(count: float) -> None:
    outbox_pending_total.set(count)


def set_outbox_dispatch_lag(seconds: float) -> None:
    outbox_dispatch_lag_seconds.set(seconds)


def set_queue_lag(queue: str, seconds: float) -> None:
    queue_lag_seconds.labels(queue=queue).set(seconds)
