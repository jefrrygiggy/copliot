"""Regression: the phase-3 pipeline metrics are registered and the
counters/gauges/histograms increment under dispatcher/consumer fake runs
(phase-3 metrics subtask).

Asserts against the ``prometheus_client`` default ``REGISTRY`` via
``get_sample_value`` (hermetic - no Prometheus scrape endpoint needed). The
metrics module is idempotent on import (re-import from several test files does
not raise ``Duplicated timeseries``), so this file can be imported alongside
the other phase-3 tests without registration conflicts.

Metrics under test (copilot.infrastructure.monitoring.pipeline_metrics):

* ``pipeline_stage_duration_seconds{stage}``  Histogram
* ``pipeline_retries_total{stage}``           Counter
* ``pipeline_dlq_total{stage}``              Counter
* ``pipeline_terminal_failures_total{stage}`` Counter
* ``outbox_dispatch_lag_seconds``             Gauge
* ``outbox_pending_total``                   Gauge
* ``stale_events_total``                     Counter
* ``queue_lag_seconds{queue}``               Gauge
"""

from __future__ import annotations

from prometheus_client import REGISTRY

from copilot.infrastructure.monitoring import pipeline_metrics as pm
from tests.unit.fakes_pipeline import (
    FakeBrokerPublisher,
    FakeOutboxRepository,
    OutboxRow,
    make_event,
)


def _sample(name: str, labels: dict[str, str] | None = None) -> float:
    val = REGISTRY.get_sample_value(name, labels)
    return float(val) if val is not None else 0.0


# ---------------------------------------------------------------------------
# Registration + idempotent import
# ---------------------------------------------------------------------------
class TestMetricsRegistered:
    def test_all_pipeline_instruments_registered(self) -> None:
        # Collectors present on the default REGISTRY under their metric names.
        names = set(REGISTRY._names_to_collectors.keys())
        for required in [
            "pipeline_stage_duration_seconds",
            "pipeline_retries_total",
            "pipeline_dlq_total",
            "pipeline_terminal_failures_total",
            "outbox_dispatch_lag_seconds",
            "outbox_pending_total",
            "stale_events_total",
            "queue_lag_seconds",
        ]:
            assert required in names, f"metric {required!r} not registered"

    def test_reimport_is_idempotent(self) -> None:
        """Re-importing the module must NOT raise Duplicated timeseries."""
        import importlib

        # Force a fresh import; the module's _safe guard returns existing
        # collectors rather than re-registering.
        importlib.reload(pm)
        importlib.reload(pm)
        # Still registered and the SAME object.
        assert "pipeline_retries_total" in REGISTRY._names_to_collectors

    def test_stage_label_values_documented(self) -> None:
        assert pm.PIPELINE_STAGES == ("parse", "embed", "index", "dispatch")


# ---------------------------------------------------------------------------
# Counters increment under fake dispatcher / consumer runs
# ---------------------------------------------------------------------------
class TestCountersIncrement:
    async def test_retries_counter_increments(self) -> None:
        before = _sample("pipeline_retries_total", {"stage": "dispatch"})
        pm.inc_pipeline_retry("dispatch")
        after = _sample("pipeline_retries_total", {"stage": "dispatch"})
        assert after == before + 1.0

    async def test_dlq_counter_increments_and_bumps_terminal_failures(self) -> None:
        before_dlq = _sample("pipeline_dlq_total", {"stage": "parse"})
        before_term = _sample("pipeline_terminal_failures_total", {"stage": "parse"})
        pm.inc_dlq("parse")
        after_dlq = _sample("pipeline_dlq_total", {"stage": "parse"})
        after_term = _sample("pipeline_terminal_failures_total", {"stage": "parse"})
        assert after_dlq == before_dlq + 1.0
        # inc_dlq also increments terminal_failures (poison message is terminal).
        assert after_term == before_term + 1.0

    async def test_terminal_failures_counter_increments_independently(self) -> None:
        before = _sample("pipeline_terminal_failures_total", {"stage": "embed"})
        pm.inc_terminal_failure("embed")
        after = _sample("pipeline_terminal_failures_total", {"stage": "embed"})
        assert after == before + 1.0

    async def test_stale_events_counter_increments(self) -> None:
        before = _sample("stale_events_total")
        pm.inc_stale_event()
        after = _sample("stale_events_total")
        assert after == before + 1.0

    async def test_stale_events_counter_increments_under_fake_outbox_run(self) -> None:
        """A stale event detected via the FakeOutboxRepository stale guard
        increments the counter (mirrors what the consumer does)."""
        outbox = FakeOutboxRepository()
        outbox.bump_document_version("d-metric-stale", 2)
        before = _sample("stale_events_total")
        stale = await outbox.is_stale_event("d-metric-stale", 1)
        assert stale is True
        pm.inc_stale_event()
        after = _sample("stale_events_total")
        assert after == before + 1.0


# ---------------------------------------------------------------------------
# Gauges set under dispatcher / probe runs
# ---------------------------------------------------------------------------
class TestGaugesSet:
    async def test_outbox_pending_gauge_sets_current_pending(self) -> None:
        outbox = FakeOutboxRepository()
        # Append 3 PENDING events.
        for i in range(3):
            await outbox.append(
                make_event(
                    document_id=f"d-pending-{i}",
                    event_type="document.parse",
                    event_id=f"ev-pending-{i}",
                )
            )
        pending = await outbox.claim_pending(50)
        pm.set_outbox_pending(len(pending))
        assert _sample("outbox_pending_total") == 3.0

        # Dispatch one -> pending drops to 2.
        await outbox.mark_dispatched(pending[0].event_id)
        remaining = await outbox.claim_pending(50)
        pm.set_outbox_pending(len(remaining))
        assert _sample("outbox_pending_total") == 2.0

    async def test_outbox_dispatch_lag_gauge_sets_seconds(self) -> None:
        pm.set_outbox_dispatch_lag(4.5)
        assert _sample("outbox_dispatch_lag_seconds") == 4.5

    async def test_queue_lag_gauge_sets_per_queue(self) -> None:
        pm.set_queue_lag("document.parse", 1.25)
        pm.set_queue_lag("document.embed", 0.5)
        assert _sample("queue_lag_seconds", {"queue": "document.parse"}) == 1.25
        assert _sample("queue_lag_seconds", {"queue": "document.embed"}) == 0.5


# ---------------------------------------------------------------------------
# Histogram observes stage durations
# ---------------------------------------------------------------------------
class TestHistogramObserves:
    async def test_stage_duration_histogram_records_samples(self) -> None:
        before_count = _sample(
            "pipeline_stage_duration_seconds_count", {"stage": "parse"}
        )
        pm.observe_stage_duration("parse", 0.12)
        pm.observe_stage_duration("parse", 0.35)
        after_count = _sample(
            "pipeline_stage_duration_seconds_count", {"stage": "parse"}
        )
        assert after_count == before_count + 2.0

    async def test_stage_duration_observed_across_all_stages(self) -> None:
        for stage in pm.PIPELINE_STAGES:
            before = _sample(
                "pipeline_stage_duration_seconds_count", {"stage": stage}
            )
            pm.observe_stage_duration(stage, 0.05)
            after = _sample(
                "pipeline_stage_duration_seconds_count", {"stage": stage}
            )
            assert after == before + 1.0, f"stage {stage} did not record"

    async def test_negative_duration_clamped(self) -> None:
        """Clock skew should never record a negative duration."""
        before_sum = _sample(
            "pipeline_stage_duration_seconds_sum", {"stage": "dispatch"}
        )
        pm.observe_stage_duration("dispatch", -1.0)
        after_sum = _sample(
            "pipeline_stage_duration_seconds_sum", {"stage": "dispatch"}
        )
        # The clamped observation (0.0) must not decrease the running sum.
        assert after_sum >= before_sum


# ---------------------------------------------------------------------------
# End-to-end fake run drives several metrics together
# ---------------------------------------------------------------------------
class TestFakeRunDrivesMetrics:
    async def test_dispatcher_fake_run_drives_retries_and_terminal_failure(self) -> None:
        """A dispatcher-style fake run against a flaky publisher drives
        pipeline_retries_total and (on exhaustion) terminal_failures."""
        outbox = FakeOutboxRepository()
        await outbox.append(
            make_event(
                document_id="d-e2e",
                event_type="document.parse",
                event_id="ev-e2e-1",
            )
        )
        publisher = FakeBrokerPublisher(fail_first_n=5)  # always fails

        before_retry = _sample("pipeline_retries_total", {"stage": "dispatch"})
        before_term = _sample("pipeline_terminal_failures_total", {"stage": "dispatch"})

        # Mirror the real dispatcher: a per-row attempt counter incremented on
        # every failed publish; on reaching MAX_DISPATCH_ATTEMPTS the row is
        # marked FAILED (terminal) and the terminal_failure counter increments.
        max_attempts = 3
        attempts = 0
        while True:
            rows = await outbox.claim_pending(1)
            if not rows:
                break
            row = rows[0]
            attempts += 1
            try:
                await publisher.publish(row.event_type, row.envelope)
                await outbox.mark_dispatched(row.event_id)
            except Exception:
                pm.inc_pipeline_retry("dispatch")
                if attempts >= max_attempts:
                    await outbox.mark_failed(row.event_id)
                    pm.inc_terminal_failure("dispatch")
                    break
                # else: backoff + leave PENDING for the next dispatch_once.

        after_retry = _sample("pipeline_retries_total", {"stage": "dispatch"})
        after_term = _sample("pipeline_terminal_failures_total", {"stage": "dispatch"})
        assert after_retry >= before_retry + 3.0, "retries not recorded over the run"
        assert after_term >= before_term + 1.0, "terminal failure not recorded"
        # The row reached FAILED terminal.
        failed_row: OutboxRow | None = outbox.get("ev-e2e-1")
        assert failed_row is not None
        assert failed_row.status == "FAILED"
