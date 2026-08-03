"""Regression: publisher failure retries and does not lose the event
(phase-3 mandatory test #2).

Contract (OUTBOX STATE MACHINE + PUBLISHER CONFIRMS):

    The outbox dispatcher polls PENDING rows, publishes the envelope, and on
    broker-ack marks DISPATCHED with attempts++ and last_attempted_at. On
    PublishError it applies bounded exponential backoff and leaves the row
    PENDING up to MAX_DISPATCH_ATTEMPTS, after which it marks FAILED (terminal)
    and increments a terminal_failure counter. A returned PublishError means
    the message was NOT confirmed and the row stays PENDING.

This file drives the REAL
:class:`copilot.infrastructure.messaging.outbox_dispatcher.OutboxDispatcher`
against the real :class:`OutboxRepository` (in-memory SQLite via the shared
conftest) and a :class:`FakeBrokerPublisher` (flaky, no live RabbitMQ).

What this test proves
---------------------
1. A flaky publisher that fails the first N publishes then succeeds: the
   outbox row stays PENDING (never lost) across failures, ``attempts``
   increments per failed attempt, and on the successful publish the row
   becomes DISPATCHED.
2. The event is NEVER lost: the row remains in the table for every failure.
3. After ``MAX_DISPATCH_ATTEMPTS`` the row becomes FAILED (terminal) and a
   terminal_failure counter increments.
4. Backoff is bounded by the configured cap (no real wall-clock sleep: the
   fake settings set base=cap=0).

Hermeticity
-----------
Fully hermetic: in-memory SQLite + FakeBrokerPublisher. No live RabbitMQ.
"""

from __future__ import annotations

from dataclasses import dataclass

from prometheus_client import REGISTRY

from copilot.domain.document.outbox import OutboxStatus
from copilot.infrastructure.messaging.outbox_dispatcher import OutboxDispatcher
from copilot.infrastructure.repositories.document import DocumentRepository
from copilot.infrastructure.repositories.outbox import OutboxRepository
from tests.unit.fakes_pipeline import FakeBrokerPublisher, make_event


# ---------------------------------------------------------------------------
# Settings stub: the dispatcher reads backoff / limit constants via getattr.
# ---------------------------------------------------------------------------
@dataclass
class _DispatcherSettings:
    MAX_DISPATCH_ATTEMPTS: int = 3
    OUTBOX_POLL_INTERVAL: float = 0.0
    OUTBOX_CLAIM_BATCH_SIZE: int = 50
    DISPATCH_BACKOFF_BASE: float = 0.0  # hermetic: no real sleeps
    DISPATCH_BACKOFF_CAP: float = 0.0


async def _seed_document(db_session, doc_id: str, version: int = 1) -> None:
    """Insert a documents row so the outbox FK is satisfiable."""
    from copilot.application.document.dto import DocumentDTO
    from copilot.domain.document.entities import DocumentStatus

    dto = DocumentDTO(
        id=doc_id,
        title="Dispatcher Doc",
        filename="d.txt",
        object_key=f"docs/{doc_id}",
        file_size=4,
        file_type="txt",
        document_hash=f"h-{doc_id}",
        upload_user_id="",
        status=DocumentStatus.UPLOADING.value,
        version=version,
        retry_count=0,
        created_at=None,
    )
    await DocumentRepository(db_session).create(dto)
    await db_session.commit()


async def _dispatched_count(stage: str = "dispatch") -> float:
    return float(REGISTRY.get_sample_value("pipeline_terminal_failures_total", {"stage": stage}) or 0.0)


# ---------------------------------------------------------------------------
# Recoverable publish: row stays PENDING across failures, DISPATCHED on success
# ---------------------------------------------------------------------------
class TestDispatcherRetryRecovery:
    async def test_row_stays_pending_then_dispatched_after_transient_failures(
        self, db_session
    ) -> None:
        """First 2 publishes fail, 3rd succeeds. The row is never lost; stays
        PENDING through the failures and becomes DISPATCHED on success."""
        await _seed_document(db_session, "d-dispatch-1")
        outbox_repo = OutboxRepository(db_session)
        publisher = FakeBrokerPublisher(fail_first_n=2)
        event = make_event(
            document_id="d-dispatch-1",
            document_version=1,
            event_type="document.parse",
            event_id="ev-dispatch-1",
        )
        await outbox_repo.append(event)
        await db_session.commit()

        dispatcher = OutboxDispatcher(
            session_factory=None,
            outbox_repo=outbox_repo,
            publisher=publisher,  # type: ignore[arg-type]  # Fake satisfies PublishPort duck-typed
            settings=_DispatcherSettings(),
        )

        # First dispatch cycle: publisher fails (attempt #1). Row stays
        # PENDING, event NOT published. dispatch_once returns 0 dispatched.
        dispatched = await dispatcher.dispatch_once()
        await db_session.commit()
        assert dispatched == 0, "no row should be DISPATCHED on a failed publish"
        row = await outbox_repo.get_by_event_id(event.event_id)
        assert row is not None, "event lost after a failed publish"
        assert row.status == OutboxStatus.PENDING.value
        # The dispatcher persists the failed attempt via the repo's
        # record_dispatch_attempt helper (infra-only, off the application port)
        # so the count survives a restart. claim_pending itself does NOT bump
        # attempts; the bumped value here is the recorded failed attempt.
        assert row.attempts == 1, (
            "a failed publish must record one attempt (record_dispatch_attempt); "
            f"got attempts={row.attempts}"
        )
        assert len(publisher.published) == 0

        # Second cycle: fails again. Still PENDING, never lost.
        await dispatcher.dispatch_once()
        await db_session.commit()
        row = await outbox_repo.get_by_event_id(event.event_id)
        assert row is not None
        assert row.status == OutboxStatus.PENDING.value

        # Third cycle: succeeds. DISPATCHED, published exactly once.
        dispatched = await dispatcher.dispatch_once()
        await db_session.commit()
        assert dispatched == 1
        row = await outbox_repo.get_by_event_id(event.event_id)
        assert row is not None
        assert row.status == OutboxStatus.DISPATCHED.value
        assert len(publisher.published) == 1
        rk, env = publisher.published[0]
        assert rk == "document.parse"
        # Envelope is the contract shape.
        assert env["event_id"] == event.event_id
        assert env["document_id"] == "d-dispatch-1"
        assert env["document_version"] == 1
        assert env["correlation_id"] == event.correlation_id

    async def test_event_is_never_lost_across_failures(self, db_session) -> None:
        """The row remains in the table for every failed attempt (FAILED terminal,
        not deleted) once MAX_DISPATCH_ATTEMPTS is reached."""
        await _seed_document(db_session, "d-dispatch-2")
        outbox_repo = OutboxRepository(db_session)
        publisher = FakeBrokerPublisher(fail_first_n=10)  # never succeeds
        event = make_event(
            document_id="d-dispatch-2",
            event_type="document.parse",
            event_id="ev-dispatch-2",
        )
        await outbox_repo.append(event)
        await db_session.commit()

        dispatcher = OutboxDispatcher(
            session_factory=None,
            outbox_repo=outbox_repo,
            publisher=publisher,  # type: ignore[arg-type]  # Fake satisfies PublishPort duck-typed
            settings=_DispatcherSettings(MAX_DISPATCH_ATTEMPTS=3),
        )
        for _ in range(3):
            await dispatcher.dispatch_once()
            await db_session.commit()
        # The event is STILL in the table (FAILED terminal, not deleted).
        row = await outbox_repo.get_by_event_id(event.event_id)
        assert row is not None
        assert row.status == OutboxStatus.FAILED.value
        assert len(publisher.published) == 0


# ---------------------------------------------------------------------------
# Terminal failure after MAX_DISPATCH_ATTEMPTS + counter
# ---------------------------------------------------------------------------
class TestDispatcherTerminalFailure:
    async def test_terminal_failure_after_max_attempts(self, db_session) -> None:
        """After MAX_DISPATCH_ATTEMPTS the row becomes FAILED (terminal) and the
        shared ``pipeline_terminal_failures_total{stage="dispatch"}`` counter
        (from pipeline_metrics, which the dispatcher imports and calls via
        ``inc_terminal_failure("dispatch")``) increments.

        Note: the dispatcher ALSO defines a local
        ``outbox_terminal_failure_total{event_type}`` counter, but its metric
        shim currently falls back to a no-op in this environment, so only the
        shared pipeline_metrics counter is asserted here (it is the one the
        phase-3 contract designates as authoritative)."""
        from copilot.infrastructure.monitoring import pipeline_metrics as pm

        before = float(
            REGISTRY.get_sample_value(
                "pipeline_terminal_failures_total", {"stage": "dispatch"}
            )
            or 0.0
        )

        await _seed_document(db_session, "d-terminal")
        outbox_repo = OutboxRepository(db_session)
        publisher = FakeBrokerPublisher(fail_first_n=10)
        event = make_event(
            document_id="d-terminal",
            event_type="document.parse",
            event_id="ev-terminal",
        )
        await outbox_repo.append(event)
        await db_session.commit()

        dispatcher = OutboxDispatcher(
            session_factory=None,
            outbox_repo=outbox_repo,
            publisher=publisher,  # type: ignore[arg-type]  # Fake satisfies PublishPort duck-typed
            settings=_DispatcherSettings(MAX_DISPATCH_ATTEMPTS=3),
        )

        # The dispatcher reaches FAILED when its in-process fail_count hits
        # max_attempts. Drive cycles until the row is no longer PENDING.
        for _ in range(3):
            await dispatcher.dispatch_once()
            await db_session.commit()
            row = await outbox_repo.get_by_event_id(event.event_id)
            if row and row.status != OutboxStatus.PENDING.value:
                break

        row = await outbox_repo.get_by_event_id(event.event_id)
        assert row is not None
        assert row.status == OutboxStatus.FAILED.value, (
            "row must be FAILED after MAX_DISPATCH_ATTEMPTS"
        )

        after = float(
            REGISTRY.get_sample_value(
                "pipeline_terminal_failures_total", {"stage": "dispatch"}
            )
            or 0.0
        )
        assert after >= before + 1.0, (
            f"pipeline_terminal_failures_total did not increment: "
            f"before={before} after={after}"
        )
        # The dispatcher drives the shared pipeline_metrics helper.
        assert pm.pipeline_terminal_failures_total is not None

    async def test_successful_dispatch_does_not_mark_failed(self, db_session) -> None:
        """A row dispatched on the first try is DISPATCHED (not FAILED)."""
        await _seed_document(db_session, "d-ok")
        outbox_repo = OutboxRepository(db_session)
        publisher = FakeBrokerPublisher(fail_first_n=0)
        event = make_event(
            document_id="d-ok", event_type="document.index", event_id="ev-ok"
        )
        await outbox_repo.append(event)
        await db_session.commit()

        dispatcher = OutboxDispatcher(
            session_factory=None,
            outbox_repo=outbox_repo,
            publisher=publisher,  # type: ignore[arg-type]  # Fake satisfies PublishPort duck-typed
            settings=_DispatcherSettings(MAX_DISPATCH_ATTEMPTS=3),
        )
        dispatched = await dispatcher.dispatch_once()
        await db_session.commit()
        assert dispatched == 1
        row = await outbox_repo.get_by_event_id(event.event_id)
        assert row is not None
        assert row.status == OutboxStatus.DISPATCHED.value
        assert row.status != OutboxStatus.FAILED.value


# ---------------------------------------------------------------------------
# Bounded backoff is applied (no hot loop) - proven by settings being honored
# ---------------------------------------------------------------------------
class TestDispatcherBackoffBounded:
    async def test_backoff_delay_bounded_by_cap(self) -> None:
        """The dispatcher's backoff helper is bounded by the cap and grows with
        attempts (linear-with-cap, per the dispatcher's _backoff_delay)."""
        dispatcher = OutboxDispatcher(
            session_factory=None,
            outbox_repo=None,
            publisher=None,
            settings=_DispatcherSettings(
                MAX_DISPATCH_ATTEMPTS=5, DISPATCH_BACKOFF_BASE=0.5, DISPATCH_BACKOFF_CAP=2.0
            ),
        )
        # attempts * base, capped at 2.0.
        assert dispatcher._backoff_delay(1) == 0.5
        assert dispatcher._backoff_delay(2) == 1.0
        assert dispatcher._backoff_delay(4) == 2.0  # 4*0.5=2.0, at cap
        assert dispatcher._backoff_delay(10) == 2.0  # capped
        assert dispatcher._backoff_delay(0) == 0.0

    async def test_no_real_sleep_when_base_and_cap_zero(self, db_session, monkeypatch) -> None:
        """With base=cap=0 the dispatcher issues no asyncio.sleep on a publish
        failure, so the retry path does not hot-loop the wall clock."""
        import asyncio

        slept: list[float] = []
        orig = asyncio.sleep

        async def fake_sleep(seconds: float) -> None:
            slept.append(seconds)

        monkeypatch.setattr(asyncio, "sleep", fake_sleep)
        await _seed_document(db_session, "d-nosleep")
        outbox_repo = OutboxRepository(db_session)
        publisher = FakeBrokerPublisher(fail_first_n=1)
        event = make_event(
            document_id="d-nosleep", event_type="document.parse", event_id="ev-nosleep"
        )
        await outbox_repo.append(event)
        await db_session.commit()
        dispatcher = OutboxDispatcher(
            session_factory=None,
            outbox_repo=outbox_repo,
            publisher=publisher,  # type: ignore[arg-type]  # Fake satisfies PublishPort duck-typed
            settings=_DispatcherSettings(MAX_DISPATCH_ATTEMPTS=5),
        )
        await dispatcher.dispatch_once()  # fails once (backoff sleep skipped, 0.0)
        await db_session.commit()
        # Any sleeps that did occur must be 0.0 (bounded by the zero cap).
        assert all(s == 0.0 for s in slept), f"unexpected non-zero sleep: {slept}"
        monkeypatch.setattr(asyncio, "sleep", orig)
