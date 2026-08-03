"""SQLAlchemy implementation of :class:`OutboxRepositoryPort`.

Implements the transactional-outbox pattern: the domain change (document
create/re-upload/status transition) and the PENDING outbox row are written in
ONE DB transaction. ``append`` is called inside the domain-change transaction
*before* ``uow.commit()``; it flushes but never commits (matching
:class:`copilot.infrastructure.repositories.document.DocumentRepository`).

The outbox dispatcher (a separate worker owned by the worker subtask) then
polls PENDING rows via :meth:`claim_pending`, publishes the envelope via
:class:`PublishPort`, and calls :meth:`mark_dispatched` (on broker-ack) or
:meth:`mark_failed` (on exhausted retries). The dispatcher NEVER publishes
inside the consumer's own committed transaction.

Consumer-side idempotency: :meth:`record_processed_event` is called inside the
SAME consumer DB transaction that writes chunks/vectors/status. The
``processed_events`` table's UNIQUE(event_id) PK makes a duplicate redelivery
a no-op (returns ``False``). :meth:`is_stale_event` rejects a redelivery
carrying an obsolete ``document_version``.

SQLite test simplification: ``claim_pending`` uses ``SELECT ... FOR UPDATE SKIP
LOCKED`` on MySQL (the production path). On SQLite the dialect does not
support row-level locking, so it falls back to a plain ``SELECT ... LIMIT``.
This is safe under SQLite's database-level write lock (single writer) but is
NOT a production-grade concurrency guard - production runs on MySQL.
``claim_pending`` returns rows still marked PENDING (it only locks them); the
dispatcher advances status via :meth:`mark_dispatched` / :meth:`mark_failed`.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import insert, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.domain.document.outbox import OutboxStatus
from copilot.infrastructure.database.models.document import DocumentModel
from copilot.infrastructure.database.models.outbox import (
    OutboxModel,
    ProcessedEventModel,
)
from copilot.infrastructure.messaging.events import DocumentEvent


def _parse_occurred_at(occurred_at_iso: str) -> datetime:
    """Parse the ISO8601 ``occurred_at`` string into a naive UTC datetime.

    The outbox column is ``DateTime`` (naive); the envelope's ``occurred_at``
    is tz-aware ISO8601 UTC. We strip the tz for storage and re-attach UTC on
    read so comparisons remain correct. Naive-but-UTC is the project convention
    for ``DateTime`` columns (server_default ``now()`` is naive UTC).
    """
    try:
        dt = datetime.fromisoformat(occurred_at_iso)
    except ValueError:
        dt = datetime.now(UTC)
    if dt.tzinfo is not None:
        dt = dt.astimezone(UTC).replace(tzinfo=None)
    return dt


def _utcnow_naive() -> datetime:
    """Return UTC now in the project's naive-UTC database convention."""
    return datetime.now(UTC).replace(tzinfo=None)


class OutboxRepository:
    """Concrete :class:`OutboxRepositoryPort` adapter backed by SQLAlchemy.

    Constructed with an :class:`AsyncSession`; the session owns flush/commit
    (this repository only ``flush``\\ es, never commits).
    """

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    # ------------------------------------------------------------------
    # Port surface
    # ------------------------------------------------------------------
    async def append(self, event: DocumentEvent) -> None:
        """Write a PENDING outbox row for ``event`` inside the current txn.

        Called inside the domain-change transaction (before ``uow.commit()``).
        Flushes so the row is visible to the current session but does NOT
        commit - the transaction owner commits both the document change and
        this row atomically.

        The full canonical envelope is persisted (``payload`` holds the
        event-specific body; the envelope's scalar fields are stored in their
        own columns for indexable scans). The dispatcher reconstructs a
        :class:`DocumentEvent` for publishing.
        """
        model = OutboxModel(
            event_id=event.event_id,
            document_id=event.document_id,
            document_version=event.document_version,
            event_type=event.event_type,
            routing_key=event.routing_key,
            payload=json.dumps(event.to_dict(), ensure_ascii=False, default=str),
            correlation_id=event.correlation_id,
            status=OutboxStatus.PENDING.value,
            attempts=0,
            occurred_at=_parse_occurred_at(event.occurred_at),
        )
        self.session.add(model)
        await self.session.flush()

    async def claim_pending(self, limit: int) -> list[OutboxModel]:
        """Lock and return up to ``limit`` PENDING rows for dispatch.

        On MySQL: ``SELECT ... FOR UPDATE SKIP LOCKED`` so multiple
        dispatcher workers do not claim the same rows; the rows stay PENDING
        (and locked) until the dispatcher either confirms publish
        (:meth:`mark_dispatched`) or the transaction commits/rolls back. On
        SQLite (tests) the dialect lacks row-level locking; we fall back to a
        plain ``SELECT ... LIMIT`` - safe under SQLite's single-writer lock,
        NOT a production-grade guard.

        The rows are returned as PENDING (status NOT mutated here): the
        dispatcher publishes each envelope and then, on broker-ack, calls
        :meth:`mark_dispatched` (status -> DISPATCHED, attempts++); on
        ``PublishError`` it applies bounded backoff and leaves the row PENDING
        so the next poll retries it. The ``FOR UPDATE SKIP LOCKED`` lock
        prevents a second worker from picking the same row within this
        transaction; once the dispatcher commits (or rolls back) the lock
        releases and a row left PENDING by a publish failure is retried on the
        next claim.

        ``last_attempted_at`` is NOT updated here - the dispatcher records the
        attempt in :meth:`mark_dispatched` (success) or
        :meth:`record_dispatch_attempt` (failure, before backoff). This keeps
        the claim a pure read+lock.
        """
        dialect = self.session.bind.dialect.name if self.session.bind else ""
        if dialect in {"postgresql", "mysql"}:
            stmt = (
                select(OutboxModel)
                .where(OutboxModel.status == OutboxStatus.PENDING.value)
                .order_by(OutboxModel.occurred_at)
                .limit(limit)
                .with_for_update(skip_locked=True)
            )
        else:
            # SQLite (and any other dialect): best-effort claim without row
            # locking. Single-writer SQLite serializes this safely for tests.
            stmt = (
                select(OutboxModel)
                .where(OutboxModel.status == OutboxStatus.PENDING.value)
                .order_by(OutboxModel.occurred_at)
                .limit(limit)
            )

        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def mark_dispatched(self, event_id: str) -> None:
        """Confirm a published event: status -> DISPATCHED, attempts++.

        Called by the dispatcher on broker-ack. Records the successful attempt
        (attempts++ and last_attempted_at). Idempotent in the sense that a
        re-ack for an already-DISPATCHED row just re-stamps the timestamp.
        """
        await self.session.execute(
            update(OutboxModel)
            .where(OutboxModel.event_id == event_id)
            .values(
                status=OutboxStatus.DISPATCHED.value,
                attempts=OutboxModel.attempts + 1,
                last_attempted_at=_utcnow_naive(),
            )
        )
        await self.session.flush()

    async def record_dispatch_attempt(self, event_id: str) -> None:
        """Record a (failed) publish attempt: attempts++, last_attempted_at.

        Called by the dispatcher on ``PublishError`` BEFORE applying bounded
        backoff. Leaves the status PENDING so the next poll retries the row;
        persists ``attempts`` so the count survives a dispatcher restart and
        the dispatcher can compare against ``MAX_DISPATCH_ATTEMPTS`` to decide
        whether to call :meth:`mark_failed` (terminal) or retry.
        """
        await self.session.execute(
            update(OutboxModel)
            .where(OutboxModel.event_id == event_id)
            .values(
                attempts=OutboxModel.attempts + 1,
                last_attempted_at=_utcnow_naive(),
            )
        )
        await self.session.flush()

    async def mark_failed(self, event_id: str) -> None:
        """Mark an event FAILED (terminal) after exhausting dispatch retries.

        The dispatcher applies bounded exponential backoff first; this is the
        terminal transition when ``attempts >= MAX_DISPATCH_ATTEMPTS``. A
        terminal_failure counter is owned by the dispatcher/worker.
        """
        await self.session.execute(
            update(OutboxModel)
            .where(OutboxModel.event_id == event_id)
            .values(
                status=OutboxStatus.FAILED.value,
                last_attempted_at=_utcnow_naive(),
            )
        )
        await self.session.flush()

    async def record_processed_event(
        self, event_id: str, document_id: str, event_type: str
    ) -> bool:
        """Record that ``event_id`` was processed; idempotent dedup insert.

        Called inside the SAME consumer DB transaction that writes chunks /
        vectors / status. Returns ``True`` if the row was newly inserted
        (first processing), ``False`` if it already existed (duplicate
        redelivery -> the consumer acks without re-doing work).

        The ``event_version`` for stale-vs-duplicate reasoning is captured
        separately by the consumer (which reads ``DocumentModel.version`` and
        calls :meth:`is_stale_event` BEFORE this insert); this insert is the
        dedup fence, not the staleness check.

        Implementation note: the insert runs inside a SAVEPOINT so a duplicate
        (UNIQUE(event_id) conflict) rolls back ONLY the insert, NOT the
        consumer's chunk/vector/status writes that share the outer transaction.
        Rolling back the whole session would undo those writes - this method
        must be safe to call mid-transaction.
        """
        return await self._insert_processed_event(
            event_id=event_id,
            document_id=document_id,
            event_type=event_type,
            document_version=0,
        )

    async def record_processed_event_with_version(
        self,
        event_id: str,
        document_id: str,
        event_type: str,
        document_version: int,
    ) -> bool:
        """Same as :meth:`record_processed_event` but captures ``document_version``.

        Preferred over the port-signature method when the consumer already
        holds the document version (it always does, having called
        :meth:`is_stale_event`). Kept off the application port surface (which
        only declares the version-less method) so the port stays minimal; this
        is an infrastructure-only convenience.
        """
        return await self._insert_processed_event(
            event_id=event_id,
            document_id=document_id,
            event_type=event_type,
            document_version=document_version,
        )

    async def _insert_processed_event(
        self,
        *,
        event_id: str,
        document_id: str,
        event_type: str,
        document_version: int,
    ) -> bool:
        """Insert a processed_events row inside a SAVEPOINT.

        On UNIQUE(event_id) conflict the savepoint is rolled back (only the
        insert, NOT the outer consumer transaction) and ``False`` is returned.
        Otherwise the row is inserted and ``True`` is returned.

        Dedup relies on the UNIQUE(event_id) PK, not on ``RETURNING`` (which is
        dialect-inconsistent). The insert either succeeds (newly recorded) or
        raises ``IntegrityError`` (duplicate -> no-op).
        """
        stmt = insert(ProcessedEventModel).values(
            event_id=event_id,
            document_id=document_id,
            event_type=event_type,
            document_version=document_version,
        )
        # begin_nested() opens a SAVEPOINT; the context manager commits the
        # savepoint on clean exit and rolls it back on an exception. We catch
        # the IntegrityError INSIDE the block so the savepoint rolls back only
        # the failed insert, and the outer transaction (the consumer's prior
        # chunk/vector/status writes) stays intact.
        try:
            async with self.session.begin_nested():
                await self.session.execute(stmt)
        except IntegrityError:
            # UNIQUE(event_id) PK conflict -> duplicate redelivery, no-op.
            return False
        return True

    async def is_stale_event(self, document_id: str, event_version: int) -> bool:
        """Return True iff the document's current version > ``event_version``.

        A stale event is one whose captured ``document_version`` is strictly
        less than the document's current ``version`` at handle time. The
        consumer acks and logs a 'stale event' warning WITHOUT mutating state
        (it must not overwrite a newer version's work).
        """
        result = await self.session.execute(
            select(DocumentModel.version).where(DocumentModel.id == document_id)
        )
        current = result.scalar_one_or_none()
        if current is None:
            # Document gone (deleted). Treat as stale so the consumer does not
            # re-process a vanished document's event.
            return True
        return int(current) > int(event_version)

    # ------------------------------------------------------------------
    # Infrastructure-only helpers (NOT on the application port surface)
    # ------------------------------------------------------------------
    async def get_by_event_id(self, event_id: str) -> OutboxModel | None:
        result = await self.session.execute(
            select(OutboxModel).where(OutboxModel.event_id == event_id)
        )
        return result.scalar_one_or_none()

    async def envelope_for(self, row: OutboxModel) -> DocumentEvent:
        """Reconstruct the canonical envelope from an outbox row.

        The dispatcher calls this to obtain the :class:`DocumentEvent` to hand
        to :meth:`PublishPort.publish`. Centralizes the row->envelope mapping
        so the dispatcher never hand-builds the envelope.
        """
        data: dict[str, Any] = json.loads(row.payload)
        return DocumentEvent.from_dict(data)


__all__ = ["OutboxRepository"]
