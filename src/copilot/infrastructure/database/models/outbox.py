"""Transactional-outbox + processed-events ORM models.

``OutboxModel`` is the durable event log: a PENDING row is written in the SAME
DB transaction as the domain change (document create / re-upload / status
transition). The outbox dispatcher (a separate worker, owned by the worker
subtask) polls PENDING rows and publishes the envelope AFTER commit, so a
publish failure never leaves the DB in a state the rollback cannot undo.

``ProcessedEventModel`` is the consumer-side idempotency table: a single-row
insert keyed by ``event_id`` that fails on duplicate, so a redelivered event is
a no-op. The UNIQUE(event_id) PK IS the dedup mechanism (no separate unique
index needed).

Outbox state lives in ``copilot.domain.document.outbox.OutboxStatus`` (PENDING,
DISPATCHED, COMPLETED, FAILED) - a SEPARATE state machine from
``DocumentStatus``.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from copilot.infrastructure.database.models.base import Base, TimestampMixin


class OutboxModel(Base, TimestampMixin):
    """A single outbox row: one event pending/sent/failed dispatch.

    Written transactionally alongside the domain change; dispatched after
    commit by the outbox dispatcher worker. ``event_id`` is the dedup key
    (UNIQUE): the same domain event must never produce two rows.
    """

    __tablename__ = "document_outbox"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    # Dedup key: a fresh uuid4 per event. UNIQUE so a duplicate append fails.
    event_id: Mapped[str] = mapped_column(String(36), unique=True, nullable=False)
    document_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("documents.id"), nullable=False
    )
    # Monotonic document version captured at event-creation time. Source of
    # truth for stale-event detection at the consumer.
    document_version: Mapped[int] = mapped_column(Integer, nullable=False)
    event_type: Mapped[str] = mapped_column(String(50), nullable=False)
    # Equals event_type (single source of truth in messaging.topology), but
    # persisted on the row so the dispatcher needs no extra lookup.
    routing_key: Mapped[str] = mapped_column(String(50), nullable=False)
    # JSON envelope payload serialized as TEXT (portable across SQLite + PG
    # without a dialect-specific JSON column). The full canonical envelope is
    # reconstructed by the dispatcher from the row + events.DocumentEvent.
    payload: Mapped[str] = mapped_column(Text, nullable=False)
    correlation_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    # OutboxStatus value ("PENDING" | "DISPATCHED" | "COMPLETED" | "FAILED").
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="PENDING")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_attempted_at: Mapped[datetime | None] = mapped_column(
        DateTime, nullable=True
    )
    # When the domain event occurred (source of truth for stale-event
    # ordering / dispatcher claim scans). Stored as a DateTime too so the
    # claim_pending ORDER BY can use an indexed column.
    occurred_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    __table_args__ = (
        # Dispatcher claim scan: WHERE status='PENDING' ORDER BY occurred_at.
        Index("ix_document_outbox_status_last_attempt", "status", "last_attempted_at"),
        # Status lookups by document (e.g. "any pending events for this doc?").
        Index("ix_document_outbox_document_id", "document_id"),
    )


class ProcessedEventModel(Base):
    """Consumer-side idempotency record: one row per processed event_id.

    A consumer writes a row inside the SAME DB transaction that persists its
    chunks/vectors/status effect. The ``event_id`` PK is UNIQUE, so a duplicate
    redelivery's INSERT fails (no-op conflict) and the consumer acks without
    re-doing work.
    """

    __tablename__ = "processed_events"

    event_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    document_id: Mapped[str] = mapped_column(String(36), nullable=False)
    event_type: Mapped[str] = mapped_column(String(50), nullable=False)
    # Version captured at handle time, for stale vs duplicate reasoning in
    # observability / debugging.
    document_version: Mapped[int] = mapped_column(Integer, nullable=False)
    processed_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )

    __table_args__ = (
        Index("ix_processed_events_document_id", "document_id"),
    )


__all__ = ["OutboxModel", "ProcessedEventModel"]
