"""add outbox and processed_events tables

Revision ID: d7e9f0a2c4b1
Revises: c2d5e8f1a3b7
Create Date: 2026-07-16 00:01:00.000000

Introduces the transactional-outbox + consumer-side dedup tables for the
parse -> embed -> index pipeline:

* ``document_outbox``: a PENDING row is written in the SAME DB transaction
  as the domain change; the outbox dispatcher publishes AFTER commit. Columns
  carry the canonical envelope's scalar fields (event_id, document_id,
  document_version, event_type, routing_key, correlation_id, occurred_at)
  plus dispatch state (status, attempts, last_attempted_at). ``event_id`` is
  UNIQUE (the dedup key). Indexes support the dispatcher claim scan
  ``(status, last_attempted_at)`` and per-document status lookups.
* ``processed_events``: consumer-side idempotency table. ``event_id`` is the
  PRIMARY KEY (and therefore UNIQUE) - a duplicate redelivery's INSERT fails
  as a no-op conflict. Carries document_id/event_type/document_version for
  observability and ``processed_at`` (server_default now()).

This migration does NOT touch the ``documents`` table; the outbox references
``documents.id`` via a foreign key. ``batch_alter_table`` / ``create_table``
are dialect-portable (the targeted migration test runs on SQLite). On
PostgreSQL the FK + indexes install via plain DDL; on SQLite the same
``create_table`` call emits portable ``CREATE TABLE`` SQL.

Column ownership note: outbox status values are the domain ``OutboxStatus``
enum (PENDING, DISPATCHED, COMPLETED, FAILED) - a SEPARATE state machine from
``DocumentStatus``. No CHECK constraint is added on ``document_outbox.status``
here (the state machine lives in domain code; a future migration may narrow
it if desired). This migration only creates the two new tables + their
indexes/unique constraints.
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "d7e9f0a2c4b1"
down_revision: str | None = "c2d5e8f1a3b7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "document_outbox",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("event_id", sa.String(length=36), nullable=False),
        sa.Column("document_id", sa.String(length=36), nullable=False),
        sa.Column("document_version", sa.Integer(), nullable=False),
        sa.Column("event_type", sa.String(length=50), nullable=False),
        sa.Column("routing_key", sa.String(length=50), nullable=False),
        sa.Column("payload", sa.Text(), nullable=False),
        sa.Column("correlation_id", sa.String(length=36), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("last_attempted_at", sa.DateTime(), nullable=True),
        sa.Column("occurred_at", sa.DateTime(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("event_id", name="uq_document_outbox_event_id"),
    )
    op.create_index(
        "ix_document_outbox_status_last_attempt",
        "document_outbox",
        ["status", "last_attempted_at"],
        unique=False,
    )
    op.create_index(
        "ix_document_outbox_document_id",
        "document_outbox",
        ["document_id"],
        unique=False,
    )

    op.create_table(
        "processed_events",
        sa.Column("event_id", sa.String(length=36), nullable=False),
        sa.Column("document_id", sa.String(length=36), nullable=False),
        sa.Column("event_type", sa.String(length=50), nullable=False),
        sa.Column("document_version", sa.Integer(), nullable=False),
        sa.Column(
            "processed_at",
            sa.DateTime(),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("event_id"),
    )
    op.create_index(
        "ix_processed_events_document_id",
        "processed_events",
        ["document_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_processed_events_document_id", table_name="processed_events")
    op.drop_table("processed_events")
    op.drop_index("ix_document_outbox_document_id", table_name="document_outbox")
    op.drop_index(
        "ix_document_outbox_status_last_attempt", table_name="document_outbox"
    )
    op.drop_table("document_outbox")
