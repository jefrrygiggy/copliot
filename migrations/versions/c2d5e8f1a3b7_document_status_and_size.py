"""document status CHECK constraint

Revision ID: c2d5e8f1a3b7
Revises: a1f4c7e8b2d0
Create Date: 2026-07-16 00:00:00.000000

Adds a CHECK constraint ``ck_documents_status_valid`` to ``documents.status``
restricting the column to the canonical ``DocumentStatus`` enum literals:

    UPLOADING, PROCESSING, INDEXING, INDEXED, READY, FAILED, DELETED

The column remains ``VARCHAR(50)`` (the enum lives in domain code only; the ORM
model is intentionally NOT changed to a SQL enum so the domain layer stays
infrastructure-free). This migration only narrows the set of admissible string
values at the database level - it does not widen, shrink, or rename the column
and it adds no new columns.

Column ownership note: at the time this migration was written, the t1
status-transition subtask had not introduced any new nullable columns (e.g. a
``retryable`` flag or ``last_error`` text). Per the phase-2 shared contract, no
columns are invented without explicit agreement with t1. If t1 later adds such
columns, a SEPARATE migration must be authored with ``down_revision`` pointing at
this revision - this migration must not be edited after the fact.

The CHECK constraint is added via ``batch_alter_table`` so the migration is
portable: on PostgreSQL ``batch_alter_table`` emits a plain
``ALTER TABLE ... ADD CONSTRAINT``; on SQLite (used by the targeted migration
test) it transparently recreates the table to install the constraint, since
SQLite cannot add a CHECK to an existing table via ``ALTER TABLE``.
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c2d5e8f1a3b7"
down_revision: str | None = "a1f4c7e8b2d0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


# The authoritative set of admissible status values. Kept in sync with the
# DocumentStatus enum members (src/copilot/domain/document/entities.py). The
# values are duplicated here as plain strings rather than imported from the
# domain layer because migrations must be deterministic snapshots of the schema
# at a point in time and must not depend on runtime domain code.
VALID_STATUSES: tuple[str, ...] = (
    "UPLOADING",
    "PROCESSING",
    "INDEXING",
    "INDEXED",
    "READY",
    "FAILED",
    "DELETED",
)

CONSTRAINT_NAME = "ck_documents_status_valid"


def _status_check_clause() -> sa.sql.elements.TextClause:
    """Return the CHECK clause text restricting status to VALID_STATUSES.

    The constraint is emitted as a literal SQL string (not a bound parameter)
    because CHECK constraints are DDL: the value list must be present in the
    persisted constraint definition, not substituted at bind time.
    """
    values = ", ".join(f"'{v}'" for v in VALID_STATUSES)
    return sa.text(f"status IN ({values})")


def upgrade() -> None:
    with op.batch_alter_table("documents", schema=None) as batch_op:
        batch_op.create_check_constraint(
            CONSTRAINT_NAME,
            _status_check_clause(),
        )


def downgrade() -> None:
    with op.batch_alter_table("documents", schema=None) as batch_op:
        batch_op.drop_constraint(CONSTRAINT_NAME, type_="check")
