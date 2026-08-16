"""add evidence-level evaluation fields

Revision ID: c4e6a8b0d2f4
Revises: 0b7d3e5f9a21
Create Date: 2026-08-12 00:00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c4e6a8b0d2f4"
down_revision: str | None = "0b7d3e5f9a21"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # MySQL versions before 8.0.13 (and compatible deployments configured
    # with the older JSON default rules) reject DEFAULT values on JSON/BLOB
    # columns. Add it nullable, backfill existing rows, then enforce NOT NULL.
    op.add_column(
        "evaluation_datasets",
        sa.Column("expected_evidence", sa.JSON(), nullable=True),
    )
    op.execute(sa.text("UPDATE evaluation_datasets SET expected_evidence = JSON_ARRAY()"))
    op.alter_column(
        "evaluation_datasets",
        "expected_evidence",
        existing_type=sa.JSON(),
        nullable=False,
    )
    op.add_column(
        "evaluation_records",
        sa.Column("evidence_recall_at_k", sa.Float(), nullable=False, server_default="0"),
    )
    op.add_column(
        "evaluation_records",
        sa.Column("evidence_precision_at_k", sa.Float(), nullable=False, server_default="0"),
    )
    op.add_column(
        "evaluation_records",
        sa.Column("evidence_mrr", sa.Float(), nullable=False, server_default="0"),
    )
    op.add_column(
        "evaluation_records",
        sa.Column("evidence_text_coverage", sa.Float(), nullable=False, server_default="0"),
    )


def downgrade() -> None:
    op.drop_column("evaluation_records", "evidence_text_coverage")
    op.drop_column("evaluation_records", "evidence_mrr")
    op.drop_column("evaluation_records", "evidence_precision_at_k")
    op.drop_column("evaluation_records", "evidence_recall_at_k")
    op.drop_column("evaluation_datasets", "expected_evidence")
