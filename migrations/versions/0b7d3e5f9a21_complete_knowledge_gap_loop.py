"""Complete the feedback-to-remediation knowledge-gap loop.

Revision ID: 0b7d3e5f9a21
Revises: f4a6b8c0d2e1
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0b7d3e5f9a21"
down_revision: str | None = "f4a6b8c0d2e1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "knowledge_gaps",
        sa.Column("remediation_document_version", sa.Integer(), nullable=True),
    )
    op.add_column(
        "knowledge_gaps",
        sa.Column("remediation_ground_truth", sa.Text(), nullable=True),
    )
    op.add_column(
        "knowledge_gaps",
        sa.Column("verification_requested_by", sa.String(36), nullable=True),
    )
    op.add_column(
        "knowledge_gaps",
        sa.Column("verification_requested_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "knowledge_gaps",
        sa.Column("baseline_metrics", sa.JSON(), nullable=True),
    )
    op.add_column(
        "knowledge_gaps",
        sa.Column("latest_metrics", sa.JSON(), nullable=True),
    )
    op.add_column(
        "knowledge_gaps",
        sa.Column("last_evaluation_error", sa.Text(), nullable=True),
    )
    op.add_column(
        "knowledge_gaps",
        sa.Column("last_evaluated_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_foreign_key(
        "fk_knowledge_gaps_verification_requested_by",
        "knowledge_gaps",
        "users",
        ["verification_requested_by"],
        ["id"],
    )

    op.add_column(
        "evaluation_records",
        sa.Column(
            "run_phase",
            sa.String(30),
            nullable=False,
            server_default="GENERAL",
        ),
    )

    op.create_table(
        "knowledge_gap_occurrences",
        sa.Column("tenant_id", sa.String(36), nullable=False),
        sa.Column("gap_id", sa.String(36), nullable=False),
        sa.Column(
            "source_type",
            sa.String(50),
            nullable=False,
            server_default="chat_feedback",
        ),
        sa.Column("source_id", sa.String(36), nullable=True),
        sa.Column("idempotency_key", sa.String(160), nullable=False),
        sa.Column("user_id", sa.String(36), nullable=True),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("answer_snapshot", sa.Text(), nullable=True),
        sa.Column("reason", sa.String(100), nullable=True),
        sa.Column("details", sa.JSON(), nullable=True),
        sa.Column("id", sa.String(36), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.ForeignKeyConstraint(
            ["gap_id"],
            ["knowledge_gaps.id"],
            name="fk_gap_occurrence_gap",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "tenant_id",
            "idempotency_key",
            name="uq_gap_occurrence_tenant_idempotency",
        ),
    )
    op.create_index(
        "ix_gap_occurrences_gap_created",
        "knowledge_gap_occurrences",
        ["gap_id", "created_at"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_gap_occurrences_gap_created",
        table_name="knowledge_gap_occurrences",
    )
    op.drop_table("knowledge_gap_occurrences")
    op.drop_column("evaluation_records", "run_phase")
    op.drop_constraint(
        "fk_knowledge_gaps_verification_requested_by",
        "knowledge_gaps",
        type_="foreignkey",
    )
    for column in (
        "last_evaluated_at",
        "last_evaluation_error",
        "latest_metrics",
        "baseline_metrics",
        "verification_requested_at",
        "verification_requested_by",
        "remediation_ground_truth",
        "remediation_document_version",
    ):
        op.drop_column("knowledge_gaps", column)
