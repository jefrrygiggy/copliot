"""add knowledge-gap prioritization and verification workflow

Revision ID: a7c9e2f4b6d8
Revises: f1e2a3b4c5d6
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "a7c9e2f4b6d8"
down_revision: str | None = "f1e2a3b4c5d6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("evaluation_datasets", sa.Column("tenant_id", sa.String(36), nullable=True))
    op.add_column(
        "evaluation_datasets",
        sa.Column("category", sa.String(100), nullable=False, server_default="general"),
    )
    op.execute("UPDATE evaluation_datasets SET tenant_id = 'default' WHERE tenant_id IS NULL")

    op.add_column(
        "knowledge_gaps",
        sa.Column("normalized_question", sa.String(500), nullable=False, server_default=""),
    )
    op.add_column(
        "knowledge_gaps",
        sa.Column("category", sa.String(100), nullable=False, server_default="general"),
    )
    op.add_column(
        "knowledge_gaps",
        sa.Column("question_count", sa.Integer(), nullable=False, server_default="1"),
    )
    op.add_column(
        "knowledge_gaps",
        sa.Column("failure_count", sa.Integer(), nullable=False, server_default="1"),
    )
    op.add_column(
        "knowledge_gaps",
        sa.Column("business_weight", sa.Float(), nullable=False, server_default="1"),
    )
    op.add_column(
        "knowledge_gaps",
        sa.Column("priority_score", sa.Float(), nullable=False, server_default="1"),
    )
    op.add_column("knowledge_gaps", sa.Column("assigned_to", sa.String(36), nullable=True))
    op.add_column(
        "knowledge_gaps",
        sa.Column("remediation_document_id", sa.String(36), nullable=True),
    )
    op.add_column(
        "knowledge_gaps",
        sa.Column("evaluation_dataset_id", sa.String(36), nullable=True),
    )
    op.add_column("knowledge_gaps", sa.Column("baseline_score", sa.Float(), nullable=True))
    op.add_column("knowledge_gaps", sa.Column("latest_score", sa.Float(), nullable=True))
    op.add_column(
        "knowledge_gaps",
        sa.Column("target_score", sa.Float(), nullable=False, server_default="0.75"),
    )
    op.add_column(
        "knowledge_gaps",
        sa.Column("min_improvement", sa.Float(), nullable=False, server_default="0.05"),
    )
    op.add_column(
        "knowledge_gaps",
        sa.Column("verification_attempts", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column("knowledge_gaps", sa.Column("resolution_notes", sa.Text(), nullable=True))
    op.add_column(
        "knowledge_gaps",
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
    )

    # Existing rows already represent failures, so frequency is the truthful
    # initial denominator and numerator. New observations refine the rate.
    op.execute(
        "UPDATE knowledge_gaps SET normalized_question = lower(trim(question)), "
        "question_count = frequency, failure_count = frequency, "
        "priority_score = frequency"
    )
    op.create_foreign_key(
        "fk_knowledge_gaps_remediation_document",
        "knowledge_gaps",
        "documents",
        ["remediation_document_id"],
        ["id"],
    )
    op.create_foreign_key(
        "fk_knowledge_gaps_evaluation_dataset",
        "knowledge_gaps",
        "evaluation_datasets",
        ["evaluation_dataset_id"],
        ["id"],
    )
    op.create_index(
        "ix_knowledge_gaps_tenant_status_priority",
        "knowledge_gaps",
        ["tenant_id", "status", "priority_score"],
    )
    op.create_index(
        "ix_knowledge_gaps_tenant_normalized",
        "knowledge_gaps",
        ["tenant_id", "normalized_question"],
    )
    op.add_column(
        "evaluation_records",
        sa.Column("knowledge_gap_id", sa.String(36), nullable=True),
    )
    op.create_foreign_key(
        "fk_evaluation_records_knowledge_gap",
        "evaluation_records",
        "knowledge_gaps",
        ["knowledge_gap_id"],
        ["id"],
    )


def downgrade() -> None:
    op.drop_constraint(
        "fk_evaluation_records_knowledge_gap", "evaluation_records", type_="foreignkey"
    )
    op.drop_column("evaluation_records", "knowledge_gap_id")
    op.drop_index("ix_knowledge_gaps_tenant_normalized", table_name="knowledge_gaps")
    op.drop_index("ix_knowledge_gaps_tenant_status_priority", table_name="knowledge_gaps")
    op.drop_constraint(
        "fk_knowledge_gaps_evaluation_dataset", "knowledge_gaps", type_="foreignkey"
    )
    op.drop_constraint(
        "fk_knowledge_gaps_remediation_document", "knowledge_gaps", type_="foreignkey"
    )
    for column in (
        "resolved_at",
        "resolution_notes",
        "verification_attempts",
        "min_improvement",
        "target_score",
        "latest_score",
        "baseline_score",
        "evaluation_dataset_id",
        "remediation_document_id",
        "assigned_to",
        "priority_score",
        "business_weight",
        "failure_count",
        "question_count",
        "category",
        "normalized_question",
    ):
        op.drop_column("knowledge_gaps", column)
    op.drop_column("evaluation_datasets", "category")
    op.drop_column("evaluation_datasets", "tenant_id")
