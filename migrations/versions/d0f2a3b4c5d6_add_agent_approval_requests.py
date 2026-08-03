"""add persisted multi-agent approval requests

Revision ID: d0f2a3b4c5d6
Revises: c9e1f2a3b4d5
Create Date: 2026-07-22 22:30:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "d0f2a3b4c5d6"
down_revision: str | None = "c9e1f2a3b4d5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "agent_approval_requests",
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("requester_id", sa.String(length=36), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False, server_default="default"),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False, server_default="pending"),
        sa.Column("approver_id", sa.String(length=36), nullable=True),
        sa.Column("reason", sa.String(length=500), nullable=True),
        sa.Column("result_answer", sa.Text(), nullable=True),
        sa.Column("result_message_id", sa.String(length=36), nullable=True),
        sa.Column("decided_at", sa.DateTime(), nullable=True),
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("created_at", sa.DateTime(), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_agent_approval_requests_session_id", "agent_approval_requests", ["session_id"])
    op.create_index("ix_agent_approval_requests_requester_id", "agent_approval_requests", ["requester_id"])
    op.create_index("ix_agent_approval_requests_tenant_id", "agent_approval_requests", ["tenant_id"])
    op.create_index("ix_agent_approval_requests_status", "agent_approval_requests", ["status"])


def downgrade() -> None:
    op.drop_index("ix_agent_approval_requests_status", table_name="agent_approval_requests")
    op.drop_index("ix_agent_approval_requests_tenant_id", table_name="agent_approval_requests")
    op.drop_index("ix_agent_approval_requests_requester_id", table_name="agent_approval_requests")
    op.drop_index("ix_agent_approval_requests_session_id", table_name="agent_approval_requests")
    op.drop_table("agent_approval_requests")
