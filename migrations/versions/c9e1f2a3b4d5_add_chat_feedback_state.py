"""persist idempotent chat feedback state

Revision ID: c9e1f2a3b4d5
Revises: b8d0f1a2c3e4
Create Date: 2026-07-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c9e1f2a3b4d5"
down_revision: str | None = "b8d0f1a2c3e4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "chat_messages", sa.Column("feedback", sa.String(length=20), nullable=True)
    )
    op.add_column(
        "chat_messages",
        sa.Column("feedback_reason", sa.String(length=100), nullable=True),
    )
    op.add_column(
        "chat_messages",
        sa.Column(
            "negative_gap_recorded",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
    )
    op.add_column(
        "chat_messages", sa.Column("feedback_updated_at", sa.DateTime(), nullable=True)
    )


def downgrade() -> None:
    op.drop_column("chat_messages", "feedback_updated_at")
    op.drop_column("chat_messages", "negative_gap_recorded")
    op.drop_column("chat_messages", "feedback_reason")
    op.drop_column("chat_messages", "feedback")
