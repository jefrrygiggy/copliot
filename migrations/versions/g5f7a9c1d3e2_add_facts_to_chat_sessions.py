"""Add facts column to chat_sessions.

Revision ID: g5f7a9c1d3e2
Revises: f4a6b8c0d2e1
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "g5f7a9c1d3e2"
down_revision: str | None = "f4a6b8c0d2e1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "chat_sessions",
        sa.Column("facts", sa.JSON(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("chat_sessions", "facts")
