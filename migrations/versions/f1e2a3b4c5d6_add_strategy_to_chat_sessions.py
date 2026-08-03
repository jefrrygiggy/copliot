"""add strategy to chat sessions

Revision ID: f1e2a3b4c5d6
Revises: e8f1a3b7c9d2
Create Date: 2026-07-18 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'f1e2a3b4c5d6'
down_revision: Union[str, None] = 'e8f1a3b7c9d2'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('chat_sessions', sa.Column('strategy', sa.String(50), nullable=True))


def downgrade() -> None:
    op.drop_column('chat_sessions', 'strategy')
