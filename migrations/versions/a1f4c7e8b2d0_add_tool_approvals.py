"""add tool_approvals table for HIGH-risk tool approval

Revision ID: a1f4c7e8b2d0
Revises: 99377dce9004
Create Date: 2026-07-15 12:00:00.000000

Persists explicit allow/deny verdicts for HIGH-risk tool invocations keyed by
(tool_name, user_id, param_hash). Absence of a row is deny-by-default.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a1f4c7e8b2d0'
down_revision: Union[str, None] = '99377dce9004'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'tool_approvals',
        sa.Column('tool_name', sa.String(length=100), nullable=False),
        sa.Column('user_id', sa.String(length=36), nullable=False),
        sa.Column('param_hash', sa.String(length=64), nullable=False),
        sa.Column('verdict', sa.String(length=10), nullable=False),
        sa.Column('approver_id', sa.String(length=36), nullable=False),
        sa.Column('reason', sa.String(length=500), nullable=True),
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('created_at', sa.DateTime(), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(), server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint(
            'tool_name',
            'user_id',
            'param_hash',
            name='uq_tool_approvals_tool_user_param',
        ),
    )


def downgrade() -> None:
    op.drop_table('tool_approvals')
