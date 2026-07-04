"""add llm judge fields

Revision ID: b3a1c2d4e5f6
Revises: 09191238cd63
Create Date: 2026-06-30 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'b3a1c2d4e5f6'
down_revision: Union[str, None] = '09191238cd63'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('evaluation_records', sa.Column('completeness', sa.Float(), nullable=False, server_default='0.0'))
    op.add_column('evaluation_records', sa.Column('judge_reasoning', sa.Text(), nullable=True))
    op.add_column('evaluation_records', sa.Column('llm_judge_scores', sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column('evaluation_records', 'llm_judge_scores')
    op.drop_column('evaluation_records', 'judge_reasoning')
    op.drop_column('evaluation_records', 'completeness')
