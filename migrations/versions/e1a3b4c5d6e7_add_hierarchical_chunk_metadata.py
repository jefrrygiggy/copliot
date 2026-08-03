"""add hierarchical and semantic chunk metadata

Revision ID: e1a3b4c5d6e7
Revises: d0f2a3b4c5d6
Create Date: 2026-07-23 00:30:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "e1a3b4c5d6e7"
down_revision: str | None = "d0f2a3b4c5d6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("document_chunks", sa.Column("chunk_type", sa.String(20), nullable=False, server_default="child"))
    op.add_column("document_chunks", sa.Column("parent_chunk_id", sa.String(36), nullable=True))
    op.add_column("document_chunks", sa.Column("chunk_strategy", sa.String(40), nullable=False, server_default="fixed_window"))
    op.add_column("document_chunks", sa.Column("chunk_metadata", sa.JSON(), nullable=True))
    op.create_foreign_key("fk_document_chunks_parent", "document_chunks", "document_chunks", ["parent_chunk_id"], ["id"], ondelete="SET NULL")
    op.create_index("ix_document_chunks_parent_chunk_id", "document_chunks", ["parent_chunk_id"])


def downgrade() -> None:
    op.drop_index("ix_document_chunks_parent_chunk_id", table_name="document_chunks")
    op.drop_constraint("fk_document_chunks_parent", "document_chunks", type_="foreignkey")
    op.drop_column("document_chunks", "chunk_metadata")
    op.drop_column("document_chunks", "chunk_strategy")
    op.drop_column("document_chunks", "parent_chunk_id")
    op.drop_column("document_chunks", "chunk_type")
