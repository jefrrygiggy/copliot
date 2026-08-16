"""add immutable document business versions

Revision ID: d5f7a9c1e3b4
Revises: c4e6a8b0d2f4
Create Date: 2026-08-17 00:00:00
"""

from __future__ import annotations

from collections.abc import Sequence
from uuid import uuid4

import sqlalchemy as sa
from alembic import op

revision: str = "d5f7a9c1e3b4"
down_revision: str | None = "c4e6a8b0d2f4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column("active_version", sa.Integer(), nullable=False, server_default="1"),
    )
    op.add_column(
        "documents",
        sa.Column("pending_version", sa.Integer(), nullable=True),
    )
    # The pre-versioning `version` column already identifies the content that
    # is currently visible, including rows that have been reprocessed.
    op.execute(sa.text("UPDATE documents SET active_version = version"))

    op.create_table(
        "document_versions",
        sa.Column("document_id", sa.String(36), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("title", sa.String(255), nullable=False),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("object_key", sa.String(500), nullable=False),
        sa.Column("file_size", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("file_type", sa.String(50), nullable=False),
        sa.Column("document_hash", sa.String(64), nullable=False, server_default=""),
        sa.Column("status", sa.String(50), nullable=False, server_default="UPLOADING"),
        sa.Column("parser_version", sa.String(100), nullable=True),
        sa.Column("chunker_version", sa.String(100), nullable=True),
        sa.Column("embedding_version", sa.String(100), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("id", sa.String(36), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(), nullable=False, server_default=sa.func.now()),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], name="fk_document_versions_document"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("document_id", "version", name="uq_document_versions_doc_version"),
    )
    op.create_index("ix_document_versions_document_id", "document_versions", ["document_id"])
    op.create_index("ix_document_versions_status", "document_versions", ["status"])

    # Existing rows become one immutable snapshot at their current monotonic
    # version, so rollback-free reads work immediately after deployment.
    bind = op.get_bind()
    documents = bind.execute(
        sa.text(
            "SELECT id, version, title, filename, object_key, file_size, "
            "file_type, document_hash, status FROM documents"
        )
    ).mappings()
    snapshot_rows = [
        {
            "id": str(uuid4()),
            "document_id": row["id"],
            "version": row["version"],
            "title": row["title"],
            "filename": row["filename"],
            "object_key": row["object_key"],
            "file_size": row["file_size"],
            "file_type": row["file_type"],
            "document_hash": row["document_hash"],
            "status": row["status"],
        }
        for row in documents
    ]
    if snapshot_rows:
        version_table = sa.table(
            "document_versions",
            sa.column("id", sa.String(36)),
            sa.column("document_id", sa.String(36)),
            sa.column("version", sa.Integer()),
            sa.column("title", sa.String(255)),
            sa.column("filename", sa.String(255)),
            sa.column("object_key", sa.String(500)),
            sa.column("file_size", sa.BigInteger()),
            sa.column("file_type", sa.String(50)),
            sa.column("document_hash", sa.String(64)),
            sa.column("status", sa.String(50)),
        )
        bind.execute(sa.insert(version_table), snapshot_rows)

    op.create_table(
        "tenant_corpus_versions",
        sa.Column("tenant_id", sa.String(36), nullable=False),
        sa.Column("corpus_version", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("id", sa.String(36), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(), nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("tenant_id", name="uq_tenant_corpus_versions_tenant"),
    )

    op.add_column(
        "document_chunks",
        sa.Column("document_version", sa.Integer(), nullable=True),
    )
    op.execute(
        sa.text(
            "UPDATE document_chunks SET document_version = COALESCE("
            "(SELECT documents.version FROM documents "
            "WHERE documents.id = document_chunks.document_id), 1)"
        )
    )
    op.alter_column(
        "document_chunks",
        "document_version",
        existing_type=sa.Integer(),
        nullable=False,
        server_default="1",
    )
    op.drop_constraint("uq_document_chunks_doc_index", "document_chunks", type_="unique")
    op.create_unique_constraint(
        "uq_document_chunks_doc_version_index",
        "document_chunks",
        ["document_id", "document_version", "chunk_index"],
    )


def downgrade() -> None:
    # A downgrade can retain only the active chunk set because the legacy
    # schema permits a single chunk_index namespace per document.
    op.execute(
        sa.text(
            "DELETE FROM document_chunks WHERE document_version <> COALESCE("
            "(SELECT documents.active_version FROM documents "
            "WHERE documents.id = document_chunks.document_id), 1)"
        )
    )
    op.drop_constraint("uq_document_chunks_doc_version_index", "document_chunks", type_="unique")
    op.create_unique_constraint(
        "uq_document_chunks_doc_index",
        "document_chunks",
        ["document_id", "chunk_index"],
    )
    op.drop_column("document_chunks", "document_version")
    op.drop_table("tenant_corpus_versions")
    op.drop_index("ix_document_versions_status", table_name="document_versions")
    op.drop_index("ix_document_versions_document_id", table_name="document_versions")
    op.drop_table("document_versions")
    op.drop_column("documents", "pending_version")
    op.drop_column("documents", "active_version")
