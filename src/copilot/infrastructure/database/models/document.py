from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    CheckConstraint,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, foreign, mapped_column, relationship

from copilot.infrastructure.database.models.base import Base, TimestampMixin, UUIDMixin


class DocumentModel(Base, UUIDMixin, TimestampMixin):
    __tablename__ = "documents"

    # Status-scan index (dashboards / dispatcher scans) and the
    # (upload_user_id, document_hash) composite index backing
    # DocumentRepository.find_by_hash. The composite index is declared here as a
    # PLAIN (non-partial) index so Base.metadata.create_all produces it portably
    # on the SQLite test DB; the phase-3 constraints migration
    # (e8f1a3b7c9d2_add_pipeline_constraints) declares the production
    # PostgreSQL variant as a PARTIAL index (WHERE status <> 'DELETED') - the
    # divergence is intentional and documented there. find_by_hash already
    # filters status != DELETED in its WHERE clause, so the partial predicate is
    # a storage optimisation only.
    __table_args__ = (
        Index("ix_documents_status", "status"),
        Index("ix_documents_upload_user_hash", "upload_user_id", "document_hash"),
    )

    tenant_id: Mapped[str | None] = mapped_column(String(36), default="default")
    title: Mapped[str] = mapped_column(String(255))
    filename: Mapped[str] = mapped_column(String(255))
    object_key: Mapped[str] = mapped_column(String(500))
    file_size: Mapped[int] = mapped_column(BigInteger, default=0)
    file_type: Mapped[str] = mapped_column(String(50))
    document_hash: Mapped[str] = mapped_column(String(64), default="")
    upload_user_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("users.id"))
    status: Mapped[str] = mapped_column(String(50), default="UPLOADING")
    version: Mapped[int] = mapped_column(Integer, default=1)
    active_version: Mapped[int] = mapped_column(
        Integer, default=1, server_default="1"
    )
    pending_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, default=0)

    chunks: Mapped[list["DocumentChunkModel"]] = relationship(
        primaryjoin=lambda: (
            (DocumentModel.id == foreign(DocumentChunkModel.document_id))
            & (DocumentModel.active_version == foreign(DocumentChunkModel.document_version))
        ),
        viewonly=True,
    )
    all_chunks: Mapped[list["DocumentChunkModel"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", overlaps="chunks"
    )
    versions: Mapped[list["DocumentVersionModel"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )
    acl_entries: Mapped[list["DocumentACLModel"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class DocumentChunkModel(Base, UUIDMixin):
    __tablename__ = "document_chunks"

    # UNIQUE(document_id, chunk_index) makes (re-)parsing idempotent: a
    # redelivered parse event that re-inserts the same chunk_index for the same
    # document is rejected by the DB rather than producing a duplicate chunk.
    # INDEX(document_id) backs the per-document chunk lookups (already an FK, but
    # an explicit index makes the scan plan explicit and survives FK option
    # changes).
    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "document_version",
            "chunk_index",
            name="uq_document_chunks_doc_version_index",
        ),
        Index("ix_document_chunks_document_id", "document_id"),
    )

    document_id: Mapped[str] = mapped_column(String(36), ForeignKey("documents.id"))
    document_version: Mapped[int] = mapped_column(
        Integer, default=1, server_default="1"
    )
    chunk_index: Mapped[int] = mapped_column(Integer)
    chunk_text: Mapped[str] = mapped_column(Text)
    chunk_hash: Mapped[str] = mapped_column(String(64), default="")
    chunk_type: Mapped[str] = mapped_column(String(20), default="child")
    parent_chunk_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("document_chunks.id", ondelete="SET NULL"), nullable=True, index=True
    )
    chunk_strategy: Mapped[str] = mapped_column(String(40), default="fixed_window")
    chunk_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    document: Mapped["DocumentModel"] = relationship(back_populates="all_chunks", overlaps="chunks")


class DocumentVersionModel(Base, UUIDMixin, TimestampMixin):
    """Versioned source metadata; content fields are never overwritten."""

    __tablename__ = "document_versions"
    __table_args__ = (
        UniqueConstraint("document_id", "version", name="uq_document_versions_doc_version"),
        Index("ix_document_versions_document_id", "document_id"),
        Index("ix_document_versions_status", "status"),
    )

    document_id: Mapped[str] = mapped_column(String(36), ForeignKey("documents.id"))
    version: Mapped[int] = mapped_column(Integer)
    title: Mapped[str] = mapped_column(String(255))
    filename: Mapped[str] = mapped_column(String(255))
    object_key: Mapped[str] = mapped_column(String(500))
    file_size: Mapped[int] = mapped_column(BigInteger, default=0)
    file_type: Mapped[str] = mapped_column(String(50))
    document_hash: Mapped[str] = mapped_column(String(64), default="")
    status: Mapped[str] = mapped_column(String(50), default="UPLOADING")
    parser_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    chunker_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    embedding_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)

    document: Mapped["DocumentModel"] = relationship(back_populates="versions")


class TenantCorpusVersionModel(Base, UUIDMixin, TimestampMixin):
    __tablename__ = "tenant_corpus_versions"
    __table_args__ = (UniqueConstraint("tenant_id", name="uq_tenant_corpus_versions_tenant"),)

    tenant_id: Mapped[str] = mapped_column(String(36), nullable=False)
    corpus_version: Mapped[int] = mapped_column(Integer, default=0)


class DocumentACLModel(Base, UUIDMixin):
    __tablename__ = "document_acl"

    # Each row grants exactly one principal type. Separate unique constraints
    # avoid MySQL's NULL-distinct composite-key semantics and make each grant
    # idempotent at the database boundary.
    __table_args__ = (
        CheckConstraint(
            "(department_id IS NOT NULL) + (role_id IS NOT NULL) + "
            "(user_id IS NOT NULL) = 1",
            name="ck_document_acl_exactly_one_principal",
        ),
        UniqueConstraint(
            "document_id",
            "department_id",
            name="uq_document_acl_doc_department",
        ),
        UniqueConstraint(
            "document_id",
            "role_id",
            name="uq_document_acl_doc_role",
        ),
        UniqueConstraint(
            "document_id",
            "user_id",
            name="uq_document_acl_doc_user",
        ),
    )

    document_id: Mapped[str] = mapped_column(String(36), ForeignKey("documents.id"))
    department_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("departments.id"))
    role_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("roles.id"))
    user_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("users.id"))

    document: Mapped["DocumentModel"] = relationship(back_populates="acl_entries")
