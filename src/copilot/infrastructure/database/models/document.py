from sqlalchemy import BigInteger, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from copilot.infrastructure.database.models.base import Base, TimestampMixin, UUIDMixin


class DocumentModel(Base, UUIDMixin, TimestampMixin):
    __tablename__ = "documents"

    tenant_id: Mapped[str | None] = mapped_column(String(36))
    title: Mapped[str] = mapped_column(String(255))
    filename: Mapped[str] = mapped_column(String(255))
    object_key: Mapped[str] = mapped_column(String(500))
    file_size: Mapped[int] = mapped_column(BigInteger, default=0)
    file_type: Mapped[str] = mapped_column(String(50))
    document_hash: Mapped[str] = mapped_column(String(64), default="")
    upload_user_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("users.id"))
    status: Mapped[str] = mapped_column(String(50), default="UPLOADING")
    version: Mapped[int] = mapped_column(Integer, default=1)
    retry_count: Mapped[int] = mapped_column(Integer, default=0)

    chunks: Mapped[list["DocumentChunkModel"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )
    acl_entries: Mapped[list["DocumentACLModel"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class DocumentChunkModel(Base, UUIDMixin):
    __tablename__ = "document_chunks"

    document_id: Mapped[str] = mapped_column(String(36), ForeignKey("documents.id"))
    chunk_index: Mapped[int] = mapped_column(Integer)
    chunk_text: Mapped[str] = mapped_column(Text)
    chunk_hash: Mapped[str] = mapped_column(String(64), default="")

    document: Mapped["DocumentModel"] = relationship(back_populates="chunks")


class DocumentACLModel(Base, UUIDMixin):
    __tablename__ = "document_acl"

    document_id: Mapped[str] = mapped_column(String(36), ForeignKey("documents.id"))
    department_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("departments.id"))
    role_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("roles.id"))

    document: Mapped["DocumentModel"] = relationship(back_populates="acl_entries")
