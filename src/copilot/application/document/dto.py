from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Application boundary DTO (returned by DocumentRepositoryPort, never ORM objects)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DocumentDTO:
    """Frozen application-layer document transfer object.

    The concrete DocumentRepository maps ``DocumentModel`` -> this DTO at the
    boundary; services and routers never see the ORM object.
    """

    id: str
    title: str
    filename: str
    object_key: str
    file_size: int
    file_type: str
    document_hash: str
    upload_user_id: str
    status: str
    tenant_id: str = "default"
    version: int = 1
    active_version: int = 1
    pending_version: int | None = None
    retry_count: int | None = None
    created_at: str | None = None


@dataclass(frozen=True)
class DocumentVersionDTO:
    """Immutable content snapshot processed by the document pipeline."""

    document_id: str
    version: int
    title: str
    filename: str
    object_key: str
    file_size: int
    file_type: str
    document_hash: str
    status: str
    parser_version: str | None = None
    chunker_version: str | None = None
    embedding_version: str | None = None
    error: str | None = None
    id: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


@dataclass(frozen=True)
class DocumentACLDTO:
    id: str
    document_id: str
    department_id: str | None = None
    role_id: str | None = None
    user_id: str | None = None


class DocumentUploadResponse(BaseModel):
    document_id: str
    status: str = "UPLOADING"


class DocumentResponse(BaseModel):
    id: str
    title: str
    filename: str
    file_size: int
    file_type: str
    status: str
    version: int = 1
    active_version: int = 1
    pending_version: int | None = None
    created_at: str | None = None


class DocumentContentUpdateResponse(BaseModel):
    document_id: str
    version: int
    active_version: int
    pending_version: int | None = None
    status: str
    changed: bool


class ACLUpdateRequest(BaseModel):
    department_ids: list[str] = []
    role_ids: list[str] = []
    user_ids: list[str] = []


class ACLResponse(BaseModel):
    document_id: str
    department_ids: list[str] = []
    role_ids: list[str] = []
    user_ids: list[str] = []
