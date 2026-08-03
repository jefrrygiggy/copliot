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
    retry_count: int | None = None
    created_at: str | None = None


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
    created_at: str | None = None


class ACLUpdateRequest(BaseModel):
    department_ids: list[str] = []
    role_ids: list[str] = []
    user_ids: list[str] = []


class ACLResponse(BaseModel):
    document_id: str
    department_ids: list[str] = []
    role_ids: list[str] = []
    user_ids: list[str] = []
