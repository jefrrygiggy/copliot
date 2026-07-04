from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID


@dataclass
class Document:
    id: UUID
    tenant_id: UUID | None = None
    title: str = ""
    filename: str = ""
    object_key: str = ""
    file_size: int = 0
    file_type: str = ""
    document_hash: str = ""
    upload_user_id: UUID | None = None
    status: str = "UPLOADING"  # UPLOADING, PROCESSING, READY, FAILED
    created_at: datetime | None = None


@dataclass
class DocumentChunk:
    id: UUID
    document_id: UUID
    chunk_index: int = 0
    chunk_text: str = ""
    chunk_hash: str = ""
    created_at: datetime | None = None


@dataclass
class DocumentACL:
    id: UUID
    document_id: UUID
    department_id: UUID | None = None
    role_id: UUID | None = None
