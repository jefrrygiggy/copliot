from pydantic import BaseModel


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
