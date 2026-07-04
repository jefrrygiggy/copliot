from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.application.audit.service import AuditLogService
from copilot.application.document.dto import ACLUpdateRequest, DocumentResponse, DocumentUploadResponse
from copilot.application.document.service import DocumentService
from copilot.dependencies import get_db
from copilot.domain.document.exceptions import DocumentNotFoundError, InvalidFileTypeError
from copilot.infrastructure.database.models.user import UserModel
from copilot.interfaces.users.router import get_current_user, require_role

router = APIRouter(prefix="/documents", tags=["Document Management"])


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    title: str = Form(None),
    user: UserModel = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> DocumentUploadResponse:
    service = DocumentService(db)
    data = await file.read()
    effective_title = title or file.filename or "unknown"
    doc = await service.upload(effective_title, data, str(user.id), file.content_type or "")
    try:
        await AuditLogService(db).record("upload", "document", user_id=str(user.id), resource_id=str(doc.id))
    except Exception:
        pass  # audit failure must not block upload
    await db.commit()
    return DocumentUploadResponse(document_id=str(doc.id), status=doc.status)


@router.get("", response_model=list[DocumentResponse])
@router.get("/", response_model=list[DocumentResponse])
async def list_documents(
    page: int = 1,
    size: int = 20,
    offset: int | None = None,
    limit: int | None = None,
    user: UserModel = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[DocumentResponse]:
    # Support both page/size and offset/limit
    if offset is None:
        offset = (page - 1) * size
    if limit is None:
        limit = size
    service = DocumentService(db)
    docs, _ = await service.list(offset, limit)
    return [
        DocumentResponse(
            id=str(d.id),
            title=d.title,
            filename=d.filename,
            file_size=d.file_size,
            file_type=d.file_type,
            status=d.status,
            created_at=str(d.created_at) if d.created_at else None,
        )
        for d in docs
    ]


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    user: UserModel = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> DocumentResponse:
    service = DocumentService(db)
    doc = await service.get(document_id)
    return DocumentResponse(
        id=str(doc.id),
        title=doc.title,
        filename=doc.filename,
        file_size=doc.file_size,
        file_type=doc.file_type,
        status=doc.status,
    )


@router.delete("/{document_id}", status_code=204)
async def delete_document(
    document_id: str,
    user: UserModel = Depends(require_role("ADMIN")),
    db: AsyncSession = Depends(get_db),
) -> None:
    service = DocumentService(db)
    await service.delete(document_id)
    try:
        await AuditLogService(db).record("delete", "document", user_id=str(user.id), resource_id=document_id)
    except Exception:
        pass
    await db.commit()


@router.put("/{document_id}/acl")
async def update_acl(
    document_id: str,
    req: ACLUpdateRequest,
    user: UserModel = Depends(require_role("ADMIN")),
    db: AsyncSession = Depends(get_db),
) -> dict[str, str]:
    service = DocumentService(db)
    await service.update_acl(document_id, req.department_ids, req.role_ids)
    try:
        await AuditLogService(db).record("acl_change", "document", user_id=str(user.id), resource_id=document_id)
    except Exception:
        pass
    await db.commit()
    return {"status": "ok"}


@router.post("/{document_id}/retry")
async def retry_document(
    document_id: str,
    user: UserModel = Depends(require_role("ADMIN")),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Retry processing a failed document."""
    service = DocumentService(db)
    doc = await service.repo.get_by_id(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    if doc.status not in ("FAILED",):
        raise HTTPException(status_code=400, detail="Document is not in FAILED status")
    if (doc.retry_count or 0) >= 3:
        raise HTTPException(status_code=400, detail="Max retries exceeded")

    doc.retry_count = (doc.retry_count or 0) + 1
    doc.status = "PROCESSING"
    await db.commit()

    try:
        from copilot.infrastructure.rabbitmq.publisher import rabbitmq_publisher
        await rabbitmq_publisher.publish("document.parse", {
            "document_id": str(doc.id),
            "object_key": doc.object_key,
            "file_type": doc.file_type,
        })
    except Exception:
        pass

    return {"status": "retried", "retry_count": doc.retry_count}
