"""Document management router (HTTP concerns only).

Phase-2 transaction ownership contract:
    Every write endpoint receives a :class:`~copilot.application.ports.UnitOfWork`
    (``get_uow``) and a :class:`~copilot.domain.auth.value_objects.SecurityContext`
    (``get_security_context``). The router constructs the service with the UoW,
    delegates the use case to the service, and commits exactly once via
    ``await uow.commit()``. The service flushes but NEVER commits; the router
    owns the single commit. Audit rows are written to the SAME UoW session so
    audit + write commit or roll back together.

Typed :class:`~copilot.domain.document.exceptions.DocumentError` subclasses
raised by the service are mapped to HTTP responses here (the router owns the
exception -> status mapping; no business logic). Validation failures
(non-retryable) -> 400; storage/publish transient failures (retryable) -> 503;
not found / illegal transition -> 404 / 409.

The upload body is consumed in bounded chunks against ``settings.MAX_UPLOAD_BYTES``
so an unbounded file is never pulled into memory; magic-byte / size / zip-bomb
validation runs in the service BEFORE any storage write or DB insert.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Response,
    UploadFile,
)

from copilot.application.audit.service import AuditLogService
from copilot.application.document.dto import (
    ACLResponse,
    ACLUpdateRequest,
    DocumentContentUpdateResponse,
    DocumentResponse,
    DocumentUploadResponse,
)
from copilot.application.document.service import DocumentService
from copilot.application.ports import UnitOfWork
from copilot.dependencies import get_uow
from copilot.domain.auth.value_objects import SecurityContext
from copilot.domain.document.exceptions import (
    DocumentError,
    DocumentNotFoundError,
    DocumentStatusError,
    DocumentVersionConflictError,
    FileSignatureMismatchError,
    InvalidFileTypeError,
    OversizedFileError,
    PublishError,
    StorageError,
)
from copilot.interfaces.users.router import get_security_context, require_permission, require_role

router = APIRouter(prefix="/documents", tags=["Document Management"])


def _parse_if_match(value: str | None) -> int:
    """Parse a strong/weak numeric ETag used for optimistic concurrency."""
    if value is None:
        raise HTTPException(
            status_code=428,
            detail="If-Match is required and must contain the current document version",
        )
    candidate = value.strip()
    if candidate.startswith("W/"):
        candidate = candidate[2:].strip()
    if len(candidate) >= 2 and candidate[0] == candidate[-1] == '"':
        candidate = candidate[1:-1]
    try:
        version = int(candidate)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="If-Match must be a positive integer version") from exc
    if version < 1:
        raise HTTPException(status_code=400, detail="If-Match must be a positive integer version")
    return version


def _map_document_error(err: DocumentError) -> HTTPException:
    """Map a typed DocumentError to an HTTPException (router-owned mapping).

    Retryable transient infra failures (StorageError / PublishError) -> 503.
    Non-retryable validation failures -> 400. Illegal status transition -> 409.
    Not found -> 404. The ``retryable`` flag is the source of truth for the
    4xx-vs-5xx split so the response reflects whether a retry could succeed.
    """
    retryable = bool(getattr(err, "retryable", False))
    if isinstance(err, DocumentNotFoundError):
        return HTTPException(status_code=404, detail=str(err) or "Document not found")
    if isinstance(err, DocumentStatusError):
        return HTTPException(status_code=409, detail=str(err) or "Illegal status transition")
    if isinstance(err, DocumentVersionConflictError):
        return HTTPException(status_code=409, detail=str(err) or "Document version conflict")
    if isinstance(err, (InvalidFileTypeError, OversizedFileError, FileSignatureMismatchError)):
        return HTTPException(status_code=400, detail=str(err) or "Invalid file")
    if isinstance(err, (StorageError, PublishError)):
        # Transient infra failure: the row is in a recoverable FAILED state
        # (retryable) or never created; surface 503 so the caller can retry.
        return HTTPException(status_code=503, detail=str(err) or "Transient storage/publish failure")
    if retryable:
        return HTTPException(status_code=503, detail=str(err) or "Transient failure")
    return HTTPException(status_code=400, detail=str(err) or "Document error")


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
    ctx: Annotated[SecurityContext, Depends(require_permission("document:write"))],
    file: Annotated[UploadFile, File()],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
    visibility: Annotated[
        Literal["public", "department", "role", "user"],
        Form(description="Required initial visibility for the document"),
    ],
    title: Annotated[str | None, Form()] = None,
    department_ids: Annotated[list[str] | None, Form()] = None,
    role_ids: Annotated[list[str] | None, Form()] = None,
    user_ids: Annotated[list[str] | None, Form()] = None,
) -> DocumentUploadResponse:
    """Upload a document for the authenticated principal.

    The file is read in bounded chunks (never the whole body at once) and
    validated (extension / MIME / signature / size / zip-bomb) inside the
    service BEFORE any storage write or DB insert. The UoW commits exactly
    once; audit + write share the transaction.
    """
    from copilot.application.document.validation import BoundedReader
    from copilot.config import settings

    service = DocumentService(uow)
    # Bound the read so an oversized body cannot be pulled into memory whole.
    reader = BoundedReader(file.file, limit=settings.MAX_UPLOAD_BYTES)
    chunks: list[bytes] = []
    try:
        while True:
            chunk = reader.read(64 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
    except OversizedFileError as err:
        raise HTTPException(
            status_code=413, detail=str(err) or "File exceeds the upload limit"
        ) from err
    data = b"".join(chunks)
    filename = file.filename or "unknown"
    effective_title = title or filename
    try:
        doc = await service.upload(
            ctx,
            filename,
            data,
            content_type=file.content_type or "",
            title=effective_title,
            visibility=visibility,
            department_ids=department_ids or [],
            role_ids=role_ids or [],
            user_ids=user_ids or [],
        )
        await AuditLogService(uow.session).record(
            "upload", "document", user_id=ctx.user_id, resource_id=str(doc.id)
        )
    except DocumentError as err:
        raise _map_document_error(err) from err
    await uow.commit()
    return DocumentUploadResponse(document_id=str(doc.id), status=doc.status)


@router.get("", response_model=list[DocumentResponse])
@router.get("/", response_model=list[DocumentResponse])
async def list_documents(
    ctx: Annotated[SecurityContext, Depends(get_security_context)],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
    page: int = 1,
    size: int = 20,
    offset: int | None = None,
    limit: int | None = None,
) -> list[DocumentResponse]:
    if offset is None:
        offset = (page - 1) * size
    if limit is None:
        limit = size
    service = DocumentService(uow)
    # ACL-scoped: non-admins only see documents in their accessible set (or
    # that they uploaded). Admins see all. Read-only: no commit needed.
    docs, _total = await service.list_for_principal(
        ctx=ctx,
        offset=offset,
        limit=limit,
    )
    return [
        DocumentResponse(
            id=str(d.id),
            title=d.title,
            filename=d.filename,
            file_size=d.file_size,
            file_type=d.file_type,
            status=d.status,
            version=d.version,
            active_version=d.active_version,
            pending_version=d.pending_version,
            created_at=str(d.created_at) if d.created_at else None,
        )
        for d in docs
    ]


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    response: Response,
    ctx: Annotated[SecurityContext, Depends(get_security_context)],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> DocumentResponse:
    service = DocumentService(uow)
    # ACL-scoped: a document that exists but is not accessible returns 404.
    try:
        doc = await service.get_for_principal(document_id, ctx=ctx)
    except DocumentNotFoundError as err:
        raise HTTPException(status_code=404, detail="Document not found") from err
    response.headers["ETag"] = f'"{doc.version}"'
    return DocumentResponse(
        id=str(doc.id),
        title=doc.title,
        filename=doc.filename,
        file_size=doc.file_size,
        file_type=doc.file_type,
        status=doc.status,
        version=doc.version,
        active_version=doc.active_version,
        pending_version=doc.pending_version,
    )


@router.put("/{document_id}/content", response_model=DocumentContentUpdateResponse)
async def replace_document_content(
    document_id: str,
    response: Response,
    ctx: Annotated[SecurityContext, Depends(require_permission("document:write"))],
    file: Annotated[UploadFile, File()],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
    if_match: Annotated[str | None, Header(alias="If-Match")] = None,
    title: Annotated[str | None, Form()] = None,
) -> DocumentContentUpdateResponse:
    """Replace source bytes while keeping the same logical document id.

    The full updated file is accepted, but processing is side-by-side: the
    current active version keeps serving queries until parse/embed/index of the
    pending version succeeds. ``If-Match`` closes concurrent lost updates.
    """
    from copilot.application.document.validation import BoundedReader
    from copilot.config import settings

    expected_version = _parse_if_match(if_match)
    reader = BoundedReader(file.file, limit=settings.MAX_UPLOAD_BYTES)
    chunks: list[bytes] = []
    try:
        while True:
            chunk = reader.read(64 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
    except OversizedFileError as err:
        raise HTTPException(
            status_code=413, detail=str(err) or "File exceeds the upload limit"
        ) from err

    service = DocumentService(uow)
    try:
        doc, changed = await service.replace_content(
            ctx,
            document_id,
            expected_version=expected_version,
            filename=file.filename or "unknown",
            data=b"".join(chunks),
            content_type=file.content_type or "",
            title=title,
        )
        await AuditLogService(uow.session).record(
            "content_update",
            "document",
            user_id=ctx.user_id,
            resource_id=document_id,
        )
    except DocumentError as err:
        raise _map_document_error(err) from err
    await uow.commit()
    response.headers["ETag"] = f'"{doc.version}"'
    return DocumentContentUpdateResponse(
        document_id=str(doc.id),
        version=doc.version,
        active_version=doc.active_version,
        pending_version=doc.pending_version,
        status="PROCESSING" if changed else doc.status,
        changed=changed,
    )


@router.delete("/{document_id}", status_code=204)
async def delete_document(
    document_id: str,
    actor_id: Annotated[str, Depends(require_role("ADMIN"))],
    ctx: Annotated[SecurityContext, Depends(get_security_context)],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> None:
    service = DocumentService(uow)
    try:
        await service.delete(document_id, ctx=ctx)
        await AuditLogService(uow.session).record(
            "delete", "document", user_id=actor_id, resource_id=document_id
        )
    except DocumentNotFoundError as err:
        raise HTTPException(status_code=404, detail="Document not found") from err
    except DocumentError as err:
        raise _map_document_error(err) from err
    await uow.commit()


@router.put("/{document_id}/acl")
async def update_acl(
    document_id: str,
    req: ACLUpdateRequest,
    actor_id: Annotated[str, Depends(require_role("ADMIN"))],
    ctx: Annotated[SecurityContext, Depends(get_security_context)],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> dict[str, str]:
    service = DocumentService(uow)
    try:
        await service.update_acl(
            ctx,
            document_id,
            req.department_ids,
            req.role_ids,
            req.user_ids,
        )
        await AuditLogService(uow.session).record(
            "acl_change", "document", user_id=actor_id, resource_id=document_id
        )
    except DocumentNotFoundError as err:
        raise HTTPException(status_code=404, detail="Document not found") from err
    except DocumentError as err:
        raise _map_document_error(err) from err
    await uow.commit()
    return {"status": "ok"}


@router.get("/{document_id}/acl", response_model=ACLResponse)
async def get_acl(
    document_id: str,
    actor_id: Annotated[str, Depends(require_role("ADMIN"))],
    ctx: Annotated[SecurityContext, Depends(get_security_context)],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> ACLResponse:
    service = DocumentService(uow)
    try:
        entries = await service.get_acl(ctx, document_id)
    except DocumentNotFoundError as err:
        raise HTTPException(status_code=404, detail="Document not found") from err
    return ACLResponse(
        document_id=document_id,
        department_ids=[item.department_id for item in entries if item.department_id],
        role_ids=[item.role_id for item in entries if item.role_id],
        user_ids=[item.user_id for item in entries if item.user_id],
    )


@router.post("/{document_id}/retry")
async def retry_document(
    document_id: str,
    actor_id: Annotated[str, Depends(require_role("ADMIN"))],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> dict[str, Any]:
    """Retry processing a failed document (admin only).

    Business rules (document must exist, be FAILED, below the retry cap) are
    owned by :meth:`DocumentService.retry`; the router only handles HTTP and
    the audit + commit. A fresh versioned ``document.parse`` event is appended
    to the transaction-bound Outbox and published asynchronously.
    """
    service = DocumentService(uow)
    try:
        doc = await service.retry(document_id)
        await AuditLogService(uow.session).record(
            "retry", "document", user_id=actor_id, resource_id=str(doc.id)
        )
    except DocumentNotFoundError as err:
        raise HTTPException(status_code=404, detail="Document not found") from err
    except DocumentStatusError as err:
        # Illegal retry (not FAILED, or max retries exceeded) -> 409.
        raise HTTPException(
            status_code=409, detail=str(err) or "Document cannot be retried"
        ) from err
    except PublishError as err:
        raise HTTPException(
            status_code=503, detail=str(err) or "Transient publish failure"
        ) from err
    await uow.commit()
    return {"status": "retried", "retry_count": doc.retry_count or 0}


@router.post("/{document_id}/reprocess")
async def reprocess_document(
    document_id: str,
    actor_id: Annotated[str, Depends(require_role("ADMIN"))],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> dict[str, Any]:
    """Rebuild a READY/FAILED document from its existing MinIO object."""
    service = DocumentService(uow)
    try:
        doc = await service.reprocess(document_id)
        await AuditLogService(uow.session).record(
            "reprocess", "document", user_id=actor_id, resource_id=str(doc.id)
        )
    except DocumentNotFoundError as err:
        raise HTTPException(status_code=404, detail="Document not found") from err
    except DocumentStatusError as err:
        raise HTTPException(
            status_code=409, detail=str(err) or "Document cannot be reprocessed"
        ) from err
    except PublishError as err:
        raise HTTPException(
            status_code=503, detail=str(err) or "Transient publish failure"
        ) from err
    await uow.commit()
    return {"status": "reprocessing", "version": doc.version}
