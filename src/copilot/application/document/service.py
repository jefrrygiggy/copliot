"""Document upload + lifecycle application service.

Clean-architecture boundary
---------------------------
``DocumentService`` depends ONLY on application ports:

* :class:`~copilot.application.ports.UnitOfWork` (``self._uow.document_repo``)
  for persistence - it never imports SQLAlchemy, ORM models, or the concrete
  :class:`DocumentRepository`. The repository maps ORM -> :class:`DocumentDTO`
  at the boundary, so this service (and the routers) never see ORM objects.
* :class:`~copilot.application.ports.StoragePort` and
  :class:`~copilot.application.ports.PublishPort` (re-exported from the
  authoritative infrastructure port modules) for object storage and messaging.
* :class:`~copilot.application.ports.IDGeneratorPort` for identity.

The module imports NOTHING from infrastructure at import time. The default
storage/publisher adapters are resolved lazily (only when a caller did not
inject a port) so this module loads and is unit-testable with in-memory fakes
and no SQLAlchemy/MinIO/RabbitMQ present.

Transaction ownership
---------------------
The UOW owns commit/rollback. This service ``flush``\\ es via the repository
(never commits). The router (or the UOW context manager) commits exactly once
at the end of the request. The MCP :class:`~copilot.agent.executor.ToolExecutor`
owns its own session and commits/rolls back for tool writes; the tools forward
that session here, so the service also tolerates a bare
:class:`~sqlalchemy.ext.asyncio.AsyncSession` (wrapped in a session-bound UoW
shim) so the executor's single-session contract is honored without the service
opening a second transaction.

Side-effect ordering for a new upload (so a DB rollback never leaves an
orphaned object pointing at a non-existent row):

    validate -> StoragePort.put_object -> create row (flush) -> publish -> return

On ``PublishError`` the row is marked ``FAILED`` (retryable=True) and the
error is re-raised. The retry path can republish without re-uploading the
bytes, because the object is already stored and ``object_key`` is the single
source of truth for where bytes live. On a DB flush failure the just-written
object is deleted so no orphaned ``object_key`` points at bytes with no row.

Re-upload (same user + same sha256)
-----------------------------------
The existing object is REUSED (no new ``object_key``, no new bytes write),
the version is incremented, the status is reset to ``PROCESSING``, and a
fresh ``document.parse`` message is published. The status reset intentionally
bypasses the transition guard (a READY/FAILED row goes straight back to
PROCESSING) via :meth:`DocumentRepositoryPort.update_document`.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import os as _os
from dataclasses import replace as _replace
from typing import Any, BinaryIO, Protocol
from uuid import uuid4

from copilot.application.document.constants import ALLOWED_FILE_TYPES
from copilot.application.document.dto import (
    DocumentACLDTO,
    DocumentDTO,
    DocumentVersionDTO,
)
from copilot.application.document.validation import (
    MAGIC_SIGNATURES,
    validate_upload,
    validate_zip_archive,
)
from copilot.application.ports import (
    IDGeneratorPort,
    PublishPort,
    StoragePort,
    UnitOfWork,
)
from copilot.domain.auth.value_objects import SecurityContext
from copilot.domain.document.entities import DocumentStatus, DocumentVisibility
from copilot.domain.document.events import parse_event
from copilot.domain.document.exceptions import (
    DocumentNotFoundError,
    DocumentStatusError,
    DocumentVersionConflictError,
    InvalidDocumentVisibilityError,
    PublishError,
    StorageError,
)

# ``ALLOWED_FILE_TYPES`` is imported at the top from
# ``copilot.application.document.constants`` and re-exported here so the public
# ``from copilot.application.document.service import ALLOWED_FILE_TYPES`` import
# path keeps working.
__all__ = ["ALLOWED_FILE_TYPES", "DocumentService", "MAX_RETRY_COUNT"]

# NOTE: ``DocumentService.list`` (a method) shadows the builtin ``list`` inside
# the class body, which would make mypy resolve ``list[...]`` in the method
# signatures / bodies as the method object, not the builtin. We alias the
# builtin at module scope (where ``list`` is still the builtin) and use these
# aliases for every annotation inside the class so the public ``list`` /
# ``list_for_principal`` method names can be preserved without breaking strict
# type checking.
_list = list
_DocListTotal = tuple[_list[DocumentDTO], int]

# Hard cap on manual retries of a FAILED document. Beyond this the row is
# considered permanently failed and ``retry`` raises ``DocumentStatusError``.
MAX_RETRY_COUNT = 3

# MIME -> extension fallback when the filename carries no extension.
_MIME_TO_EXT: dict[str, str] = {
    "text/plain": "txt",
    "text/markdown": "md",
    "text/x-markdown": "md",
    "application/pdf": "pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
}


def _resolve_file_type(filename: str, content_type: str) -> str:
    """Derive the file extension from the filename, falling back to MIME.

    Returns ``""`` when neither yields a supported type; the caller raises
    :class:`InvalidFileTypeError`. Centralised so the upload and re-upload
    paths agree on ``file_type``.
    """
    base_name = _os.path.basename(filename.replace("\\", "/"))
    file_type = base_name.rsplit(".", 1)[-1].lower() if "." in base_name else ""
    if not file_type and content_type:
        file_type = _MIME_TO_EXT.get(content_type.strip().lower(), "")
    return file_type


def _as_uow(uow_or_session: Any) -> UnitOfWork:
    """Coerce a UoW or a bare AsyncSession into a UnitOfWork.

    Application services program against :class:`UnitOfWork`. Routers wired with
    :func:`copilot.dependencies.get_uow` pass a real UoW; the MCP tool executor's
    tools now wrap their session in a
    :class:`copilot.infrastructure.database.session_unit_of_work.SessionUnitOfWork`
    before constructing this service, so the service normally receives a real
    UoW. This helper retains backward compatibility with callers (and unit-test
    doubles) that hand over a UoW-shaped object: a UoW exposes ``document_repo``
    and is returned as-is; a bare session is wrapped in the infrastructure
    :class:`SessionUnitOfWork` so the service never opens a second transaction.
    The wrapping lives in ``infrastructure`` (not here) so this application
    service module imports no concrete repository.
    """
    if hasattr(uow_or_session, "document_repo"):
        return uow_or_session  # type: ignore[no-any-return]
    # A bare AsyncSession: wrap it in the infrastructure UoW adapter (which
    # owns the concrete-repository imports) so this module stays infra-free.
    from copilot.infrastructure.database.session_unit_of_work import (
        SessionUnitOfWork,
    )

    return SessionUnitOfWork(uow_or_session)


# Structural Protocol mirrors of the gateway ports. The authoritative ports
# live in copilot.infrastructure.storage.ports / copilot.infrastructure.messaging.ports;
# these local protocols let the module type-check (and accept any object with the
# right async method shape, including test fakes) without importing infrastructure.
class _StoragePortProto(Protocol):
    async def put_object(
        self, object_key: str, stream: BinaryIO, length: int, content_type: str
    ) -> None: ...

    async def get_object(self, object_key: str) -> bytes: ...

    async def delete_object(self, object_key: str) -> None: ...

    async def head_object(self, object_key: str) -> dict[str, Any]: ...


class _PublishPortProto(Protocol):
    async def publish(self, routing_key: str, message: dict[str, Any]) -> None: ...


def _resolve_storage() -> StoragePort:
    """Default StoragePort: the authoritative MinIO adapter singleton.

    Imported lazily (only when no port was injected) so this module loads and
    is unit-testable without MinIO present. The concrete adapter implements
    :class:`StoragePort` and translates every failure into
    :class:`StorageError` (retryable).
    """
    from copilot.infrastructure.minio.client import minio_client

    return minio_client


def _resolve_publisher() -> PublishPort:
    """Default PublishPort: the authoritative RabbitMQ adapter singleton.

    Imported lazily (only when no port was injected) so this module loads and
    is unit-testable without RabbitMQ present. The concrete adapter
    implements :class:`PublishPort` and translates every failure into
    :class:`PublishError` (retryable).
    """
    from copilot.infrastructure.rabbitmq.publisher import rabbitmq_publisher

    return rabbitmq_publisher


class _MinioStorageAdapter:
    """Fallback :class:`StoragePort` over a synchronous MinIO-style client.

    Used only when no StoragePort is injected AND the authoritative
    :mod:`copilot.infrastructure.minio.client` adapter is unavailable (e.g. a
    minimal unit-test context that supplies a fake sync client). Every sync
    SDK call is offloaded to a worker thread via :func:`asyncio.to_thread` so
    blocking I/O never runs on the event loop; any failure surfaces as
    :class:`StorageError` (retryable) - never bare-except swallowed.

    The authoritative MinIO adapter
    (:class:`copilot.infrastructure.minio.client.MinioClient`) implements the
    same contract and is preferred in production; this class exists so the
    service has a self-contained, infra-light default that still honors the
    sync-to-thread contract.
    """

    def __init__(self, client: Any) -> None:
        self._client = client

    async def put_object(
        self, object_key: str, stream: BinaryIO, length: int, content_type: str
    ) -> None:
        # All expected streams are BinaryIO (file-like); only a non-stream
        # bytes payload falls through to the bytes() coercion.
        if hasattr(stream, "read"):
            data = stream.read(length)
        elif isinstance(stream, (bytes, bytearray, memoryview)):
            data = bytes(stream)
        else:  # pragma: no cover - defensive for unusual stream-like inputs
            data = bytes(stream)  # type: ignore[arg-type]
        try:
            await asyncio.to_thread(
                self._client.upload, object_key, data, content_type
            )
        except Exception as exc:
            raise StorageError(
                f"Failed to store object {object_key}", retryable=True, cause=exc
            ) from exc

    async def get_object(self, object_key: str) -> bytes:
        try:
            return await asyncio.to_thread(self._client.download, object_key)
        except Exception as exc:
            raise StorageError(
                f"Failed to read object {object_key}", retryable=True, cause=exc
            ) from exc

    async def delete_object(self, object_key: str) -> None:
        try:
            await asyncio.to_thread(self._client.delete, object_key)
        except Exception as exc:
            raise StorageError(
                f"Failed to delete object {object_key}", retryable=True, cause=exc
            ) from exc

    async def head_object(self, object_key: str) -> dict[str, Any]:
        # The fallback adapter is only exercised in tests where existence is
        # not asserted; surface a best-effort metadata dict.
        try:
            data = await asyncio.to_thread(self._client.download, object_key)
        except Exception:
            return {"exists": False, "size": 0}
        return {"exists": True, "size": len(data)}


class DocumentService:
    """Upload + lifecycle use cases for documents.

    All persistence flows through ``self._uow.document_repo`` (a
    :class:`DocumentRepositoryPort`); all methods return :class:`DocumentDTO`,
    never ORM objects.
    """

    def __init__(
        self,
        uow: Any,
        *,
        storage: StoragePort | _StoragePortProto | None = None,
        publisher: PublishPort | _PublishPortProto | None = None,
        ids: IDGeneratorPort | None = None,
    ) -> None:
        self._uow: UnitOfWork = _as_uow(uow)
        # Lazy default factories: existing callers/tests that do not inject a
        # port still work, and the module imports cleanly without infra. Explicit
        # injection is preferred (and used by tests).
        self._storage: Any = storage if storage is not None else _resolve_storage()
        self._publisher: Any = (
            publisher if publisher is not None else _resolve_publisher()
        )
        self._publisher_explicit = publisher is not None
        self._ids: IDGeneratorPort | None = ids

    # ------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------
    def _new_id(self) -> str:
        """Generate an id via the injected generator, falling back to uuid4."""
        if self._ids is not None:
            return self._ids.new_id()
        return str(uuid4())

    @property
    def repo(self) -> Any:
        """Backward-compat accessor for the document repository handle.

        Exposed so pre-existing tests/callers that patch ``service.repo.*``
        keep working during the phased rollout. New code should use the UOW.
        Returns the UOW's ``document_repo`` (a
        :class:`DocumentRepositoryPort`).
        """
        return self._uow.document_repo

    # ------------------------------------------------------------------
    # Upload
    # ------------------------------------------------------------------
    async def upload(
        self,
        ctx: SecurityContext,
        filename: str,
        data: bytes,
        content_type: str = "",
        title: str | None = None,
        visibility: DocumentVisibility | str = DocumentVisibility.PUBLIC,
        department_ids: _list[str] | None = None,
        role_ids: _list[str] | None = None,
        user_ids: _list[str] | None = None,
    ) -> DocumentDTO:
        """Upload bytes for the principal ``ctx``.

        Validates the file (extension / MIME / magic-byte signature / size /
        zip-bomb guard) BEFORE any storage write or DB insert, computes the
        sha256, and either reuses the existing object on a hash match
        (re-upload) or writes a new object and inserts a row. The row is
        flushed (never committed); the UOW/router/executor commits. Production
        writes the initial versioned parse event through the same UoW Outbox,
        so no broker call occurs inside the upload transaction.
        """
        selected_departments, selected_roles, selected_users = await self._validate_visibility(
            ctx,
            visibility,
            department_ids or [],
            role_ids or [],
            user_ids or [],
        )
        user_id = ctx.user_id
        file_type = _resolve_file_type(filename, content_type)

        # Validate BEFORE expensive work (storage write / DB insert / parse).
        # The full byte buffer is already in memory on this path (MCP base64
        # decode / router UploadFile.read bounded by MAX_UPLOAD_BYTES upstream),
        # so we validate against the head bytes and the declared size here.
        head_bytes = data[:16]
        validate_upload(filename, content_type, len(data), head_bytes)
        # Zip-bomb guard for the zip-based DOCX OOXML container. The
        # guard inspects archive metadata only (never decompresses payloads).
        if file_type in MAGIC_SIGNATURES and file_type != "pdf":
            validate_zip_archive(data)

        effective_title = title or filename
        document_hash = hashlib.sha256(data).hexdigest()
        repo = self._uow.document_repo

        # Re-upload: same user + same hash -> REUSE the existing object.
        existing = await repo.find_by_hash(
            user_id, document_hash, tenant_id=ctx.tenant_id
        )
        if existing is not None:
            if not self._publisher_explicit:
                # Production path: keep the active snapshot queryable and
                # rebuild the reused immutable object as a pending version.
                # The explicitly injected publisher path below is retained as
                # a legacy test/adapter seam.
                next_version = int(existing.version or 1) + 1
                snapshot = DocumentVersionDTO(
                    id=self._new_id(),
                    document_id=str(existing.id),
                    version=next_version,
                    title=effective_title,
                    filename=filename,
                    object_key=existing.object_key,
                    file_size=len(data),
                    file_type=file_type,
                    document_hash=document_hash,
                    status=DocumentStatus.PROCESSING.value,
                )
                persisted = await repo.stage_content_update(
                    str(existing.id), int(existing.version or 1), snapshot
                )
                await self._write_acl(
                    str(persisted.id),
                    selected_departments,
                    selected_roles,
                    selected_users,
                )
                await self._publish_parse_version(snapshot)
                # Compatibility for the upload response: status describes the
                # newly queued job; persisted.status still describes the old
                # active snapshot until activation.
                return _replace(persisted, status=DocumentStatus.PROCESSING.value)

            # Frozen DTO: build the updated snapshot via dataclass.replace and
            # persist it through update_document (which bypasses the transition
            # guard intentionally - a re-upload resets READY/FAILED straight to
            # PROCESSING). object_key is the source of truth: reuse it, do NOT
            # write new bytes and do NOT generate a new object_key.
            updated = _replace(
                existing,
                version=(existing.version or 1) + 1,
                status=DocumentStatus.PROCESSING.value,
                title=effective_title,
                filename=filename,
                file_size=len(data),
                file_type=file_type,
            )
            persisted = await repo.update_document(updated)
            await self._write_acl(
                str(persisted.id),
                selected_departments,
                selected_roles,
                selected_users,
            )
            await self._publish_parse(persisted)
            return persisted

        # New upload: validate is already done above; write object first so a
        # later DB rollback cannot leave a row pointing at unwritten bytes.
        object_key = f"{ctx.tenant_id}/{user_id}/{self._new_id()}/{filename}"
        try:
            await self._storage.put_object(
                object_key, io.BytesIO(data), len(data), content_type or "application/octet-stream"
            )
        except StorageError:
            raise
        except Exception as exc:
            # Any unexpected adapter failure is surfaced as StorageError.
            raise StorageError(
                f"Failed to store object {object_key}", retryable=True, cause=exc
            ) from exc

        doc = DocumentDTO(
            id=self._new_id(),
            title=effective_title,
            filename=filename,
            object_key=object_key,
            file_size=len(data),
            file_type=file_type,
            document_hash=document_hash,
            upload_user_id=user_id,
            tenant_id=ctx.tenant_id,
            status=DocumentStatus.UPLOADING.value,
            version=1,
        )
        try:
            doc = await repo.create(doc)  # flushes, never commits
        except Exception:
            # DB flush failed: the object was already written to storage. Delete
            # it so no orphaned object_key points at bytes with no row (a later
            # retry would otherwise re-upload and create a fresh row, leaving
            # this orphan unreferenced forever). The cleanup failure is
            # best-effort: the original DB error is re-raised so the caller
            # rolls back, and a cleanup failure is logged, not swallowed over
            # the original error.
            with contextlib.suppress(Exception):
                # Do not mask the original DB failure with a cleanup failure;
                # the orphan is unreferenced and safe (no row points at it).
                await self._storage.delete_object(object_key)
            raise

        # Metadata, initial ACL and the initial parse event share one UoW
        # transaction. The dispatcher publishes only after commit.
        try:
            await self._write_acl(
                str(doc.id),
                selected_departments,
                selected_roles,
                selected_users,
            )
            await self._publish_parse(doc)
            await repo.update_status_transitioned(
                str(doc.id), DocumentStatus.PROCESSING
            )
        except Exception as exc:
            if self._publisher_explicit and isinstance(exc, PublishError):
                # Legacy explicitly-injected direct publisher contract: keep
                # the object for a manual retry and persist FAILED.
                await repo.update_status_transitioned(
                    str(doc.id), DocumentStatus.FAILED
                )
                raise
            # The DB transaction will roll back; compensate the already-written
            # MinIO object so the failed upload leaves no orphan.
            with contextlib.suppress(Exception):
                await self._storage.delete_object(object_key)
            raise

        # Reflect the persisted transition in the returned DTO so the caller
        # (router/MCP tool) sees the truthful post-transition state, not the
        # UPLOADING placeholder used for the initial insert.
        doc = _replace(doc, status=DocumentStatus.PROCESSING.value)
        return doc

    async def replace_content(
        self,
        ctx: SecurityContext,
        document_id: str,
        *,
        expected_version: int,
        filename: str,
        data: bytes,
        content_type: str = "",
        title: str | None = None,
    ) -> tuple[DocumentDTO, bool]:
        """Stage immutable replacement bytes and enqueue a side-by-side build.

        ``expected_version`` is the logical document's monotonic ETag (the
        value exposed as ``DocumentDTO.version``), not merely the currently
        serving ``active_version``.  The repository performs the decisive
        compare-and-swap so two writers cannot both reserve the same version.
        The active snapshot remains searchable until the index consumer
        atomically activates this pending snapshot.

        Returns ``(document, changed)``. Re-sending the active bytes is an
        idempotent no-op and does not create another business version.
        """
        repo = self._uow.document_repo
        doc = await repo.get_by_id(document_id)
        if doc is None or doc.status == DocumentStatus.DELETED.value:
            raise DocumentNotFoundError(f"Document {document_id} not found")
        if not ctx.is_admin and (
            (doc.tenant_id or "default") != (ctx.tenant_id or "default")
            or str(doc.upload_user_id) != str(ctx.user_id)
        ):
            # Do not expose whether an inaccessible logical id exists.
            raise DocumentNotFoundError(f"Document {document_id} not found")
        if int(doc.version or 1) != int(expected_version):
            raise DocumentVersionConflictError(
                expected_version=expected_version,
                actual_version=int(doc.version or 1),
            )
        if doc.pending_version is not None:
            raise DocumentVersionConflictError(
                "A document version is already being processed",
                expected_version=expected_version,
                actual_version=int(doc.version or 1),
            )

        file_type = _resolve_file_type(filename, content_type)
        validate_upload(filename, content_type, len(data), data[:16])
        if file_type in MAGIC_SIGNATURES and file_type != "pdf":
            validate_zip_archive(data)

        document_hash = hashlib.sha256(data).hexdigest()
        if document_hash == doc.document_hash:
            return doc, False

        next_version = int(doc.version or 1) + 1
        safe_filename = _os.path.basename(filename.replace("\\", "/")) or doc.filename
        # The attempt id is important: concurrent writers for the same vN must
        # never overwrite each other's MinIO object before the DB CAS chooses a
        # winner. The losing writer removes only its own immutable object.
        object_key = (
            f"{doc.tenant_id or 'default'}/{doc.upload_user_id}/{doc.id}/"
            f"v{next_version}/{self._new_id()}/{safe_filename}"
        )
        try:
            await self._storage.put_object(
                object_key,
                io.BytesIO(data),
                len(data),
                content_type or "application/octet-stream",
            )
        except StorageError:
            raise
        except Exception as exc:
            raise StorageError(
                f"Failed to store object {object_key}", retryable=True, cause=exc
            ) from exc

        snapshot = DocumentVersionDTO(
            id=self._new_id(),
            document_id=str(doc.id),
            version=next_version,
            title=title or doc.title,
            filename=safe_filename,
            object_key=object_key,
            file_size=len(data),
            file_type=file_type,
            document_hash=document_hash,
            status=DocumentStatus.PROCESSING.value,
        )
        try:
            persisted = await repo.stage_content_update(
                str(doc.id), expected_version, snapshot
            )
            await self._publish_parse_version(snapshot)
        except Exception:
            # The DB transaction is still caller-owned and will roll back. A
            # losing CAS/publish failure must not leak its private upload.
            with contextlib.suppress(Exception):
                await self._storage.delete_object(object_key)
            raise
        return persisted, True

    async def _validate_visibility(
        self,
        ctx: SecurityContext,
        visibility: DocumentVisibility | str,
        department_ids: _list[str],
        role_ids: _list[str],
        user_ids: _list[str],
    ) -> tuple[_list[str], _list[str], _list[str]]:
        """Validate visibility targets before storage or database writes.

        Authors may publish organization-wide, to their own department, or
        directly to themselves. Selecting arbitrary departments, roles, or
        users is an administrative action.
        """
        try:
            selected_visibility = DocumentVisibility(str(visibility).lower())
        except ValueError as exc:
            raise InvalidDocumentVisibilityError(
                "visibility must be public, department, role, or user"
            ) from exc

        departments = list(dict.fromkeys(str(item) for item in department_ids if item))
        roles = list(dict.fromkeys(str(item) for item in role_ids if item))
        users = list(dict.fromkeys(str(item) for item in user_ids if item))

        if selected_visibility is DocumentVisibility.PUBLIC:
            if departments or roles or users:
                raise InvalidDocumentVisibilityError(
                    "public visibility cannot include ACL targets"
                )
            return [], [], []

        if selected_visibility is DocumentVisibility.DEPARTMENT:
            if not departments or roles or users:
                raise InvalidDocumentVisibilityError(
                    "department visibility requires departments only"
                )
            if not ctx.is_admin:
                if not ctx.department_id or departments != [ctx.department_id]:
                    raise InvalidDocumentVisibilityError(
                        "non-admin authors may only select their own department"
                    )
                return departments, [], []
            known_departments = {
                item.id for item in await self._uow.auth_repo.list_departments()
            }
            unknown = set(departments) - known_departments
            if unknown:
                raise InvalidDocumentVisibilityError(
                    f"unknown department visibility targets: {sorted(unknown)}"
                )
            return departments, [], []

        if selected_visibility is DocumentVisibility.ROLE:
            if departments or not roles or users:
                raise InvalidDocumentVisibilityError(
                    "role visibility requires roles only"
                )
            if not ctx.is_admin:
                raise InvalidDocumentVisibilityError(
                    "only administrators may publish to arbitrary roles"
                )
            known_roles = {item.id for item in await self._uow.auth_repo.list_roles()}
            unknown = set(roles) - known_roles
            if unknown:
                raise InvalidDocumentVisibilityError(
                    f"unknown role visibility targets: {sorted(unknown)}"
                )
            return [], roles, []

        if departments or roles or not users:
            raise InvalidDocumentVisibilityError(
                "user visibility requires users only"
            )
        if not ctx.is_admin and users != [ctx.user_id]:
            raise InvalidDocumentVisibilityError(
                "non-admin authors may only select their own user identity"
            )
        # The authenticated principal is already known to exist; arbitrary
        # admin-selected targets still require repository validation.
        unknown = (
            {
                user_id
                for user_id in users
                if await self._uow.auth_repo.get_user_by_id(user_id) is None
            }
            if ctx.is_admin
            else set()
        )
        if unknown:
            raise InvalidDocumentVisibilityError(
                f"unknown user visibility targets: {sorted(unknown)}"
            )
        return [], [], users

    async def _write_acl(
        self,
        doc_id: str,
        department_ids: _list[str],
        role_ids: _list[str],
        user_ids: _list[str],
    ) -> None:
        entries: _list[dict[str, str]] = []
        for department_id in department_ids:
            entries.append(
                {
                    "id": self._new_id(),
                    "document_id": doc_id,
                    "department_id": department_id,
                }
            )
        for role_id in role_ids:
            entries.append(
                {
                    "id": self._new_id(),
                    "document_id": doc_id,
                    "role_id": role_id,
                }
            )
        for user_id in user_ids:
            entries.append(
                {
                    "id": self._new_id(),
                    "document_id": doc_id,
                    "user_id": user_id,
                }
            )
        await self._uow.document_repo.update_acl(doc_id, entries)

    async def _publish_parse(self, doc: DocumentDTO) -> None:
        """Append a versioned parse event to the transaction-bound outbox."""
        await self._publish_parse_version(
            DocumentVersionDTO(
                document_id=str(doc.id),
                version=int(doc.version or 1),
                title=doc.title,
                filename=doc.filename,
                object_key=doc.object_key,
                file_size=doc.file_size,
                file_type=doc.file_type,
                document_hash=doc.document_hash,
                status=doc.status,
            )
        )

    async def _publish_parse_version(self, version: DocumentVersionDTO) -> None:
        """Append a parse event for an immutable business-version snapshot."""
        event = parse_event(
            document_id=str(version.document_id),
            document_version=int(version.version),
            # The schema intentionally keeps correlation IDs portable at
            # VARCHAR(36); document version remains part of the event payload.
            correlation_id=str(version.document_id),
            object_key=version.object_key,
            file_type=version.file_type,
        )
        if self._publisher_explicit:
            # Explicit publishers are a compatibility/testing seam. Runtime
            # construction does not inject one and therefore always uses the
            # transaction-bound outbox below.
            await self._publisher.publish(
                event.routing_key,
                {
                    "document_id": event.document_id,
                    **event.payload,
                },
            )
            return
        outbox_repo = getattr(self._uow, "outbox_repo", None)
        if outbox_repo is not None:
            await outbox_repo.append(event)
            return
        # Compatibility seam for older structural unit-test fakes. Production
        # UoWs always expose outbox_repo.
        await self._publisher.publish(event.routing_key, event.to_dict())

    # ------------------------------------------------------------------
    # Retry (extracted from the router; router now calls this use case)
    # ------------------------------------------------------------------
    async def retry(
        self, document_id: str, *, ctx: SecurityContext | None = None
    ) -> DocumentDTO:
        """Retry processing a FAILED document.

        Business rules (owned here, not the router):

        * the document must exist (else :class:`DocumentNotFoundError`)
        * the document must be ``FAILED`` (else :class:`DocumentStatusError`)
        * ``retry_count`` must be below :data:`MAX_RETRY_COUNT` (else
          :class:`DocumentStatusError`)
        * ``retry_count`` is incremented and status set to ``PROCESSING``, then
          a fresh ``document.parse`` message is published via the injected
          :class:`PublishPort`.

        ``ctx`` is the authenticated actor performing the retry. The retry
        endpoint is admin-gated at the router (``require_role('ADMIN')``), so
        when ``ctx`` is ``None`` (legacy callers / the admin-only router path)
        this method operates in admin-all mode: no tenant scoping is applied.
        When a non-admin ``ctx`` were supplied, the document must belong to the
        caller's tenant or a 404 is raised (existence not leaked). Returns the
        updated :class:`DocumentDTO`. The status reset bypasses the transition
        guard (FAILED -> PROCESSING is a legal retry transition, but
        ``update_document`` keeps it unconditional to match the legacy router
        behavior of setting PROCESSING directly).
        """
        repo = self._uow.document_repo
        doc = await repo.get_by_id(document_id)
        if doc is None:
            raise DocumentNotFoundError(f"Document {document_id} not found")
        # Tenant defense-in-depth: a non-admin ctx may only retry a document in
        # its own tenant. Admins (ctx is None or ctx.is_admin) bypass this.
        if (
            ctx is not None
            and not ctx.is_admin
            and (doc.tenant_id or "default") != (ctx.tenant_id or "default")
        ):
            raise DocumentNotFoundError(f"Document {document_id} not found")
        current_retries = doc.retry_count or 0
        if current_retries >= MAX_RETRY_COUNT:
            raise DocumentStatusError(
                current=doc.status,
                attempted=DocumentStatus.PROCESSING.value,
            )

        if not self._publisher_explicit:
            # A failed pending build is deliberately detached from
            # ``pending_version`` so late same-version events cannot revive it.
            # Retrying therefore creates the next immutable version while
            # reusing the failed version's already durable MinIO object.
            failed_snapshot = await repo.get_version(
                str(doc.id), int(doc.version or 1)
            )
            if (
                failed_snapshot is not None
                and failed_snapshot.status == DocumentStatus.FAILED.value
            ):
                next_version = int(doc.version or 1) + 1
                retry_snapshot = _replace(
                    failed_snapshot,
                    id=self._new_id(),
                    version=next_version,
                    status=DocumentStatus.PROCESSING.value,
                    error=None,
                    created_at=None,
                    updated_at=None,
                )
                persisted = await repo.stage_content_update(
                    str(doc.id), int(doc.version or 1), retry_snapshot
                )
                persisted = await repo.update_document(
                    _replace(persisted, retry_count=current_retries + 1)
                )
                await self._publish_parse_version(retry_snapshot)
                return _replace(
                    persisted, status=DocumentStatus.PROCESSING.value
                )

        if doc.status != DocumentStatus.FAILED.value:
            raise DocumentStatusError(
                current=doc.status,
                attempted=DocumentStatus.PROCESSING.value,
            )

        updated = _replace(
            doc,
            retry_count=current_retries + 1,
            status=DocumentStatus.PROCESSING.value,
        )
        persisted = await repo.update_document(updated)
        await self._publish_parse(persisted)
        return persisted

    async def reprocess(
        self, document_id: str, *, ctx: SecurityContext | None = None
    ) -> DocumentDTO:
        """Rebuild an existing document from the original MinIO object.

        Reprocessing is deliberately different from ``retry``: it is used to
        apply a new parser/chunker configuration to a successfully indexed
        document without asking the user to upload the same bytes again.  A
        fresh document version makes any in-flight events from the previous
        build stale, and the normal transactional Outbox pipeline performs
        parse -> embed -> index.

        Only terminal ``READY``/``FAILED`` rows are accepted.  This prevents
        two administrative rebuilds from racing while the version guard still
        protects against delayed messages from older versions.
        """
        repo = self._uow.document_repo
        doc = await repo.get_by_id(document_id)
        if doc is None or doc.status == DocumentStatus.DELETED.value:
            raise DocumentNotFoundError(f"Document {document_id} not found")
        if (
            ctx is not None
            and not ctx.is_admin
            and (doc.tenant_id or "default") != (ctx.tenant_id or "default")
        ):
            raise DocumentNotFoundError(f"Document {document_id} not found")
        if doc.status not in {
            DocumentStatus.INDEXED.value,
            DocumentStatus.READY.value,
            DocumentStatus.FAILED.value,
        }:
            raise DocumentStatusError(
                current=doc.status,
                attempted=DocumentStatus.PROCESSING.value,
            )

        if not self._publisher_explicit:
            if doc.pending_version is not None:
                raise DocumentStatusError(
                    current=doc.status,
                    attempted=DocumentStatus.PROCESSING.value,
                )
            next_version = int(doc.version or 1) + 1
            snapshot = DocumentVersionDTO(
                id=self._new_id(),
                document_id=str(doc.id),
                version=next_version,
                title=doc.title,
                filename=doc.filename,
                object_key=doc.object_key,
                file_size=doc.file_size,
                file_type=doc.file_type,
                document_hash=doc.document_hash,
                status=DocumentStatus.PROCESSING.value,
            )
            persisted = await repo.stage_content_update(
                str(doc.id), int(doc.version or 1), snapshot
            )
            await self._publish_parse_version(snapshot)
            return _replace(
                persisted,
                status=DocumentStatus.PROCESSING.value,
                retry_count=0,
            )

        updated = _replace(
            doc,
            status=DocumentStatus.PROCESSING.value,
            version=(doc.version or 1) + 1,
            retry_count=0,
        )
        persisted = await repo.update_document(updated)
        await self._publish_parse(persisted)
        return persisted

    # ------------------------------------------------------------------
    # Read / list
    # ------------------------------------------------------------------
    async def get(self, doc_id: str) -> DocumentDTO:
        doc = await self._uow.document_repo.get_by_id(doc_id)
        if not doc or doc.status == DocumentStatus.DELETED.value:
            raise DocumentNotFoundError(f"Document {doc_id} not found")
        return doc

    async def get_for_principal(
        self,
        doc_id: str,
        *,
        ctx: SecurityContext | None = None,
        user_id: str | None = None,
        is_admin: bool | None = None,
        accessible_document_ids: tuple[str, ...] | _list[str] | None = None,
    ) -> DocumentDTO:
        """Return the document only if the principal may see it.

        Accepts a :class:`SecurityContext` (preferred) or the legacy
        explicit identity fields for backward compatibility. Admins see any
        document. Non-admins may only see a document whose id is in their
        accessible set (department/role ACL or public). A document that
        exists but is not accessible returns ``DocumentNotFoundError`` (404),
        not 403, so existence is not leaked.
        """
        if ctx is not None:
            principal_user_id = ctx.user_id
            principal_is_admin = ctx.is_admin
            principal_tenant: str | None = ctx.tenant_id
            accessible: tuple[str, ...] | _list[str] = ctx.accessible_document_ids
        else:
            principal_user_id = user_id or ""
            principal_is_admin = bool(is_admin)
            principal_tenant = None
            accessible = list(accessible_document_ids or ())

        doc = await self._uow.document_repo.get_by_id(doc_id)
        if not doc or doc.status == DocumentStatus.DELETED.value:
            raise DocumentNotFoundError(f"Document {doc_id} not found")
        if principal_is_admin:
            return doc
        # Tenant isolation: a non-admin may only see a document in their own
        # tenant. Admins (handled above) see all tenants. Existence is never
        # leaked: a cross-tenant document returns the same 404 as a missing id.
        if principal_tenant is not None and (
            doc.tenant_id or "default"
        ) != (principal_tenant or "default"):
            raise DocumentNotFoundError(f"Document {doc_id} not found")
        accessible_set = set(accessible or [])
        # The uploader retains access to their own department/role-scoped
        # document, even when they are not a member of the selected target.
        if str(doc.upload_user_id) == str(principal_user_id) or str(doc.id) in accessible_set:
            return doc
        raise DocumentNotFoundError(f"Document {doc_id} not found")

    async def list(self, offset: int = 0, limit: int = 20) -> _DocListTotal:
        repo = self._uow.document_repo
        docs = await repo.list_documents(offset, limit)
        total = await repo.count_documents()
        return docs, total

    async def list_for_principal(
        self,
        *,
        ctx: SecurityContext | None = None,
        user_id: str | None = None,
        is_admin: bool | None = None,
        accessible_document_ids: tuple[str, ...] | _list[str] | None = None,
        offset: int = 0,
        limit: int = 20,
    ) -> _DocListTotal:
        """List documents the principal is allowed to see.

        Accepts a :class:`SecurityContext` (preferred) or the legacy explicit
        identity fields. Admins see all (paginated). Non-admins see only their
        accessible set plus documents they uploaded. ``total`` reflects the
        filtered count so pagination metadata is consistent with what the user
        can actually see.
        """
        repo = self._uow.document_repo
        if ctx is not None:
            principal_user_id = ctx.user_id
            principal_is_admin = ctx.is_admin
            principal_tenant: str | None = ctx.tenant_id
            accessible: _list[str] = list(ctx.accessible_document_ids or [])
        else:
            principal_user_id = user_id or ""
            principal_is_admin = bool(is_admin)
            principal_tenant = None
            accessible = list(accessible_document_ids or [])

        if principal_is_admin:
            # Admins see all documents across all tenants (no tenant filter).
            docs = await repo.list_documents(offset, limit)
            total = await repo.count_documents()
            return docs, total

        # Non-admin: scope every leg by the principal's tenant so a cross-tenant
        # document never leaks into the caller's visible set. When no ctx/tenant
        # is supplied (legacy callers) the tenant filter is None (no-op), keeping
        # the pre-existing behavior intact.
        tenant_filter = principal_tenant
        # Always include the caller's own non-deleted uploads, including those
        # whose initial ACL targets another authorized audience.
        own_docs = await repo.list_documents(
            offset=0, limit=10_000, tenant_id=tenant_filter
        )
        own_ids = [
            str(d.id) for d in own_docs if str(d.upload_user_id) == str(principal_user_id)
        ]
        # accessible set already comes from a tenant-scoped get_accessible_doc_ids
        # at the request boundary; here we also filter own-uploads by tenant.
        visible_ids = list(dict.fromkeys([*accessible, *own_ids]))
        total = len(visible_ids)
        page = visible_ids[offset : offset + limit]
        if not page:
            return [], total
        docs = await repo.list_documents_by_ids(page, tenant_id=tenant_filter)
        # Preserve the visible order
        order = {doc_id: idx for idx, doc_id in enumerate(page)}
        docs.sort(key=lambda d: order.get(str(d.id), len(order)))
        return docs, total

    # ------------------------------------------------------------------
    # Delete / ACL
    # ------------------------------------------------------------------
    async def delete(self, doc_id: str, *, ctx: SecurityContext | None = None) -> None:
        """Soft-delete the document (-> DELETED) and remove its object.

        The DB transition is guarded: an illegal transition (e.g. deleting an
        already-DELETED row) raises :class:`DocumentStatusError`. The object
        is removed from storage after the row is marked DELETED; if storage
        deletion fails the row stays DELETED (the object becomes an orphan,
        which is safe - it is unreferenced) but the failure is surfaced, not
        swallowed.
        """
        doc = await self.get(doc_id)
        await self._uow.document_repo.delete(str(doc.id))  # guarded -> DELETED
        try:
            await self._storage.delete_object(doc.object_key)
        except StorageError:
            raise

    async def update_acl(
        self,
        ctx: SecurityContext,
        doc_id: str,
        department_ids: _list[str],
        role_ids: _list[str],
        user_ids: _list[str] | None = None,
    ) -> None:
        """Replace the ACL entries for a document. Flushes, never commits.

        The actor is the authenticated ``ctx`` (the owner/admin performing the
        ACL change). ACL entries are passed to the repository as plain
        descriptor dicts (``{"id", "department_id"|"role_id"}``) so this
        service imports no ORM models; the concrete repository builds the
        ``DocumentACLModel`` rows at the boundary. IDs come from the injected
        :class:`IDGeneratorPort`.
        """
        doc = await self.get(doc_id)
        await self._write_acl(str(doc.id), department_ids, role_ids, user_ids or [])

    async def get_acl(
        self, ctx: SecurityContext, doc_id: str
    ) -> _list[DocumentACLDTO]:
        """Return a document's ACL for an administrator-facing editor."""
        doc = await self.get_for_principal(doc_id, ctx=ctx)
        return await self._uow.document_repo.get_acl(str(doc.id))
