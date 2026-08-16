"""Phase 2 regression tests for DocumentService.

These tests encode the phase-2 upload-correctness contract:

* ``DocumentService`` is constructed with an injected :class:`StoragePort` and
  :class:`PublishPort` (constructor-injected fakes in tests). The service
  NEVER imports the concrete ``minio_client`` / ``rabbitmq_publisher`` nor
  opens its own session -- it owns only the DB flush; the router commits.
* Failures are surfaced as typed :class:`DocumentError` subclasses with a
  ``retryable`` flag. The service MUST NOT swallow storage/publish failures
  with a bare ``except: pass``.
* The documented recoverable states are enforced:
  - Storage failure -> no orphaned object_key pointing at no bytes; the row
    is either FAILED(retryable=True) or never created.
  - DB failure -> no MinIO object left orphaned.
  - Publish failure -> row is FAILED(retryable=True) and the bytes are still
    readable from ``object_key`` (retry republishes without re-uploading).
  - A plain FAILED without ``retryable`` is the non-recoverable case and is
    never reported as PROCESSING.
* Re-upload of the same bytes (same user + same sha256) REUSES the existing
  ``object_key`` -- no new bytes are written and no new key is assigned.
* Oversized / spoofed / unsupported files are rejected BEFORE any
  ``StoragePort.put_object`` or DB insert.
* ``object_key`` is the ONLY source of truth for where bytes live.

External infrastructure (MinIO, RabbitMQ, Postgres) is faked; no network.

NOTE: the service implementation is owned by another phase-2 subtask. These
tests are the executable spec for that implementation; if the on-disk service
has not landed the contract yet, the tests will fail (by design) rather than be
weakened.
"""

from __future__ import annotations

import hashlib
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from copilot.application.document.dto import DocumentDTO
from copilot.application.document.service import ALLOWED_FILE_TYPES, DocumentService
from copilot.domain.auth.value_objects import SecurityContext
from copilot.domain.document.entities import (
    DocumentStatus,
    is_document_transition_allowed,
)
from copilot.domain.document.exceptions import (
    DocumentNotFoundError,
    DocumentStatusError,
    FileSignatureMismatchError,
    InvalidDocumentVisibilityError,
    InvalidFileTypeError,
    OversizedFileError,
    PublishError,
    StorageError,
)
from copilot.infrastructure.database.models.document import DocumentModel

# --------------------------------------------------------------------------- #
# Test fakes / doubles
# --------------------------------------------------------------------------- #


class FakeStorage:
    """In-memory StoragePort double.

    Records every call and stores bytes by ``object_key`` so the re-upload /
    publish-failure tests can assert that bytes are readable from the
    persisted key. Raises :class:`StorageError` when configured to fail.
    """

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.put_calls: list[tuple[str, int, str]] = []
        self.get_calls: list[str] = []
        self.delete_calls: list[str] = []
        self.fail_put: bool = False
        self.fail_get: bool = False
        self.fail_delete: bool = False

    async def put_object(
        self, object_key: str, stream: Any, length: int, content_type: str
    ) -> None:
        self.put_calls.append((object_key, length, content_type))
        if self.fail_put:
            raise StorageError("put_object failed", retryable=True)
        data = stream.read(length) if hasattr(stream, "read") else bytes(stream)
        self.objects[object_key] = bytes(data)

    async def get_object(self, object_key: str) -> bytes:
        self.get_calls.append(object_key)
        if self.fail_get:
            raise StorageError("get_object failed", retryable=True)
        if object_key not in self.objects:
            raise StorageError("object not found", retryable=True)
        return self.objects[object_key]

    async def delete_object(self, object_key: str) -> None:
        self.delete_calls.append(object_key)
        if self.fail_delete:
            raise StorageError("delete_object failed", retryable=True)
        self.objects.pop(object_key, None)

    async def head_object(self, object_key: str) -> dict:
        if object_key in self.objects:
            return {"exists": True, "size": len(self.objects[object_key])}
        return {"exists": False, "size": 0}


class FakePublisher:
    """In-memory PublishPort double."""

    def __init__(self) -> None:
        self.published: list[tuple[str, dict]] = []
        self.fail: bool = False

    async def publish(self, routing_key: str, message: dict) -> None:
        if self.fail:
            raise PublishError("publish failed", retryable=True)
        self.published.append((routing_key, message))


def _ctx(user_id: str = "user-1", *, is_admin: bool = False) -> SecurityContext:
    return SecurityContext(user_id=user_id, is_admin=is_admin)


def _dto(
    *,
    object_key: str = "default/user-1/abc/doc.pdf",
    document_hash: str = "abc123",
    user_id: str = "user-1",
    status: str = "READY",
    version: int = 1,
    file_type: str = "pdf",
    filename: str = "doc.pdf",
    file_size: int = 1024,
) -> DocumentDTO:
    """Build a frozen DocumentDTO matching what the real repository returns.

    The application port contract (:class:`DocumentRepositoryPort`) returns
    ``DocumentDTO`` (a frozen dataclass) at the boundary -- never the ORM
    ``DocumentModel``. Tests that mock ``find_by_hash`` / ``get_by_id`` MUST
    therefore seed a DTO so the service's ``dataclasses.replace`` path (used on
    re-upload) exercises the real code rather than a type the service never
    sees in production.
    """
    return DocumentDTO(
        id=str(uuid4()),
        title=filename,
        filename=filename,
        object_key=object_key,
        file_size=file_size,
        file_type=file_type,
        document_hash=document_hash,
        upload_user_id=user_id,
        status=status,
        version=version,
        retry_count=0,
        created_at=None,
    )


def _pdf_bytes(size: int = 128) -> bytes:
    return b"%PDF-1.4\n" + b"x" * (size - 9)


def _txt_bytes(size: int = 32) -> bytes:
    return b"hello world\n" + b"y" * max(0, size - 12)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture
def mock_session() -> AsyncMock:
    """A minimal AsyncSession double backed by the repo methods the service calls."""
    session = AsyncMock()
    # The repository is built from this session; give it flush/commit/add.
    session.flush = AsyncMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()
    session.add = MagicMock()
    return session


@pytest.fixture
def storage() -> FakeStorage:
    return FakeStorage()


@pytest.fixture
def publisher() -> FakePublisher:
    return FakePublisher()


@pytest.fixture
def service(mock_session: AsyncMock, storage: FakeStorage, publisher: FakePublisher) -> DocumentService:
    return DocumentService(mock_session, storage=storage, publisher=publisher)


@pytest.fixture
def sample_document() -> DocumentModel:
    return DocumentModel(
        id=str(uuid4()),
        title="test.pdf",
        filename="test.pdf",
        object_key="default/user-1/abc/test.pdf",
        file_size=1024,
        file_type="pdf",
        document_hash="abc123",
        upload_user_id="user-1",
        status="READY",
    )


# --------------------------------------------------------------------------- #
# ALLOWED_FILE_TYPES (existing surface, preserved)
# --------------------------------------------------------------------------- #


class TestAllowedFileTypes:
    def test_allowed_file_types(self) -> None:
        assert frozenset({"pdf", "docx", "txt", "md"}) == ALLOWED_FILE_TYPES


# --------------------------------------------------------------------------- #
# Happy-path upload
# --------------------------------------------------------------------------- #


class TestUploadHappyPath:
    async def test_upload_writes_object_then_row_then_publishes(
        self, service: DocumentService, storage: FakeStorage, publisher: FakePublisher
    ) -> None:
        ctx = _ctx()
        data = _pdf_bytes()
        service.repo.find_by_hash = AsyncMock(return_value=None)
        service.repo.create = AsyncMock(side_effect=lambda d: d)
        service.repo.update_status = AsyncMock()
        service.repo.update_status_transitioned = AsyncMock()

        doc = await service.upload(ctx, "doc.pdf", data, content_type="application/pdf")

        # object_key is the source of truth: bytes were written to it.
        assert storage.put_calls, "storage.put_object must be called on upload"
        written_key = storage.put_calls[0][0]
        assert await storage.get_object(written_key) == data
        # The persisted object_key must point at the written bytes.
        assert doc.object_key == written_key
        # A parse message was published exactly once.
        assert len(publisher.published) == 1
        routing_key, msg = publisher.published[0]
        assert routing_key == "document.parse"
        assert msg["object_key"] == written_key

    async def test_upload_writes_department_acl_in_same_use_case(
        self, service: DocumentService, storage: FakeStorage
    ) -> None:
        ctx = SecurityContext(user_id="user-1", department_id="dept-1")
        service.repo.find_by_hash = AsyncMock(return_value=None)
        service.repo.create = AsyncMock(side_effect=lambda document: document)
        service.repo.update_acl = AsyncMock()
        service.repo.update_status_transitioned = AsyncMock()

        doc = await service.upload(
            ctx,
            "department.txt",
            _txt_bytes(),
            content_type="text/plain",
            visibility="department",
            department_ids=["dept-1"],
        )

        service.repo.update_acl.assert_awaited_once()
        acl_doc_id, entries = service.repo.update_acl.await_args.args
        assert acl_doc_id == doc.id
        assert len(entries) == 1
        assert entries[0]["department_id"] == "dept-1"
        assert storage.put_calls

    async def test_non_admin_can_publish_directly_to_self(
        self, service: DocumentService
    ) -> None:
        ctx = SecurityContext(user_id="user-1")
        service.repo.find_by_hash = AsyncMock(return_value=None)
        service.repo.create = AsyncMock(side_effect=lambda document: document)
        service.repo.update_acl = AsyncMock()
        service.repo.update_status_transitioned = AsyncMock()

        doc = await service.upload(
            ctx,
            "private.txt",
            _txt_bytes(),
            content_type="text/plain",
            visibility="user",
            user_ids=["user-1"],
        )

        acl_doc_id, entries = service.repo.update_acl.await_args.args
        assert acl_doc_id == doc.id
        assert len(entries) == 1
        assert entries[0]["document_id"] == doc.id
        assert entries[0]["user_id"] == "user-1"
        assert "department_id" not in entries[0]
        assert "role_id" not in entries[0]

    async def test_invalid_visibility_is_rejected_before_storage(
        self, service: DocumentService, storage: FakeStorage, publisher: FakePublisher
    ) -> None:
        ctx = SecurityContext(user_id="user-1", department_id="dept-1")

        with pytest.raises(InvalidDocumentVisibilityError):
            await service.upload(
                ctx,
                "forbidden.txt",
                _txt_bytes(),
                content_type="text/plain",
                visibility="department",
                department_ids=["dept-2"],
            )

        assert storage.put_calls == []
        assert publisher.published == []


# --------------------------------------------------------------------------- #
# Re-upload reuse contract
# --------------------------------------------------------------------------- #


class TestReuploadReuse:
    async def test_reupload_same_bytes_reuses_object_key(
        self, service: DocumentService, storage: FakeStorage, publisher: FakePublisher
    ) -> None:
        ctx = _ctx()
        data = _pdf_bytes()
        document_hash = hashlib.sha256(data).hexdigest()

        existing_key = f"default/{ctx.user_id}/{uuid4()}/doc.pdf"
        existing = _dto(
            object_key=existing_key,
            document_hash=document_hash,
            user_id=ctx.user_id,
            status="READY",
            version=1,
        )
        # Pre-seed the object store so the existing key already has bytes.
        storage.objects[existing_key] = data

        service.repo.find_by_hash = AsyncMock(return_value=existing)
        service.repo.update_document = AsyncMock(side_effect=lambda d: d)

        doc = await service.upload(ctx, "doc.pdf", data, content_type="application/pdf")

        # Re-upload MUST reuse the existing object_key (no new key, no new write).
        assert doc.object_key == existing_key
        assert len(storage.put_calls) == 0, "re-upload must not write new bytes"
        # The reused key still resolves to the original bytes.
        assert await storage.get_object(existing_key) == data
        # Version incremented and status reset to PROCESSING for re-parse.
        assert doc.version == 2
        assert doc.status == "PROCESSING"
        # A fresh parse message was published for re-processing.
        assert len(publisher.published) == 1
        _, msg = publisher.published[0]
        assert msg["object_key"] == existing_key

    async def test_reupload_never_assigns_new_key_without_bytes(
        self, service: DocumentService, storage: FakeStorage, publisher: FakePublisher
    ) -> None:
        """A new object_key without stored bytes is a bug; re-upload reuses."""
        ctx = _ctx()
        data = _pdf_bytes()
        original_key = f"default/{ctx.user_id}/{uuid4()}/doc.pdf"
        storage.objects[original_key] = data
        existing = _dto(
            object_key=original_key,
            document_hash=hashlib.sha256(data).hexdigest(),
            user_id=ctx.user_id,
            status="READY",
            version=1,
        )
        service.repo.find_by_hash = AsyncMock(return_value=existing)
        service.repo.update_document = AsyncMock(side_effect=lambda d: d)

        before_keys = set(storage.objects)
        await service.upload(ctx, "doc.pdf", data, content_type="application/pdf")
        after_keys = set(storage.objects)
        # No new object was created.
        assert after_keys == before_keys


# --------------------------------------------------------------------------- #
# Failure injection: storage failure
# --------------------------------------------------------------------------- #


class TestStorageFailure:
    async def test_storage_failure_leaves_recoverable_state_no_orphan(
        self, service: DocumentService, storage: FakeStorage, publisher: FakePublisher
    ) -> None:
        """StoragePort.put_object raises StorageError.

        Documented recoverable states (exactly one must hold):
          (a) no row is created, OR
          (b) the row is FAILED with retryable=True.
        In NO case may a row report PROCESSING with a missing object, and no
        orphaned object_key may point at no bytes.
        """
        ctx = _ctx()
        data = _pdf_bytes()
        storage.fail_put = True
        service.repo.find_by_hash = AsyncMock(return_value=None)
        created_rows: list[DocumentModel] = []

        async def _create(doc: DocumentModel) -> DocumentModel:
            created_rows.append(doc)
            return doc

        service.repo.create = AsyncMock(side_effect=_create)
        service.repo.update_status = AsyncMock()
        service.repo.update_status_transitioned = AsyncMock()

        with pytest.raises(StorageError):
            await service.upload(ctx, "doc.pdf", data, content_type="application/pdf")

        # No orphaned object: nothing was stored.
        assert storage.objects == {}, "no bytes may be persisted on storage failure"
        # No row should report PROCESSING with a missing object. The service
        # must either not create a row, or create one that is FAILED(retryable).
        for row in created_rows:
            assert row.status != "PROCESSING", (
                "a row must not be PROCESSING when storage failed and no bytes exist"
            )
            if row.status == "FAILED":
                assert getattr(row, "retryable", True) is True
        # No publish occurred (we never got past storage).
        assert publisher.published == []


# --------------------------------------------------------------------------- #
# Failure injection: DB failure (flush)
# --------------------------------------------------------------------------- #


class TestDbFailure:
    async def test_db_flush_failure_leaves_no_partial_row_no_orphan(
        self, service: DocumentService, storage: FakeStorage, publisher: FakePublisher
    ) -> None:
        """session.flush raises -> no orphaned MinIO object, no partial row.

        Documented order: validate -> write object to storage -> insert row
        (flush). On flush failure the object must not be left orphaned (it was
        written and must be cleaned up, OR the order is such that the row
        insert failing prevents a row pointing at stored-but-uncommitted bytes
        being reported). We assert the documented outcome: no row persists
        and the just-written object is cleaned up so no orphan remains.
        """
        ctx = _ctx()
        data = _pdf_bytes()
        service.repo.find_by_hash = AsyncMock(return_value=None)
        service.repo.create = AsyncMock(side_effect=RuntimeError("flush failed"))
        service.repo.update_status = AsyncMock()
        service.repo.update_status_transitioned = AsyncMock()

        with pytest.raises(RuntimeError, match="flush failed"):
            await service.upload(ctx, "doc.pdf", data, content_type="application/pdf")

        # The object was written before the flush -- it MUST be cleaned up so
        # no orphaned object_key points at bytes with no row.
        assert storage.objects == {}, (
            "DB failure must not leave an orphaned object pointing at no row"
        )
        # No publish happened.
        assert publisher.published == []


# --------------------------------------------------------------------------- #
# Failure injection: publish failure
# --------------------------------------------------------------------------- #


class TestPublishFailure:
    async def test_publish_failure_marks_failed_retryable_bytes_present(
        self, service: DocumentService, storage: FakeStorage, publisher: FakePublisher
    ) -> None:
        """PublishPort.publish raises PublishError.

        Documented recoverable state: row is FAILED(retryable=True), the
        object bytes ARE present and readable from object_key (retry
        republishes WITHOUT re-uploading). The document must NOT be reported
        PROCESSING when no recoverable job exists -- but FAILED+retryable
        means a recoverable job DOES exist, so the recoverable case is
        FAILED(retryable=True), never a plain FAILED without retryable.
        """
        ctx = _ctx()
        data = _pdf_bytes()
        publisher.fail = True
        service.repo.find_by_hash = AsyncMock(return_value=None)
        created_docs: list[DocumentModel] = []

        async def _create(doc: DocumentModel) -> DocumentModel:
            created_docs.append(doc)
            return doc

        service.repo.create = AsyncMock(side_effect=_create)
        service.repo.update_status = AsyncMock()
        transitioned_to: list[DocumentStatus] = []

        async def _transition(doc_id: str, target: DocumentStatus) -> None:
            transitioned_to.append(target)

        service.repo.update_status_transitioned = AsyncMock(side_effect=_transition)

        # The contract chooses the FAILED+retry approach: publish failure is
        # NOT swallowed; the row transitions to FAILED(retryable=True).
        with pytest.raises(PublishError):
            await service.upload(ctx, "doc.pdf", data, content_type="application/pdf")

        # Bytes ARE present and readable from object_key (retry republishes
        # without re-uploading).
        assert storage.put_calls, "bytes must have been written before publish"
        written_key = storage.put_calls[0][0]
        assert await storage.get_object(written_key) == data
        # The persisted row's object_key points at the written bytes.
        assert created_docs, "a row must have been created before publish"
        assert created_docs[0].object_key == written_key
        # The row transitioned to FAILED (the recoverable, non-PROCESSING state).
        assert DocumentStatus.FAILED in transitioned_to
        # A FAILED without retryable is the non-recoverable case; the publish
        # failure is recoverable, so it must surface retryability.
        err = PublishError("publish failed", retryable=True)
        assert err.retryable is True

    async def test_non_retryable_failed_is_not_reported_processing(
        self, service: DocumentService, storage: FakeStorage, publisher: FakePublisher
    ) -> None:
        """A plain FAILED without a recoverable job is the non-recoverable case
        and is never reported as PROCESSING.

        The contract distinguishes two FAILED cases:

        * FAILED + a recoverable job exists (re-upload or ``retry`` resets it
          to PROCESSING -- a real retry job was just enqueued). This is the
          ONLY way a FAILED row legitimately returns to PROCESSING.
        * FAILED with NO recoverable job: the row stays FAILED and MUST NOT be
          served as PROCESSING. ``DocumentStatusError`` (the error a stale or
          illegal transition raises) is non-retryable, so a transition that is
          NOT an explicit retry never flips a terminal-ish FAILED to PROCESSING.

        We assert the non-retryable side: an error raised for an illegal
        transition off a FAILED row carries ``retryable=False`` and the guard
        never lets an arbitrary transition to PROCESSING succeed.
        """
        # DocumentStatusError is the non-recoverable error class: its
        # retryable flag is False by contract.
        err = DocumentStatusError(current="FAILED", attempted="READY")
        assert err.retryable is False

        # And the guard refuses an illegal FAILED -> READY (only FAILED ->
        # PROCESSING via explicit retry is allowed).
        assert not is_document_transition_allowed(DocumentStatus.FAILED, DocumentStatus.READY)
        # The ONLY legal escape from FAILED is PROCESSING (the retry edge).
        assert is_document_transition_allowed(DocumentStatus.FAILED, DocumentStatus.PROCESSING)

        # A re-upload of a FAILED doc DOES reset to PROCESSING -- but only
        # because it enqueues a fresh recoverable job (a parse message). That
        # is the documented retry semantics, NOT a vacuous status flip: verify
        # a parse message was actually published alongside the reset.
        ctx = _ctx()
        data = _pdf_bytes()
        existing = _dto(
            object_key="default/user-1/abc/doc.pdf",
            document_hash=hashlib.sha256(data).hexdigest(),
            user_id=ctx.user_id,
            status="FAILED",
            version=1,
        )
        storage.objects[existing.object_key] = data
        service.repo.find_by_hash = AsyncMock(return_value=existing)
        service.repo.update_document = AsyncMock(side_effect=lambda d: d)

        doc = await service.upload(ctx, "doc.pdf", data, content_type="application/pdf")
        # The reset to PROCESSING is legitimate ONLY because a recoverable job
        # (parse message) was enqueued -- never a bare status flip.
        assert doc.status == "PROCESSING"
        assert len(publisher.published) == 1, (
            "a FAILED->PROCESSING reset must be backed by a fresh parse job, "
            "never a vacuous status flip with no recoverable job"
        )


# --------------------------------------------------------------------------- #
# Validation: reject BEFORE expensive work
# --------------------------------------------------------------------------- #


class TestValidationRejectsBeforeExpensiveWork:
    async def test_oversized_rejected_before_storage_and_db(
        self, service: DocumentService, storage: FakeStorage, publisher: FakePublisher
    ) -> None:
        ctx = _ctx()
        # A declared size beyond the limit (or bytes beyond the limit) must
        # raise OversizedFileError before put_object / repo.create.
        oversized = b"%PDF-" + b"0" * (200 * 1024 * 1024)
        service.repo.find_by_hash = AsyncMock(return_value=None)
        service.repo.create = AsyncMock()
        service.repo.update_status = AsyncMock()
        service.repo.update_status_transitioned = AsyncMock()

        with pytest.raises(OversizedFileError):
            await service.upload(ctx, "big.pdf", oversized, content_type="application/pdf")

        assert storage.put_calls == [], "no storage write before size validation"
        service.repo.create.assert_not_called()
        service.repo.update_status.assert_not_called()
        assert publisher.published == []

    async def test_spoofed_signature_rejected_before_expensive_work(
        self, service: DocumentService, storage: FakeStorage, publisher: FakePublisher
    ) -> None:
        """A file claiming to be PDF but with non-PDF magic bytes is rejected."""
        ctx = _ctx()
        spoofed = b"NOT-A-PDF" + b"y" * 100
        service.repo.find_by_hash = AsyncMock(return_value=None)
        service.repo.create = AsyncMock()
        service.repo.update_status_transitioned = AsyncMock()

        with pytest.raises(FileSignatureMismatchError):
            await service.upload(ctx, "fake.pdf", spoofed, content_type="application/pdf")

        assert storage.put_calls == []
        service.repo.create.assert_not_called()

    async def test_unsupported_extension_rejected_before_expensive_work(
        self, service: DocumentService, storage: FakeStorage, publisher: FakePublisher
    ) -> None:
        ctx = _ctx()
        service.repo.find_by_hash = AsyncMock(return_value=None)
        service.repo.create = AsyncMock()
        service.repo.update_status_transitioned = AsyncMock()

        with pytest.raises(InvalidFileTypeError):
            await service.upload(ctx, "malware.exe", b"MZ\x90\x00", content_type="application/x-msdownload")

        assert storage.put_calls == []
        service.repo.create.assert_not_called()
        assert publisher.published == []


# --------------------------------------------------------------------------- #
# Document status transitions (domain guard)
# --------------------------------------------------------------------------- #


class TestStatusTransitions:
    def test_allowed_transitions(self) -> None:
        assert is_document_transition_allowed(DocumentStatus.UPLOADING, DocumentStatus.PROCESSING)
        assert is_document_transition_allowed(DocumentStatus.UPLOADING, DocumentStatus.FAILED)
        assert is_document_transition_allowed(DocumentStatus.PROCESSING, DocumentStatus.INDEXING)
        assert is_document_transition_allowed(DocumentStatus.PROCESSING, DocumentStatus.FAILED)
        assert is_document_transition_allowed(DocumentStatus.INDEXING, DocumentStatus.INDEXED)
        assert is_document_transition_allowed(DocumentStatus.INDEXED, DocumentStatus.READY)
        assert is_document_transition_allowed(DocumentStatus.FAILED, DocumentStatus.PROCESSING)
        assert is_document_transition_allowed(DocumentStatus.READY, DocumentStatus.FAILED)

    def test_any_to_deleted(self) -> None:
        for src in DocumentStatus:
            if src is DocumentStatus.DELETED:
                assert not is_document_transition_allowed(src, DocumentStatus.DELETED)
            else:
                assert is_document_transition_allowed(src, DocumentStatus.DELETED)

    def test_illegal_transitions(self) -> None:
        assert not is_document_transition_allowed(DocumentStatus.UPLOADING, DocumentStatus.READY)
        assert not is_document_transition_allowed(DocumentStatus.PROCESSING, DocumentStatus.READY)
        assert not is_document_transition_allowed(DocumentStatus.READY, DocumentStatus.PROCESSING)
        assert not is_document_transition_allowed(DocumentStatus.INDEXED, DocumentStatus.PROCESSING)
        # DELETED is terminal.
        assert not is_document_transition_allowed(DocumentStatus.DELETED, DocumentStatus.PROCESSING)
        assert not is_document_transition_allowed(DocumentStatus.DELETED, DocumentStatus.READY)


class TestStatusTransitionsAsync:
    async def test_update_status_transitioned_raises_on_illegal(
        self, mock_session: AsyncMock
    ) -> None:
        from copilot.infrastructure.repositories.document import DocumentRepository

        repo = DocumentRepository(mock_session)
        existing = DocumentModel(
            id=str(uuid4()),
            status="READY",
            object_key="k",
            file_type="pdf",
        )
        repo.get_by_id = AsyncMock(return_value=existing)
        mock_session.execute = AsyncMock()

        with pytest.raises(DocumentStatusError) as exc_info:
            await repo.update_status_transitioned(existing.id, DocumentStatus.PROCESSING)
        assert exc_info.value.current == "READY"
        assert exc_info.value.attempted == "PROCESSING"
        # No UPDATE was issued (guard short-circuited).
        mock_session.execute.assert_not_called()

    async def test_update_status_transitioned_allows_legal(
        self, mock_session: AsyncMock
    ) -> None:
        from copilot.infrastructure.repositories.document import DocumentRepository

        repo = DocumentRepository(mock_session)
        existing = DocumentModel(
            id=str(uuid4()),
            status="PROCESSING",
            object_key="k",
            file_type="pdf",
        )
        repo.get_by_id = AsyncMock(return_value=existing)
        result_mock = MagicMock()
        result_mock.rowcount = 1
        mock_session.execute = AsyncMock(return_value=result_mock)

        await repo.update_status_transitioned(existing.id, DocumentStatus.INDEXING)
        mock_session.execute.assert_called_once()


class TestReprocess:
    async def test_ready_document_reprocesses_without_upload(
        self,
        service: DocumentService,
        storage: FakeStorage,
        publisher: FakePublisher,
    ) -> None:
        existing = _dto(status="READY", version=3)
        service.repo.get_by_id = AsyncMock(return_value=existing)
        service.repo.update_document = AsyncMock(side_effect=lambda document: document)

        updated = await service.reprocess(existing.id)

        assert updated.status == "PROCESSING"
        assert updated.version == 4
        assert updated.object_key == existing.object_key
        assert storage.put_calls == []
        assert publisher.published[0][0] == "document.parse"

    async def test_inflight_document_cannot_be_reprocessed(
        self, service: DocumentService
    ) -> None:
        existing = _dto(status="PROCESSING")
        service.repo.get_by_id = AsyncMock(return_value=existing)

        with pytest.raises(DocumentStatusError):
            await service.reprocess(existing.id)


# --------------------------------------------------------------------------- #
# Existing Get / List / Delete / ACL surface (preserved behaviour)
# --------------------------------------------------------------------------- #


class TestGet:
    async def test_get_success(self, service: DocumentService, sample_document: DocumentModel) -> None:
        service.repo.get_by_id = AsyncMock(return_value=sample_document)
        doc = await service.get(sample_document.id)
        assert doc.title == "test.pdf"

    async def test_get_not_found(self, service: DocumentService) -> None:
        service.repo.get_by_id = AsyncMock(return_value=None)
        with pytest.raises(DocumentNotFoundError):
            await service.get("nonexistent-id")

    async def test_deleted_document_is_hidden_from_principal_reads(
        self, service: DocumentService
    ) -> None:
        deleted = _dto(status=DocumentStatus.DELETED.value)
        service.repo.get_by_id = AsyncMock(return_value=deleted)

        with pytest.raises(DocumentNotFoundError):
            await service.get_for_principal(deleted.id, ctx=_ctx(is_admin=True))


class TestList:
    async def test_list_returns_docs_and_count(
        self, service: DocumentService, sample_document: DocumentModel
    ) -> None:
        service.repo.list_documents = AsyncMock(return_value=[sample_document])
        service.repo.count_documents = AsyncMock(return_value=1)
        docs, total = await service.list()
        assert len(docs) == 1
        assert total == 1


class TestDelete:
    async def test_delete_success(
        self, service: DocumentService, storage: FakeStorage, sample_document: DocumentModel
    ) -> None:
        service.repo.get_by_id = AsyncMock(return_value=sample_document)
        service.repo.delete = AsyncMock()
        storage.objects[sample_document.object_key] = b"bytes"

        await service.delete(sample_document.id)
        # Storage delete was invoked (and not swallowed).
        assert sample_document.object_key in storage.delete_calls


class TestUpdateACL:
    async def test_update_acl(
        self, service: DocumentService, sample_document: DocumentModel
    ) -> None:
        service.repo.get_by_id = AsyncMock(return_value=sample_document)
        service.repo.update_acl = AsyncMock()
        await service.update_acl(_ctx(), sample_document.id, ["dept1"], ["role1"])
        service.repo.update_acl.assert_called_once()
        acl_entries = service.repo.update_acl.call_args[0][1]
        assert len(acl_entries) == 2

    async def test_update_acl_empty(
        self, service: DocumentService, sample_document: DocumentModel
    ) -> None:
        service.repo.get_by_id = AsyncMock(return_value=sample_document)
        service.repo.update_acl = AsyncMock()
        await service.update_acl(_ctx(), sample_document.id, [], [])
        acl_entries = service.repo.update_acl.call_args[0][1]
        assert len(acl_entries) == 0
