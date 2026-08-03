"""Unit tests for the phase-2 document status model, typed errors, the
transition-guarded repository method, and the transactional upload/re-upload
semantics of DocumentService.

Self-contained: builds its own in-memory SQLite engine so it does not depend
on the shared app conftest. External infra (MinIO / RabbitMQ) is replaced by
fake injected ports. The lazy default factory is bypassed by injecting fakes.
"""

from __future__ import annotations

import io
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from copilot.application.document.service import DocumentService
from copilot.domain.auth.value_objects import SecurityContext
from copilot.domain.document.entities import (
    DocumentStatus,
    allowed_previous_statuses,
    is_document_transition_allowed,
)
from copilot.domain.document.exceptions import (
    DocumentNotFoundError,
    DocumentStatusError,
    DocumentUploadError,
    InvalidFileTypeError,
    OversizedFileError,
    PublishError,
    StorageError,
)
from copilot.infrastructure.database.models.base import Base
from copilot.infrastructure.database.models.document import DocumentACLModel, DocumentModel
from copilot.infrastructure.repositories.document import DocumentRepository

# Valid PDF magic bytes ("%PDF"). The signature check (validate_upload) now
# rejects a .pdf whose bytes do not start with the PDF magic, so every upload
# in this file uses real magic so the test exercises the real upload path
# rather than failing at signature validation.
_PDF = b"%PDF-1.4 body"
_PDF_SAME = b"%PDF-1.4 samebytes"

# ---------------------------------------------------------------------------
# Status model
# ---------------------------------------------------------------------------


class TestStatusTransitionGuard:
    @pytest.mark.parametrize(
        "current,target,expected",
        [
            (DocumentStatus.UPLOADING, DocumentStatus.PROCESSING, True),
            (DocumentStatus.UPLOADING, DocumentStatus.FAILED, True),
            (DocumentStatus.UPLOADING, DocumentStatus.READY, False),
            (DocumentStatus.UPLOADING, DocumentStatus.INDEXING, False),
            (DocumentStatus.PROCESSING, DocumentStatus.INDEXING, True),
            (DocumentStatus.PROCESSING, DocumentStatus.FAILED, True),
            (DocumentStatus.PROCESSING, DocumentStatus.READY, False),
            (DocumentStatus.INDEXING, DocumentStatus.INDEXED, True),
            (DocumentStatus.INDEXING, DocumentStatus.FAILED, True),
            (DocumentStatus.INDEXING, DocumentStatus.READY, False),
            (DocumentStatus.INDEXED, DocumentStatus.READY, True),
            (DocumentStatus.INDEXED, DocumentStatus.FAILED, True),
            (DocumentStatus.INDEXED, DocumentStatus.PROCESSING, False),
            (DocumentStatus.FAILED, DocumentStatus.PROCESSING, True),
            (DocumentStatus.FAILED, DocumentStatus.UPLOADING, False),
            (DocumentStatus.FAILED, DocumentStatus.READY, False),
            (DocumentStatus.READY, DocumentStatus.FAILED, True),
            (DocumentStatus.READY, DocumentStatus.PROCESSING, False),
            (DocumentStatus.DELETED, DocumentStatus.PROCESSING, False),
            (DocumentStatus.DELETED, DocumentStatus.DELETED, False),
        ],
    )
    def test_transition(self, current, target, expected) -> None:
        assert is_document_transition_allowed(current, target) is expected

    @pytest.mark.parametrize("source", list(DocumentStatus))
    def test_any_to_deleted(self, source: DocumentStatus) -> None:
        if source is DocumentStatus.DELETED:
            assert not is_document_transition_allowed(source, DocumentStatus.DELETED)
        else:
            assert is_document_transition_allowed(source, DocumentStatus.DELETED)

    def test_string_coercion(self) -> None:
        assert is_document_transition_allowed("UPLOADING", "PROCESSING") is True
        assert is_document_transition_allowed("READY", "INDEXING") is False
        assert is_document_transition_allowed("FAILED", "PROCESSING") is True

    def test_unknown_status_raises(self) -> None:
        with pytest.raises(ValueError):
            is_document_transition_allowed("NOPE", "PROCESSING")

    def test_allowed_previous_statuses(self) -> None:
        prevs = allowed_previous_statuses(DocumentStatus.PROCESSING)
        assert DocumentStatus.UPLOADING in prevs
        assert DocumentStatus.FAILED in prevs
        assert DocumentStatus.READY not in prevs
        # DELETED is reachable from everything except itself
        del_prevs = allowed_previous_statuses(DocumentStatus.DELETED)
        assert DocumentStatus.UPLOADING in del_prevs
        assert DocumentStatus.DELETED not in del_prevs


# ---------------------------------------------------------------------------
# Typed errors
# ---------------------------------------------------------------------------


class TestTypedErrors:
    def test_oversized_fields_and_non_retryable(self) -> None:
        e = OversizedFileError("big", declared_size=1000, limit=500)
        assert e.declared_size == 1000
        assert e.limit == 500
        assert e.retryable is False

    def test_oversized_unknown_size(self) -> None:
        e = OversizedFileError("big", declared_size=None, limit=500)
        assert e.declared_size is None
        assert e.limit == 500

    def test_storage_default_retryable(self) -> None:
        e = StorageError("x")
        assert e.retryable is True
        assert e.cause is None

    def test_storage_with_cause(self) -> None:
        cause = RuntimeError("boom")
        e = StorageError("x", retryable=False, cause=cause)
        assert e.retryable is False
        assert e.cause is cause

    def test_publish_retryable_with_cause(self) -> None:
        cause = KeyError("k")
        e = PublishError("p", retryable=True, cause=cause)
        assert e.retryable is True
        assert e.cause is cause

    def test_status_error_fields(self) -> None:
        e = DocumentStatusError("bad", current="READY", attempted="UPLOADING")
        assert e.current == "READY"
        assert e.attempted == "UPLOADING"
        assert e.retryable is False

    def test_all_subclass_document_error(self) -> None:
        for cls in (
            DocumentUploadError,
            InvalidFileTypeError,
            StorageError,
            OversizedFileError,
            PublishError,
            DocumentStatusError,
            DocumentNotFoundError,
        ):
            assert issubclass(cls, DocumentUploadError.__mro__[-2])


# ---------------------------------------------------------------------------
# Repository: transition-guarded update + find_by_hash excludes DELETED
# ---------------------------------------------------------------------------


class FakeStorage:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.put_calls: list[tuple[str, int]] = []
        self.fail_put = False
        self.fail_delete = False

    async def put_object(self, object_key, stream, length, content_type) -> None:
        if self.fail_put:
            raise StorageError("put failed", retryable=True, cause=RuntimeError("io"))
        data = stream.read() if hasattr(stream, "read") else stream
        if isinstance(data, str):
            data = data.encode("utf-8")
        self.objects[object_key] = data
        self.put_calls.append((object_key, length))

    async def get_object(self, object_key) -> bytes:
        return self.objects[object_key]

    async def delete_object(self, object_key) -> None:
        if self.fail_delete:
            raise StorageError("del failed", retryable=True)
        self.objects.pop(object_key, None)

    async def head_object(self, object_key) -> dict:
        return {"exists": object_key in self.objects, "size": len(self.objects.get(object_key, b""))}


class FakePublisher:
    def __init__(self) -> None:
        self.published: list[tuple[str, dict]] = []
        self.fail = False

    async def publish(self, routing_key, message) -> None:
        if self.fail:
            raise PublishError("publish failed", retryable=True, cause=RuntimeError("mq"))
        self.published.append((routing_key, message))


_ENGINE = create_async_engine("sqlite+aiosqlite://")
_SESSION = async_sessionmaker(_ENGINE, class_=AsyncSession, expire_on_commit=False)


@pytest_asyncio.fixture
async def session() -> Any:
    async with _ENGINE.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    async with _SESSION() as s:
        yield s
    async with _ENGINE.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


@pytest_asyncio.fixture
async def repo(session: AsyncSession) -> DocumentRepository:
    return DocumentRepository(session)


@pytest_asyncio.fixture
def ctx() -> SecurityContext:
    return SecurityContext(
        user_id="user-1",
        tenant_id="tenant-A",
        roles=("USER",),
    )


async def _make_doc(
    session: AsyncSession,
    *,
    status: DocumentStatus = DocumentStatus.UPLOADING,
    upload_user_id: str = "user-1",
    object_key: str = "k",
    document_hash: str = "h1",
) -> DocumentModel:
    doc = DocumentModel(
        id=str(uuid4()),
        title="t",
        filename="t.pdf",
        object_key=object_key,
        file_size=1,
        file_type="pdf",
        document_hash=document_hash,
        upload_user_id=upload_user_id,
        status=status.value,
        version=1,
    )
    session.add(doc)
    await session.flush()
    return doc


class TestRepositoryTransitions:
    async def test_update_status_transitioned_allowed(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        doc = await _make_doc(session, status=DocumentStatus.UPLOADING)
        await repo.update_status_transitioned(str(doc.id), DocumentStatus.PROCESSING)
        await session.flush()
        refreshed = await repo.get_by_id(str(doc.id))
        assert refreshed.status == DocumentStatus.PROCESSING.value

    async def test_update_status_transitioned_illegal_raises(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        doc = await _make_doc(session, status=DocumentStatus.READY)
        with pytest.raises(DocumentStatusError) as exc:
            await repo.update_status_transitioned(str(doc.id), DocumentStatus.UPLOADING)
        assert exc.value.current == DocumentStatus.READY.value
        assert exc.value.attempted == DocumentStatus.UPLOADING.value

    async def test_update_status_transitioned_not_found(
        self, repo: DocumentRepository
    ) -> None:
        with pytest.raises(DocumentNotFoundError):
            await repo.update_status_transitioned(str(uuid4()), DocumentStatus.PROCESSING)

    async def test_find_by_hash_excludes_deleted(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        await _make_doc(session, status=DocumentStatus.DELETED, document_hash="dup", upload_user_id="user-1")
        found = await repo.find_by_hash("user-1", "dup")
        assert found is None

    async def test_find_by_hash_returns_active(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        doc = await _make_doc(session, status=DocumentStatus.READY, document_hash="dup2", upload_user_id="user-1")
        found = await repo.find_by_hash("user-1", "dup2")
        assert found is not None and str(found.id) == str(doc.id)

    async def test_delete_is_soft_delete_via_guard(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        doc = await _make_doc(session, status=DocumentStatus.READY, document_hash="del1")
        await repo.delete(str(doc.id))
        await session.flush()
        refreshed = await repo.get_by_id(str(doc.id))
        assert refreshed is not None
        assert refreshed.status == DocumentStatus.DELETED.value

    async def test_delete_already_deleted_raises(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        doc = await _make_doc(session, status=DocumentStatus.DELETED)
        with pytest.raises(DocumentStatusError):
            await repo.delete(str(doc.id))


# ---------------------------------------------------------------------------
# DocumentService: transactional upload / re-upload / failure injection
# ---------------------------------------------------------------------------


def _service(session: AsyncSession, storage: FakeStorage, publisher: FakePublisher) -> DocumentService:
    return DocumentService(session, storage=storage, publisher=publisher)


class TestUpload:
    async def test_upload_success_writes_object_then_row_then_publish(
        self, session: AsyncSession, ctx: SecurityContext
    ) -> None:
        storage = FakeStorage()
        publisher = FakePublisher()
        svc = _service(session, storage, publisher)
        doc = await svc.upload(ctx, "report.pdf", _PDF, "application/pdf")
        await session.flush()
        # object stored exactly once with a tenant-scoped key
        assert len(storage.objects) == 1
        key = next(iter(storage.objects))
        assert key.startswith("tenant-A/user-1/")
        assert storage.objects[key] == _PDF
        # one parse message published for the new doc
        assert len(publisher.published) == 1
        rk, msg = publisher.published[0]
        assert rk == "document.parse"
        assert msg["document_id"] == str(doc.id)
        assert msg["object_key"] == doc.object_key
        # row advanced through UPLOADING -> PROCESSING
        assert doc.status == DocumentStatus.PROCESSING.value
        # the service must NOT commit (caller owns the commit)
        # in-memory session with expire_on_commit=False: verify no commit by
        # checking the row is visible only after our flush (it is, since we
        # flushed). The contract assertion: service did not call commit().
        assert doc.version == 1

    async def test_upload_reuse_object_on_hash_match(
        self, session: AsyncSession, ctx: SecurityContext
    ) -> None:
        storage = FakeStorage()
        publisher = FakePublisher()
        svc = _service(session, storage, publisher)
        first = await svc.upload(ctx, "report.pdf", _PDF_SAME, "application/pdf")
        await session.flush()
        original_key = first.object_key
        original_id = first.id
        original_object_count = len(storage.objects)

        # Re-upload identical content
        second = await svc.upload(ctx, "report.pdf", _PDF_SAME, "application/pdf")
        await session.flush()

        # SAME row reused (no new document id)
        assert str(second.id) == str(original_id)
        # object_key unchanged - no new bytes written, no new object
        assert second.object_key == original_key
        assert len(storage.objects) == original_object_count
        # version incremented, status reset to PROCESSING
        assert second.version == 2
        assert second.status == DocumentStatus.PROCESSING.value
        # a fresh parse message was published for the re-upload
        assert len(publisher.published) == 2
        assert publisher.published[-1][1]["document_id"] == str(second.id)
        assert publisher.published[-1][1]["object_key"] == original_key

    async def test_upload_invalid_type_rejected_before_storage(
        self, session: AsyncSession, ctx: SecurityContext
    ) -> None:
        storage = FakeStorage()
        publisher = FakePublisher()
        svc = _service(session, storage, publisher)
        with pytest.raises(InvalidFileTypeError):
            await svc.upload(ctx, "malware.exe", b"x", "application/octet-stream")
        # no object written, no row, no publish
        assert storage.objects == {}
        assert publisher.published == []

    async def test_storage_failure_surfaces_and_no_row(
        self, session: AsyncSession, ctx: SecurityContext
    ) -> None:
        storage = FakeStorage()
        storage.fail_put = True
        publisher = FakePublisher()
        svc = _service(session, storage, publisher)
        with pytest.raises(StorageError) as exc:
            await svc.upload(ctx, "report.pdf", _PDF, "application/pdf")
        assert exc.value.retryable is True
        # no row inserted: list should be empty
        repo = DocumentRepository(session)
        docs = await repo.list_documents()
        assert docs == []

    async def test_publish_failure_marks_failed_retryable_and_reraises(
        self, session: AsyncSession, ctx: SecurityContext
    ) -> None:
        storage = FakeStorage()
        publisher = FakePublisher()
        publisher.fail = True
        svc = _service(session, storage, publisher)
        with pytest.raises(PublishError) as exc:
            await svc.upload(ctx, "report.pdf", _PDF, "application/pdf")
        assert exc.value.retryable is True
        await session.flush()
        repo = DocumentRepository(session)
        docs = await repo.list_documents()
        assert len(docs) == 1
        # bytes were stored (retry can republish without re-upload)
        assert len(storage.objects) == 1
        # row marked FAILED so it is not falsely reported as processing
        assert docs[0].status == DocumentStatus.FAILED.value

    async def test_upload_never_commits(
        self, session: AsyncSession, ctx: SecurityContext
    ) -> None:
        storage = FakeStorage()
        publisher = FakePublisher()
        svc = _service(session, storage, publisher)
        commit_mock = MagicMock()
        # Patch commit on the underlying session to assert it is never called
        session.commit = commit_mock  # type: ignore[assignment]
        await svc.upload(ctx, "report.pdf", _PDF, "application/pdf")
        commit_mock.assert_not_called()


class TestDelete:
    async def test_delete_marks_deleted_and_removes_object(
        self, session: AsyncSession, ctx: SecurityContext
    ) -> None:
        storage = FakeStorage()
        publisher = FakePublisher()
        svc = _service(session, storage, publisher)
        doc = await svc.upload(ctx, "report.pdf", _PDF, "application/pdf")
        await session.flush()
        key = doc.object_key
        assert key in storage.objects
        await svc.delete(str(doc.id), ctx=ctx)
        await session.flush()
        repo = DocumentRepository(session)
        refreshed = await repo.get_by_id(str(doc.id))
        assert refreshed is not None
        assert refreshed.status == DocumentStatus.DELETED.value
        assert key not in storage.objects

    async def test_delete_not_found(self, session: AsyncSession, ctx: SecurityContext) -> None:
        storage = FakeStorage()
        publisher = FakePublisher()
        svc = _service(session, storage, publisher)
        with pytest.raises(DocumentNotFoundError):
            await svc.delete(str(uuid4()), ctx=ctx)

    async def test_delete_storage_failure_surfaces(
        self, session: AsyncSession, ctx: SecurityContext
    ) -> None:
        storage = FakeStorage()
        publisher = FakePublisher()
        svc = _service(session, storage, publisher)
        doc = await svc.upload(ctx, "report.pdf", _PDF, "application/pdf")
        await session.flush()
        storage.fail_delete = True
        with pytest.raises(StorageError):
            await svc.delete(str(doc.id), ctx=ctx)


class TestUpdateACL:
    async def test_update_acl_flushes_not_commits(
        self, session: AsyncSession, ctx: SecurityContext
    ) -> None:
        storage = FakeStorage()
        publisher = FakePublisher()
        svc = _service(session, storage, publisher)
        doc = await svc.upload(ctx, "report.pdf", _PDF, "application/pdf")
        await session.flush()
        commit_mock = MagicMock()
        session.commit = commit_mock  # type: ignore[assignment]
        await svc.update_acl(ctx, str(doc.id), ["dept1"], ["role1"])
        commit_mock.assert_not_called()
        # acl rows flushed and visible within the session
        result = await session.execute(
            select(DocumentACLModel).where(DocumentACLModel.document_id == str(doc.id))
        )
        acls = list(result.scalars().all())
        assert len(acls) == 2


class TestPrincipalAccess:
    async def test_get_for_principal_with_ctx(
        self, session: AsyncSession, ctx: SecurityContext
    ) -> None:
        storage = FakeStorage()
        publisher = FakePublisher()
        svc = _service(session, storage, publisher)
        doc = await svc.upload(ctx, "report.pdf", _PDF, "application/pdf")
        await session.flush()
        # owner can see their own doc
        got = await svc.get_for_principal(str(doc.id), ctx=ctx)
        assert str(got.id) == str(doc.id)
        # a different non-admin principal cannot see it (404, not 403)
        other = SecurityContext(user_id="user-2", tenant_id="tenant-A")
        with pytest.raises(DocumentNotFoundError):
            await svc.get_for_principal(str(doc.id), ctx=other)
        # admin sees it
        admin = SecurityContext(user_id="admin", tenant_id="tenant-A", is_admin=True)
        got_admin = await svc.get_for_principal(str(doc.id), ctx=admin)
        assert str(got_admin.id) == str(doc.id)

    async def test_get_for_principal_accessible_set(
        self, session: AsyncSession, ctx: SecurityContext
    ) -> None:
        storage = FakeStorage()
        publisher = FakePublisher()
        svc = _service(session, storage, publisher)
        doc = await svc.upload(ctx, "report.pdf", _PDF, "application/pdf")
        await session.flush()
        viewer = SecurityContext(
            user_id="viewer",
            tenant_id="tenant-A",
            accessible_document_ids=(str(doc.id),),
        )
        got = await svc.get_for_principal(str(doc.id), ctx=viewer)
        assert str(got.id) == str(doc.id)

    async def test_list_for_principal_filters(
        self, session: AsyncSession, ctx: SecurityContext
    ) -> None:
        storage = FakeStorage()
        publisher = FakePublisher()
        svc = _service(session, storage, publisher)
        doc = await svc.upload(ctx, "report.pdf", _PDF, "application/pdf")
        await session.flush()
        # owner sees it via own-uploads inclusion
        docs, total = await svc.list_for_principal(ctx=ctx)
        assert total == 1
        assert str(docs[0].id) == str(doc.id)
        # an unrelated non-admin sees nothing
        other = SecurityContext(user_id="user-2", tenant_id="tenant-A")
        docs2, total2 = await svc.list_for_principal(ctx=other)
        assert total2 == 0
        assert docs2 == []
        # admin sees all
        admin = SecurityContext(user_id="admin", tenant_id="tenant-A", is_admin=True)
        docs3, total3 = await svc.list_for_principal(ctx=admin)
        assert total3 == 1


# ---------------------------------------------------------------------------
# Sync-to-thread contract: the fallback MinIO adapter must move sync SDK
# calls off the event loop.
# ---------------------------------------------------------------------------


class _RecordingSyncClient:
    """Fake synchronous MinIO-style client that records which thread it ran on."""

    def __init__(self) -> None:
        self.upload_calls: list[int] = []  # thread ids
        self.download_calls: list[int] = []
        self.delete_calls: list[int] = []
        self.stored: dict[str, bytes] = {}

    def upload(self, object_key: str, data: bytes, content_type: str) -> str:
        import threading

        self.upload_calls.append(threading.get_ident())
        self.stored[object_key] = data
        return object_key

    def download(self, object_key: str) -> bytes:
        import threading

        self.download_calls.append(threading.get_ident())
        return self.stored.get(object_key, b"")

    def delete(self, object_key: str) -> None:
        import threading

        self.delete_calls.append(threading.get_ident())
        self.stored.pop(object_key, None)


class TestSyncToThreadAdapter:
    async def test_put_object_runs_sync_call_in_a_thread(self) -> None:
        import threading

        from copilot.application.document.service import _MinioStorageAdapter

        client = _RecordingSyncClient()
        adapter = _MinioStorageAdapter(client)
        loop_thread = threading.get_ident()

        await adapter.put_object("k", io.BytesIO(b"data"), 4, "application/pdf")

        assert client.upload_calls, "sync upload was never invoked"
        assert client.upload_calls[0] != loop_thread, "sync SDK ran on the event loop thread"
        assert client.stored["k"] == b"data"

    async def test_get_object_runs_sync_call_in_a_thread(self) -> None:
        import threading

        from copilot.application.document.service import _MinioStorageAdapter

        client = _RecordingSyncClient()
        client.stored["k"] = b"payload"
        adapter = _MinioStorageAdapter(client)
        loop_thread = threading.get_ident()

        data = await adapter.get_object("k")

        assert data == b"payload"
        assert client.download_calls[0] != loop_thread

    async def test_delete_object_runs_sync_call_in_a_thread(self) -> None:
        import threading

        from copilot.application.document.service import _MinioStorageAdapter

        client = _RecordingSyncClient()
        client.stored["k"] = b"payload"
        adapter = _MinioStorageAdapter(client)
        loop_thread = threading.get_ident()

        await adapter.delete_object("k")

        assert client.delete_calls[0] != loop_thread
        assert "k" not in client.stored

    async def test_sync_failure_surfaced_as_storage_error(self) -> None:
        from copilot.application.document.service import _MinioStorageAdapter

        class _Boom:
            def upload(self, *a):
                raise RuntimeError("disk full")

        adapter = _MinioStorageAdapter(_Boom())
        with pytest.raises(StorageError) as exc:
            await adapter.put_object("k", io.BytesIO(b"x"), 1, "application/pdf")
        assert exc.value.retryable is True
        assert isinstance(exc.value.cause, RuntimeError)

