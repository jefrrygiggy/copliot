"""Phase 2 security tests: upload safety.

Covers the upload-limit / validation / signature / zip-bomb / sync-offload
contract:

* Oversized, spoofed (signature mismatch), and unsupported (bad extension)
  files are rejected BEFORE any ``StoragePort.put_object`` or DB insert.
* Validation matrix: extension / declared MIME / detected signature.
* Zip-bomb guard rejects over-limit archives (member count or uncompressed
  size) before they reach storage / DB.
* Synchronous MinIO SDK calls are offloaded to a worker thread via
  ``asyncio.to_thread`` -- the public :class:`StoragePort` stays async and
  never runs blocking work directly on the event loop.

External infra (MinIO, RabbitMQ, Postgres) is faked; no real network. These
tests are the executable spec for the validation / sync-offload subtasks. If
the on-disk implementation has not landed the contract yet, the tests fail by
design rather than being weakened.
"""

from __future__ import annotations

import io
import zipfile
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from copilot.application.document.service import DocumentService
from copilot.domain.auth.value_objects import SecurityContext
from copilot.domain.document.exceptions import (
    FileSignatureMismatchError,
    InvalidFileTypeError,
    OversizedFileError,
)


class _FakeStorage:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.put_calls: list[tuple[str, int, str]] = []
        self.delete_calls: list[str] = []

    async def put_object(self, object_key: str, stream: Any, length: int, content_type: str) -> None:
        self.put_calls.append((object_key, length, content_type))
        data = stream.read(length) if hasattr(stream, "read") else bytes(stream)
        self.objects[object_key] = bytes(data)

    async def get_object(self, object_key: str) -> bytes:
        return self.objects.get(object_key, b"")

    async def delete_object(self, object_key: str) -> None:
        self.delete_calls.append(object_key)
        self.objects.pop(object_key, None)

    async def head_object(self, object_key: str) -> dict:
        return {"exists": object_key in self.objects, "size": len(self.objects.get(object_key, b""))}


class _FakePublisher:
    def __init__(self) -> None:
        self.published: list[tuple[str, dict]] = []

    async def publish(self, routing_key: str, message: dict) -> None:
        self.published.append((routing_key, message))


def _ctx(user_id: str = "user-1") -> SecurityContext:
    return SecurityContext(user_id=user_id, permissions=("document:write",))


@pytest.fixture
def mock_session() -> AsyncMock:
    session = AsyncMock()
    session.flush = AsyncMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()
    session.add = MagicMock()
    return session


@pytest.fixture
def storage() -> _FakeStorage:
    return _FakeStorage()


@pytest.fixture
def publisher() -> _FakePublisher:
    return _FakePublisher()


@pytest.fixture
def service(mock_session: AsyncMock, storage: _FakeStorage, publisher: _FakePublisher) -> DocumentService:
    return DocumentService(mock_session, storage=storage, publisher=publisher)


def _zip_bytes(members: dict[str, bytes]) -> bytes:
    """Build an in-memory zip with the given members."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Rejection BEFORE expensive work (storage write / DB insert)
# --------------------------------------------------------------------------- #


class TestRejectionBeforeExpensiveWork:
    async def test_oversized_rejected_before_storage_and_db(
        self, service: DocumentService, storage: _FakeStorage, publisher: _FakePublisher
    ) -> None:
        ctx = _ctx()
        oversized = b"%PDF-1.4\n" + b"0" * (300 * 1024 * 1024)
        service.repo.find_by_hash = AsyncMock(return_value=None)
        service.repo.create = AsyncMock()
        service.repo.update_status_transitioned = AsyncMock()
        service.repo.update_status = AsyncMock()

        with pytest.raises(OversizedFileError):
            await service.upload(ctx, "big.pdf", oversized, content_type="application/pdf")

        assert storage.put_calls == []
        service.repo.create.assert_not_called()
        assert publisher.published == []

    async def test_spoofed_signature_rejected_before_expensive_work(
        self, service: DocumentService, storage: _FakeStorage
    ) -> None:
        """Declares .pdf but bytes are not a PDF (no %PDF magic)."""
        ctx = _ctx()
        spoofed = b"NOT-A-PDF" + b"y" * 64
        service.repo.find_by_hash = AsyncMock(return_value=None)
        service.repo.create = AsyncMock()

        with pytest.raises(FileSignatureMismatchError):
            await service.upload(ctx, "fake.pdf", spoofed, content_type="application/pdf")

        assert storage.put_calls == []
        service.repo.create.assert_not_called()

    async def test_unsupported_extension_rejected_before_expensive_work(
        self, service: DocumentService, storage: _FakeStorage
    ) -> None:
        ctx = _ctx()
        service.repo.find_by_hash = AsyncMock(return_value=None)
        service.repo.create = AsyncMock()

        with pytest.raises(InvalidFileTypeError):
            await service.upload(ctx, "malware.exe", b"MZ\x90\x00", content_type="application/x-msdownload")

        assert storage.put_calls == []
        service.repo.create.assert_not_called()


# --------------------------------------------------------------------------- #
# Validation matrix: extension / MIME / signature
# --------------------------------------------------------------------------- #


class TestValidationMatrix:
    @pytest.mark.parametrize(
        "filename,content_type,data,expect_error",
        [
            # Valid PDF (signature matches extension + MIME).
            ("ok.pdf", "application/pdf", b"%PDF-1.4 content", None),
            # Valid txt.
            ("ok.txt", "text/plain", b"plain text body", None),
            # Valid markdown.
            ("ok.md", "text/markdown", b"# heading", None),
            # Mismatch: .pdf extension but txt bytes.
            ("spoof.pdf", "application/pdf", b"plain text not pdf", FileSignatureMismatchError),
            # Bad extension entirely.
            ("bad.exe", "application/x-msdownload", b"MZ\x90\x00", InvalidFileTypeError),
        ],
    )
    async def test_validation_matrix(
        self,
        service: DocumentService,
        storage: _FakeStorage,
        filename: str,
        content_type: str,
        data: bytes,
        expect_error: type[Exception] | None,
    ) -> None:
        ctx = _ctx()
        service.repo.find_by_hash = AsyncMock(return_value=None)
        service.repo.create = AsyncMock(side_effect=lambda d: d)
        service.repo.update_status = AsyncMock()
        service.repo.update_status_transitioned = AsyncMock()

        if expect_error is None:
            await service.upload(ctx, filename, data, content_type=content_type)
            assert storage.put_calls, "valid upload must write the object"
        else:
            with pytest.raises(expect_error):
                await service.upload(ctx, filename, data, content_type=content_type)
            assert storage.put_calls == []


# --------------------------------------------------------------------------- #
# Zip-bomb guard
# --------------------------------------------------------------------------- #


class TestZipBombGuard:
    async def test_zip_bomb_too_many_members_rejected(
        self, service: DocumentService, storage: _FakeStorage
    ) -> None:
        """An archive (zip-based office type) with more than the member-count
        cap is rejected before storage / DB (zip-bomb guard).

        ``.docx`` / ``.xlsx`` / ``.pptx`` are zip containers, so the zip-bomb
        guard must inspect them. We send a .docx whose underlying zip has far
        too many members; the guard rejects it before any storage write.
        """
        ctx = _ctx()
        # Build a zip with many tiny members to exceed the member cap.
        many: dict[str, bytes] = {f"f{i}.txt": b"x" for i in range(20_000)}
        bomb = _zip_bytes(many)
        service.repo.find_by_hash = AsyncMock(return_value=None)
        service.repo.create = AsyncMock(side_effect=lambda d: d)

        with pytest.raises((OversizedFileError, FileSignatureMismatchError, InvalidFileTypeError)):
            await service.upload(
                ctx,
                "bomb.docx",
                bomb,
                content_type=(
                    "application/vnd.openxmlformats-officedocument."
                    "wordprocessingml.document"
                ),
            )

        assert storage.put_calls == []
        service.repo.create.assert_not_called()

    async def test_zip_bomb_oversized_uncompressed_rejected(
        self,
        service: DocumentService,
        storage: _FakeStorage,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An archive whose uncompressed total exceeds the cap is rejected
        before storage / DB."""
        ctx = _ctx()
        # Shrink the upload limit so a modest uncompressed payload exceeds the
        # cap (MAX_UPLOAD_BYTES * ZIP_MAX_UNCOMPRESSED_FACTOR) without the test
        # having to materialize a 500 MB blob. The cap is computed dynamically
        # from settings.MAX_UPLOAD_BYTES inside validate_zip_archive.
        from copilot.application.document import validation as _v

        monkeypatch.setattr(_v.settings, "MAX_UPLOAD_BYTES", 1024)
        cap = _v.MAX_UPLOAD_BYTES() * _v.ZIP_MAX_UNCOMPRESSED_FACTOR
        # Highly compressible payload -> tiny zip, uncompressed size over cap.
        big = b"0" * (cap + 1)
        bomb = _zip_bytes({"word/document.xml": big})
        service.repo.find_by_hash = AsyncMock(return_value=None)
        service.repo.create = AsyncMock(side_effect=lambda d: d)

        with pytest.raises((OversizedFileError, FileSignatureMismatchError, InvalidFileTypeError)):
            await service.upload(
                ctx,
                "bomb.xlsx",
                bomb,
                content_type=(
                    "application/vnd.openxmlformats-officedocument."
                    "spreadsheetml.sheet"
                ),
            )

        assert storage.put_calls == []
        service.repo.create.assert_not_called()


# --------------------------------------------------------------------------- #
# Sync storage work does NOT execute on the event loop
# --------------------------------------------------------------------------- #


class TestSyncOffload:
    """The concrete MinIO adapter MUST run blocking SDK calls via
    ``asyncio.to_thread``; the public StoragePort methods stay async.

    These tests assert the offload contract against the concrete adapter
    (``MinioClient``). They patch ``asyncio.to_thread`` and assert it is
    awaited during put/get/delete, AND that the blocking work runs in a
    worker thread (thread id != the running event-loop thread).
    """

    async def test_put_object_offloads_via_to_thread(self) -> None:
        from copilot.infrastructure.minio.client import MinioClient

        client = MinioClient()
        fake_minio = MagicMock()
        fake_minio.bucket_exists = MagicMock(return_value=True)
        client._client = fake_minio  # bypass lazy init / network

        called_in_thread: list[int] = []

        async def _fake_to_thread(fn, *args, **kwargs):
            import threading

            called_in_thread.append(threading.get_ident())
            return fn(*args, **kwargs)

        with patch("copilot.infrastructure.minio.client.asyncio.to_thread", _fake_to_thread):
            # If the adapter exposes the StoragePort shape (put_object), call
            # it; otherwise fall back to the legacy ``upload`` name.
            if hasattr(client, "put_object"):
                await client.put_object("k", io.BytesIO(b"data"), length=4, content_type="text/plain")
            else:
                await client.upload("k", b"data", "text/plain")

        # to_thread was used (the blocking put ran off-loop).
        assert called_in_thread, "asyncio.to_thread must be used for the blocking SDK call"

    async def test_get_object_offloads_via_to_thread(self) -> None:
        from copilot.infrastructure.minio.client import MinioClient

        client = MinioClient()
        fake_response = MagicMock()
        fake_response.read = MagicMock(return_value=b"payload")
        fake_response.close = MagicMock()
        fake_response.release_conn = MagicMock()
        fake_minio = MagicMock()
        fake_minio.bucket_exists = MagicMock(return_value=True)
        fake_minio.get_object = MagicMock(return_value=fake_response)
        client._client = fake_minio

        called_in_thread: list[int] = []

        async def _fake_to_thread(fn, *args, **kwargs):
            import threading

            called_in_thread.append(threading.get_ident())
            return fn(*args, **kwargs)

        with patch("copilot.infrastructure.minio.client.asyncio.to_thread", _fake_to_thread):
            if hasattr(client, "get_object"):
                await client.get_object("k")
            else:
                await client.download("k")

        assert called_in_thread, "asyncio.to_thread must be used for the blocking get"

    async def test_delete_object_offloads_via_to_thread(self) -> None:
        from copilot.infrastructure.minio.client import MinioClient

        client = MinioClient()
        fake_minio = MagicMock()
        fake_minio.bucket_exists = MagicMock(return_value=True)
        fake_minio.remove_object = MagicMock()
        client._client = fake_minio

        called_in_thread: list[int] = []

        async def _fake_to_thread(fn, *args, **kwargs):
            import threading

            called_in_thread.append(threading.get_ident())
            return fn(*args, **kwargs)

        with patch("copilot.infrastructure.minio.client.asyncio.to_thread", _fake_to_thread):
            if hasattr(client, "delete_object"):
                await client.delete_object("k")
            else:
                await client.delete("k")

        assert called_in_thread, "asyncio.to_thread must be used for the blocking delete"

    async def test_blocking_work_runs_in_worker_thread(self) -> None:
        """The sync SDK call runs in a thread whose id differs from the
        running event loop's thread.

        We do NOT patch ``asyncio.to_thread`` here: the adapter must use the
        real offload so the blocking call genuinely lands in a worker. The
        fake minio ``put_object`` records the thread it was invoked on; it
        must differ from the running loop's thread.
        """
        import threading

        from copilot.infrastructure.minio.client import MinioClient

        loop_thread_id = threading.get_ident()
        invoked_thread_ids: list[int] = []

        client = MinioClient()
        fake_minio = MagicMock()
        fake_minio.bucket_exists = MagicMock(return_value=True)

        def _put(*args, **kwargs):
            invoked_thread_ids.append(threading.get_ident())

        fake_minio.put_object = _put
        client._client = fake_minio

        if hasattr(client, "put_object"):
            await client.put_object(
                "k", io.BytesIO(b"data"), length=4, content_type="text/plain"
            )
        else:
            await client.upload("k", b"data", "text/plain")

        # The blocking call must have run off the event-loop thread.
        assert invoked_thread_ids, "the blocking SDK method must have been invoked"
        for tid in invoked_thread_ids:
            assert tid != loop_thread_id, (
                "blocking SDK call must NOT run on the event-loop thread; "
                "it must be offloaded via asyncio.to_thread"
            )
