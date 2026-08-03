"""Unit tests for the StoragePort/PublishPort adapters (subtask t2).

Verifies the contract guarantees owned by the storage-adapter subtask:

* synchronous minio SDK calls run via ``asyncio.to_thread`` (never on the
  event loop),
* storage failures surface as :class:`StorageError` (retryable) and are never
  swallowed,
* publish failures surface as :class:`PublishError` (retryable) and are never
  swallowed, including connect failures,
* ``put_object`` streams from the ``BinaryIO`` rather than reading the whole
  file eagerly,
* ``head_object`` distinguishes a missing object (``{"exists": False}``) from
  a transport failure (raised ``StorageError``).

External infra (MinIO, RabbitMQ) is faked/mocked - no network dependency.
"""

from __future__ import annotations

import asyncio
import io
import threading
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from copilot.domain.document.exceptions import PublishError, StorageError
from copilot.infrastructure.messaging.ports import PublishPort
from copilot.infrastructure.minio.client import MinioClient
from copilot.infrastructure.rabbitmq.publisher import RabbitMQPublisher
from copilot.infrastructure.storage.ports import StoragePort


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
class FakeMinioResponse:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self) -> bytes:
        return self._data

    def close(self) -> None:  # noqa: D401
        pass

    def release_conn(self) -> None:  # noqa: D401
        pass


class FakeMinioStat:
    def __init__(self, size: int) -> None:
        self.size = size


class FakeMinio:
    """Minimal fake of ``minio.Minio`` recording calls in-thread."""

    def __init__(
        self,
        *,
        get_data: bytes = b"",
        stat_size: int | None = 0,
        stat_error: Exception | None = None,
        put_error: Exception | None = None,
        get_error: Exception | None = None,
        remove_error: Exception | None = None,
        bucket_exists_error: Exception | None = None,
    ) -> None:
        self.get_data = get_data
        self.stat_size = stat_size
        self.stat_error = stat_error
        self.put_error = put_error
        self.get_error = get_error
        self.remove_error = remove_error
        self.bucket_exists_error = bucket_exists_error
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.bucket_exists_return = True
        self._thread_ids: list[int] = []

    def bucket_exists(self, bucket: str) -> bool:
        self.calls.append(("bucket_exists", (bucket,), {}))
        if self.bucket_exists_error:
            raise self.bucket_exists_error
        return self.bucket_exists_return

    def make_bucket(self, bucket: str) -> None:
        self.calls.append(("make_bucket", (bucket,), {}))

    def put_object(self, bucket: str, object_name: str, data: Any, **kwargs: Any) -> None:
        self.calls.append(("put_object", (bucket, object_name), kwargs))
        if self.put_error:
            raise self.put_error
        # Keep a handle to the stream so tests can assert it was forwarded,
        # not pre-read into bytes by the adapter.
        self.put_stream = data

    def get_object(self, bucket: str, object_name: str) -> FakeMinioResponse:
        self.calls.append(("get_object", (bucket, object_name), {}))
        if self.get_error:
            raise self.get_error
        return FakeMinioResponse(self.get_data)

    def remove_object(self, bucket: str, object_name: str) -> None:
        self.calls.append(("remove_object", (bucket, object_name), {}))
        if self.remove_error:
            raise self.remove_error

    def stat_object(self, bucket: str, object_name: str) -> FakeMinioStat:
        self.calls.append(("stat_object", (bucket, object_name), {}))
        if self.stat_error:
            raise self.stat_error
        return FakeMinioStat(self.stat_size or 0)


def _client_with(fake: FakeMinio) -> MinioClient:
    """Build a MinioClient whose underlying SDK client is ``fake`` (lazy)."""
    c = MinioClient()
    # Pre-seed the lazy client so no real Minio is constructed.
    c._client = fake  # type: ignore[assignment]
    return c


# ---------------------------------------------------------------------------
# StoragePort surface
# ---------------------------------------------------------------------------
class TestStoragePortSurface:
    def test_minio_client_implements_storage_port(self) -> None:
        assert isinstance(MinioClient(), StoragePort)

    async def test_put_object_streams_binaryio_without_eager_read(self) -> None:
        fake = FakeMinio()
        client = _client_with(fake)
        stream = io.BytesIO(b"hello world")

        await client.put_object("k", stream, length=11, content_type="text/plain")

        put_calls = [c for c in fake.calls if c[0] == "put_object"]
        assert len(put_calls) == 1
        method, _args, kwargs = put_calls[0]
        assert method == "put_object"
        # The stream is forwarded to the SDK (not pre-read into bytes).
        assert kwargs["length"] == 11
        assert kwargs["content_type"] == "text/plain"
        assert fake.put_stream is stream

    async def test_get_object_returns_bytes(self) -> None:
        fake = FakeMinio(get_data=b"\x01\x02\x03")
        client = _client_with(fake)
        data = await client.get_object("k")
        assert data == b"\x01\x02\x03"

    async def test_delete_object_calls_remove_object(self) -> None:
        fake = FakeMinio()
        client = _client_with(fake)
        await client.delete_object("k")
        assert any(name == "remove_object" for name, _, _ in fake.calls)

    async def test_head_object_present(self) -> None:
        fake = FakeMinio(stat_size=2048)
        client = _client_with(fake)
        head = await client.head_object("k")
        assert head == {"exists": True, "size": 2048}

    async def test_head_object_absent_is_not_an_error(self) -> None:
        class NoSuchKeyError(Exception):
            code = "NoSuchKey"

        fake = FakeMinio(stat_error=NoSuchKeyError())
        client = _client_with(fake)
        head = await client.head_object("k")
        assert head["exists"] is False
        assert head["size"] == 0

    async def test_head_object_transport_failure_raises(self) -> None:
        fake = FakeMinio(stat_error=RuntimeError("transport down"))
        client = _client_with(fake)
        with pytest.raises(StorageError) as exc_info:
            await client.head_object("k")
        assert exc_info.value.retryable is True


# ---------------------------------------------------------------------------
# Failure surfacing (never swallowed)
# ---------------------------------------------------------------------------
class TestStorageFailureSurfacing:
    async def test_put_object_failure_raises_storage_error(self) -> None:
        fake = FakeMinio(put_error=RuntimeError("minio down"))
        client = _client_with(fake)
        with pytest.raises(StorageError) as exc_info:
            await client.put_object("k", io.BytesIO(b"x"), 1, "text/plain")
        assert exc_info.value.retryable is True
        assert exc_info.value.cause is not None

    async def test_get_object_failure_raises_storage_error(self) -> None:
        fake = FakeMinio(get_error=RuntimeError("minio down"))
        client = _client_with(fake)
        with pytest.raises(StorageError):
            await client.get_object("k")

    async def test_delete_object_failure_raises_storage_error(self) -> None:
        fake = FakeMinio(remove_error=RuntimeError("minio down"))
        client = _client_with(fake)
        with pytest.raises(StorageError):
            await client.delete_object("k")

    async def test_bucket_exists_failure_raises_storage_error(self) -> None:
        """If bucket-ensure (bucket_exists/make_bucket) fails during a write,
        the failure MUST surface as StorageError rather than be swallowed."""
        fake = FakeMinio(bucket_exists_error=RuntimeError("connection refused"))
        client = _client_with(fake)
        with pytest.raises(StorageError) as exc_info:
            await client.put_object("k", io.BytesIO(b"x"), 1, "text/plain")
        assert exc_info.value.retryable is True
        assert exc_info.value.cause is not None


# ---------------------------------------------------------------------------
# Sync-to-thread offload regression
# ---------------------------------------------------------------------------
class TestSyncToThreadOffload:
    async def test_put_object_runs_sdk_call_in_a_thread(self) -> None:
        """The underlying sync SDK method MUST be invoked via asyncio.to_thread,
        not directly on the event loop's thread."""
        main_thread_id = threading.get_ident()
        sdk_call_thread_ids: list[int] = []

        class RecordingFake(FakeMinio):
            def put_object(self, bucket: str, object_name: str, data: Any, **kwargs: Any) -> None:
                sdk_call_thread_ids.append(threading.get_ident())
                super().put_object(bucket, object_name, data, **kwargs)

        fake = RecordingFake()
        client = _client_with(fake)

        await client.put_object("k", io.BytesIO(b"x"), 1, "text/plain")

        assert sdk_call_thread_ids, "the SDK put_object was never invoked"
        # The SDK call ran on a worker thread, NOT the event-loop's thread.
        assert all(tid != main_thread_id for tid in sdk_call_thread_ids)

    async def test_to_thread_is_actually_used_for_get_and_delete(self) -> None:
        """Confirm to_thread is the offload path for read/delete too: patch
        asyncio.to_thread and assert it was awaited per call."""
        for fake, op in [
            (FakeMinio(get_data=b"x"), lambda c: c.get_object("k")),
            (FakeMinio(), lambda c: c.delete_object("k")),
        ]:
            client = _client_with(fake)
            counter = {"n": 0}

            async def recording_to_thread(
                func: Any, *args: Any, _counter: dict[str, int] = counter, **kwargs: Any
            ) -> Any:
                _counter["n"] += 1
                return await asyncio.get_event_loop().run_in_executor(None, func, *args)

            with patch("copilot.infrastructure.minio.client.asyncio.to_thread", recording_to_thread):
                await op(client)
            assert counter["n"] == 1


# ---------------------------------------------------------------------------
# Legacy wrappers (backward compatibility for non-migrated callers)
# ---------------------------------------------------------------------------
class TestLegacyWrappers:
    async def test_upload_delegates_to_put_object(self) -> None:
        fake = FakeMinio()
        client = _client_with(fake)
        key = await client.upload("k", b"data", "text/plain")
        assert key == "k"
        assert any(name == "put_object" for name, _, _ in fake.calls)

    async def test_download_delegates_to_get_object(self) -> None:
        fake = FakeMinio(get_data=b"payload")
        client = _client_with(fake)
        assert await client.download("k") == b"payload"

    async def test_delete_delegates_to_delete_object(self) -> None:
        fake = FakeMinio()
        client = _client_with(fake)
        await client.delete("k")
        assert any(name == "remove_object" for name, _, _ in fake.calls)


# ---------------------------------------------------------------------------
# PublishPort
# ---------------------------------------------------------------------------
class TestPublishPortSurface:
    def test_rabbitmq_publisher_implements_publish_port(self) -> None:
        assert isinstance(RabbitMQPublisher(), PublishPort)

    async def test_publish_success(self) -> None:
        pub = RabbitMQPublisher()
        exchange = MagicMock()
        # publisher_confirms: a successful publish returns the broker Ack
        # confirm frame (or None on brokers without confirms). Model the ack
        # so publish() does not misread a bare MagicMock as a nack.
        from pamqp.commands import Basic

        exchange.publish = AsyncMock(return_value=Basic.Ack())
        pub._exchange = exchange  # type: ignore[assignment]
        pub._channel = MagicMock()  # type: ignore[assignment]

        await pub.publish("document.parse", {"document_id": "1"})

        exchange.publish.assert_awaited_once()
        args = exchange.publish.call_args
        assert args.kwargs["routing_key"] == "document.parse"

    async def test_publish_success_with_none_confirm(self) -> None:
        """A None confirm (broker without confirms) is also a published success."""
        pub = RabbitMQPublisher()
        exchange = MagicMock()
        exchange.publish = AsyncMock(return_value=None)
        pub._exchange = exchange  # type: ignore[assignment]
        pub._channel = MagicMock()  # type: ignore[assignment]

        await pub.publish("document.parse", {"document_id": "1"})

        exchange.publish.assert_awaited_once()

    async def test_publish_failure_raises_publish_error(self) -> None:
        pub = RabbitMQPublisher()
        exchange = MagicMock()
        exchange.publish = AsyncMock(side_effect=RuntimeError("broker down"))
        pub._exchange = exchange  # type: ignore[assignment]
        pub._channel = MagicMock()  # type: ignore[assignment]

        with pytest.raises(PublishError) as exc_info:
            await pub.publish("document.parse", {"document_id": "1"})
        assert exc_info.value.retryable is True
        assert exc_info.value.cause is not None

    async def test_connect_failure_surfaces_as_publish_error(self) -> None:
        """A connect failure MUST NOT be hidden behind silent retries."""
        pub = RabbitMQPublisher()
        # No channel/exchange set, so publish() will call connect().
        with (
            patch.object(pub, "connect", new=AsyncMock(side_effect=RuntimeError("amqp refused"))),
            pytest.raises(PublishError) as exc_info,
        ):
            await pub.publish("document.parse", {"document_id": "1"})
        assert exc_info.value.retryable is True

    async def test_close_is_best_effort_and_resets_state(self) -> None:
        pub = RabbitMQPublisher()
        conn = MagicMock()
        conn.close = AsyncMock()
        pub._connection = conn  # type: ignore[assignment]
        await pub.close()  # must not raise
        assert pub._connection is None
        assert pub._channel is None
        assert pub._exchange is None

    async def test_close_swallows_failure_without_masking_publish(self) -> None:
        pub = RabbitMQPublisher()
        conn = MagicMock()
        conn.close = AsyncMock(side_effect=RuntimeError("already closed"))
        pub._connection = conn  # type: ignore[assignment]
        # close must not raise even when the underlying close fails.
        await pub.close()
        assert pub._connection is None
