"""MinIO storage adapter implementing :class:`StoragePort`.

Every synchronous minio SDK call (``put_object``, ``get_object``,
``remove_object``, ``stat_object``, ``bucket_exists``, ``make_bucket``) is
offloaded to a worker thread via :func:`asyncio.to_thread` so the event loop is
never blocked by blocking I/O. The public methods stay ``async`` and raise
:class:`copilot.domain.document.exceptions.StorageError` (retryable) on any
underlying failure - failures are never swallowed.

The object-key is the ONLY source of truth for where bytes live. This adapter
never invents a key: it writes/reads/deletes exactly the ``object_key`` the
caller supplies (the service owns key generation).
"""

from __future__ import annotations

import asyncio
from typing import Any, BinaryIO

from minio import Minio
from urllib3 import PoolManager, Timeout

from copilot.config import settings
from copilot.domain.document.exceptions import StorageError
from copilot.infrastructure.storage.ports import StoragePort, _storage_error


def _read_response(response: Any) -> bytes:
    """Read, close, and release a minio ``get_object`` HTTP response in-thread.

    Runs inside :func:`asyncio.to_thread` so the blocking ``read()`` never
    touches the event loop.
    """
    try:
        data: bytes = response.read()
    finally:
        try:
            response.close()
        finally:
            response.release_conn()
    return data


class MinioClient(StoragePort):
    """MinIO storage client with lazy initialization.

    Implements :class:`~copilot.infrastructure.storage.ports.StoragePort`. All
    blocking SDK work is wrapped in :func:`asyncio.to_thread`; any minio
    exception surfaces as :class:`StorageError` (retryable=True).
    """

    def __init__(self) -> None:
        self._client: Minio | None = None

    @property
    def client(self) -> Minio:
        """Lazily construct the sync :class:`minio.Minio` client.

        NOTE: bucket-ensure (``bucket_exists`` / ``make_bucket``) is performed
        inside :meth:`_ensure_client_and_bucket_threaded`, which runs on a
        worker thread via :func:`asyncio.to_thread` - never on the event loop.
        This property only constructs the client object; it does not perform
        any blocking I/O.
        """
        if self._client is None:
            # The MinIO SDK is synchronous.  Explicit transport deadlines are
            # essential because callers offload it to a worker thread: an
            # asyncio timeout can stop awaiting a thread, but cannot terminate
            # a socket operation already running inside that thread.
            http_client = PoolManager(
                timeout=Timeout(connect=2.0, read=3.0),
                retries=False,
                maxsize=10,
            )
            self._client = Minio(
                settings.MINIO_ENDPOINT,
                access_key=settings.MINIO_ACCESS_KEY,
                secret_key=settings.MINIO_SECRET_KEY,
                secure=settings.MINIO_SECURE,
                http_client=http_client,
            )
        return self._client

    def _ensure_client_and_bucket_threaded(self) -> Minio:
        """Construct the client (if needed) and ensure the bucket exists.

        Runs entirely inside a worker thread (called via ``to_thread``). Both
        ``bucket_exists`` and ``make_bucket`` are blocking SDK calls.
        """
        client = self.client
        if not client.bucket_exists(settings.MINIO_BUCKET):
            client.make_bucket(settings.MINIO_BUCKET)
        return client

    # ------------------------------------------------------------------
    # StoragePort implementation
    # ------------------------------------------------------------------
    async def put_object(
        self,
        object_key: str,
        stream: BinaryIO,
        length: int,
        content_type: str,
    ) -> None:
        """Stream ``length`` bytes from ``stream`` into ``object_key``.

        The stream is forwarded directly to the minio SDK so the whole file is
        never loaded into memory. Raises :class:`StorageError` on any failure.
        """
        try:
            await asyncio.to_thread(self._put_object_threaded, object_key, stream, length, content_type)
        except StorageError:
            raise
        except Exception as exc:  # noqa: BLE001 - translate to typed error
            raise _storage_error(
                f"Failed to put object '{object_key}' to bucket '{settings.MINIO_BUCKET}'",
                cause=exc,
            ) from exc

    def _put_object_threaded(
        self,
        object_key: str,
        stream: BinaryIO,
        length: int,
        content_type: str,
    ) -> None:
        client = self._ensure_client_and_bucket_threaded()
        client.put_object(
            settings.MINIO_BUCKET,
            object_key,
            stream,
            length=length,
            content_type=content_type,
        )

    async def get_object(self, object_key: str) -> bytes:
        """Return the full object contents as bytes for ``object_key``.

        Raises :class:`StorageError` (retryable) on any failure, including a
        missing object.
        """
        try:
            return await asyncio.to_thread(self._get_object_threaded, object_key)
        except StorageError:
            raise
        except Exception as exc:  # noqa: BLE001 - translate to typed error
            raise _storage_error(
                f"Failed to get object '{object_key}' from bucket '{settings.MINIO_BUCKET}'",
                cause=exc,
            ) from exc

    def _get_object_threaded(self, object_key: str) -> bytes:
        client = self._ensure_client_and_bucket_threaded()
        response = client.get_object(settings.MINIO_BUCKET, object_key)
        return _read_response(response)

    async def delete_object(self, object_key: str) -> None:
        """Delete ``object_key``.

        A missing object surfaces as :class:`StorageError` so the caller can
        decide whether that is recoverable; the error is never swallowed.
        """
        try:
            await asyncio.to_thread(self._delete_object_threaded, object_key)
        except StorageError:
            raise
        except Exception as exc:  # noqa: BLE001 - translate to typed error
            raise _storage_error(
                f"Failed to delete object '{object_key}' from bucket '{settings.MINIO_BUCKET}'",
                cause=exc,
            ) from exc

    def _delete_object_threaded(self, object_key: str) -> None:
        client = self._ensure_client_and_bucket_threaded()
        client.remove_object(settings.MINIO_BUCKET, object_key)

    async def head_object(self, object_key: str) -> dict[str, Any]:
        """Return existence/size metadata for ``object_key``.

        Absence is reported as ``{"exists": False, "size": 0}`` rather than
        raised; a transport/permission failure raises :class:`StorageError`.
        """
        try:
            return await asyncio.to_thread(self._head_object_threaded, object_key)
        except StorageError:
            raise
        except Exception as exc:  # noqa: BLE001 - translate to typed error
            raise _storage_error(
                f"Failed to stat object '{object_key}' in bucket '{settings.MINIO_BUCKET}'",
                cause=exc,
            ) from exc

    def _head_object_threaded(self, object_key: str) -> dict[str, Any]:
        client = self._ensure_client_and_bucket_threaded()
        try:
            obj = client.stat_object(settings.MINIO_BUCKET, object_key)
        except Exception as exc:  # noqa: BLE001 - minio raises S3Error on missing key
            # The minio SDK raises ``S3Error`` with code NoSuchKey for a missing
            # object; that is presence information, not a transport failure.
            if _is_not_found(exc):
                return {"exists": False, "size": 0, "error": None}
            raise
        return {"exists": True, "size": int(getattr(obj, "size", 0) or 0)}

    # ------------------------------------------------------------------
    # Backward-compatible async wrappers (kept so pre-existing callers and
    # tests that reference the old method names keep working while the
    # document service migrates to the StoragePort surface).
    # ------------------------------------------------------------------
    async def upload(self, object_key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        """Legacy byte-buffer upload; delegates to :meth:`put_object`."""
        import io

        await self.put_object(object_key, io.BytesIO(data), len(data), content_type)
        return object_key

    async def download(self, object_key: str) -> bytes:
        """Legacy download; delegates to :meth:`get_object`."""
        return await self.get_object(object_key)

    async def delete(self, object_key: str) -> None:
        """Legacy delete; delegates to :meth:`delete_object`."""
        await self.delete_object(object_key)


def _is_not_found(exc: BaseException) -> bool:
    """Heuristic: did the minio SDK reject a stat because the key is absent?

    minio raises :class:`minio.error.S3Error` with ``code == "NoSuchKey"`` (or
    HTTP 404) for missing objects. We treat that as presence information and
    return ``{"exists": False}`` rather than a retryable error.
    """
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code in {"NoSuchKey", "NoSuchObject"}:
        return True
    status = getattr(getattr(exc, "response", None), "status", None)
    return status == 404


minio_client = MinioClient()
