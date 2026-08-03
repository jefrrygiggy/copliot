"""Abstract storage port.

The :class:`StoragePort` decouples :class:`~copilot.application.document.service.DocumentService`
from the concrete MinIO client. It is the single interface the application
layer programs against for object storage. Concrete adapters live in
:mod:`copilot.infrastructure.minio.client` (MinIO) and in the test suite
(fakes/doubles).

Contract guarantees (every implementation MUST honor these):

* Every method is ``async`` and never performs synchronous SDK work directly
  on the running event loop. Blocking SDK calls are offloaded with
  :func:`asyncio.to_thread`.
* Failures are NEVER swallowed. Any underlying storage failure is translated
  into :class:`copilot.domain.document.exceptions.StorageError` with
  ``retryable=True`` and the original exception chained as ``cause``. A caller
  MUST NOT see ``None`` when a write/read failed; it sees a typed error.
* ``put_object`` streams from ``BinaryIO`` using the supplied ``length`` so the
  caller is not forced to load the entire file into memory.

The exceptions ``StorageError`` / ``PublishError`` gain ``retryable`` and
``cause`` fields from the document-exceptions subtask. Because that subtask may
land independently of this file, the port tolerates both the enriched
constructor (``StorageError(message, retryable=..., cause=...)``) and the plain
``StorageError(message)`` form; see :func:`_storage_error` below.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, BinaryIO


def _storage_error(message: str, *, cause: Exception | None) -> Any:
    """Build a :class:`StorageError` tolerating an absent ``cause``/``retryable``.

    The document-exceptions subtask enriches ``StorageError`` with
    ``retryable`` and ``cause`` fields. This port may be imported before that
    enrichment lands, so we construct the exception defensively:

    1. enriched form -> ``StorageError(message, retryable=True, cause=cause)``
    2. plain form -> ``StorageError(message)`` with ``cause`` chained via
       ``__cause__``
    3. fallback -> ``RuntimeError`` if the class itself is unavailable (the
       failure is NEVER swallowed)

    In all cases the original ``cause`` is chained so ``raise ... from e``
    tracebacks survive.
    """
    try:
        from copilot.domain.document.exceptions import StorageError
    except ImportError:  # pragma: no cover - defensive, exceptions module always present
        err: Any = RuntimeError(message)
        if cause is not None:
            err.__cause__ = cause
        return err

    try:
        err = StorageError(message, retryable=True, cause=cause)
    except TypeError:  # plain constructor (pre-enrichment)
        err = StorageError(message)
        if cause is not None:
            err.__cause__ = cause
    return err


class StoragePort(ABC):
    """Abstract async object-storage port.

    All methods raise
    :class:`copilot.domain.document.exceptions.StorageError` (retryable) on any
    underlying failure. Implementations MUST NOT bare-``except: pass`` over
    storage errors; the failure must surface so the transaction owner can
    decide the outcome (mark the document FAILED, roll back the row, etc.).
    """

    @abstractmethod
    async def put_object(
        self,
        object_key: str,
        stream: BinaryIO,
        length: int,
        content_type: str,
    ) -> None:
        """Stream ``length`` bytes from ``stream`` to ``object_key``.

        Implementations MUST stream from the ``BinaryIO`` (not read it whole)
        so unbounded files never occupy the event loop's memory. Raises
        :class:`StorageError` (retryable) on any failure.
        """
        raise NotImplementedError

    @abstractmethod
    async def get_object(self, object_key: str) -> bytes:
        """Return the full object contents as bytes for ``object_key``.

        Used by the read/parse path. Raises :class:`StorageError` (retryable)
        on any failure (including a missing object).
        """
        raise NotImplementedError

    @abstractmethod
    async def delete_object(self, object_key: str) -> None:
        """Delete ``object_key``.

        A missing object is surfaced as :class:`StorageError` so the caller can
        decide whether that is recoverable. Never silently swallows the error.
        """
        raise NotImplementedError

    @abstractmethod
    async def head_object(self, object_key: str) -> dict[str, Any]:
        """Return existence/size metadata for ``object_key``.

        The returned dict exposes at least ``{"exists": bool, "size": int}``.
        Raises :class:`StorageError` (retryable) only on a transport/permission
        failure, NOT when the object is merely absent (absence is reported as
        ``{"exists": False, "size": 0}``).
        """
        raise NotImplementedError


# Re-export the factory so adapters and tests can build/patch the typed error.
__all__ = ["StoragePort", "_storage_error"]
