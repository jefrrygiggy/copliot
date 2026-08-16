"""Document-domain error hierarchy.

These are the ONLY exceptions raised by the upload/ACL/MCP paths for the
document failure cases. Each carries structured fields so routers can map
them to HTTP responses without string parsing. The ``retryable`` flag lets
callers decide whether a retry is meaningful (transient infra failure) or
pointless (validation / illegal transition).
"""

from __future__ import annotations

from typing import Any


class DocumentError(Exception):
    """Base document error."""

    #: Whether a retry of the same operation could succeed. Subclasses
    #: override this; default is non-retryable.
    retryable: bool = False

    def __init__(self, message: str = "") -> None:
        super().__init__(message)
        self.message = message

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.message or self.__class__.__name__


class DocumentNotFoundError(DocumentError):
    """Document not found (or not visible to the principal - 404)."""


class DocumentUploadError(DocumentError):
    """Failed to upload document."""


class DocumentProcessingError(DocumentError):
    """Failed to process document."""


class InvalidFileTypeError(DocumentError):
    """Unsupported file type (extension/MIME/signature). Non-retryable."""

    retryable = False


class InvalidDocumentVisibilityError(DocumentError):
    """The requested upload visibility or its ACL targets are invalid."""

    retryable = False


class StorageError(DocumentError):
    """Object-storage error. Transient by default (network / MinIO down)."""

    retryable = True

    def __init__(
        self,
        message: str = "",
        *,
        retryable: bool = True,
        cause: Exception | None = None,
    ) -> None:
        super().__init__(message)
        # Allow callers to mark a storage error non-retryable (e.g. a
        # permanently invalid object key) while preserving the cause.
        self.retryable = retryable
        self.cause: Exception | None = cause


class OversizedFileError(DocumentError):
    """File exceeds the configured upload limit. Non-retryable."""

    retryable = False

    def __init__(
        self, message: str = "", *, declared_size: int | None = None, limit: int
    ) -> None:
        super().__init__(message)
        self.declared_size: int | None = declared_size
        self.limit: int = limit

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        size = "unknown" if self.declared_size is None else f"{self.declared_size}B"
        return self.message or f"File size {size} exceeds limit {self.limit}B"


class FileSignatureMismatchError(DocumentError):
    """Detected magic-byte signature does not match the declared type.

    Non-retryable: re-sending the same bytes will not change the signature.
    """

    retryable = False

    def __init__(
        self, message: str = "", *, expected: str, detected: str | None = None
    ) -> None:
        super().__init__(message)
        self.expected: str = expected
        self.detected: str | None = detected

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        det = self.detected if self.detected is not None else "unknown"
        return self.message or f"File signature mismatch: expected={self.expected}, detected={det}"


class DocumentStatusError(DocumentError):
    """Illegal document status transition. Non-retryable."""

    retryable = False

    def __init__(
        self, message: str = "", *, current: str, attempted: str
    ) -> None:
        super().__init__(message)
        self.current: str = current
        self.attempted: str = attempted

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return self.message or (
            f"Illegal document status transition: {self.current} -> {self.attempted}"
        )


class DocumentVersionConflictError(DocumentError):
    """Optimistic-lock conflict while replacing document content.

    ``expected_version`` is the latest version supplied by the caller (HTTP
    ``If-Match``); ``actual_version`` is the current ETag/latest version when it
    is known.  The error is intentionally non-retryable without first
    refreshing the document, because blindly replaying stale bytes could
    overwrite a newer edit.
    """

    retryable = False

    def __init__(
        self,
        message: str = "",
        *,
        expected_version: int,
        actual_version: int | None = None,
    ) -> None:
        super().__init__(message)
        self.expected_version = expected_version
        self.actual_version = actual_version

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        if self.message:
            return self.message
        actual = "unknown" if self.actual_version is None else str(self.actual_version)
        return (
            "Document version conflict: "
            f"expected version {self.expected_version}, actual {actual}"
        )


class PublishError(DocumentError):
    """Failed to publish a processing message to the message queue.

    Transient by default: the bytes are already stored; only the enqueue
    failed, so a retry that republishes (without re-uploading) can succeed.
    """

    retryable = True

    def __init__(
        self,
        message: str = "",
        *,
        retryable: bool = True,
        cause: Exception | None = None,
        **_extra: Any,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.cause: Exception | None = cause
