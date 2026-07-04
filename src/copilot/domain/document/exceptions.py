class DocumentError(Exception):
    """Base document error."""


class DocumentNotFoundError(DocumentError):
    """Document not found."""


class DocumentUploadError(DocumentError):
    """Failed to upload document."""


class DocumentProcessingError(DocumentError):
    """Failed to process document."""


class InvalidFileTypeError(DocumentError):
    """Unsupported file type."""


class StorageError(DocumentError):
    """MinIO storage error."""
