"""Upload validation: size limits, extension/MIME/signature checks, zip-bomb guards.

Validation is performed BEFORE any expensive work (MinIO write, DB insert, parse)
and WITHOUT reading an unbounded file into memory. The stream-based size helper
(``stream_bounded``) counts bytes as they are consumed and raises
``OversizedFileError`` the moment ``settings.MAX_UPLOAD_BYTES`` is exceeded, so a
caller that streams the upload body can reject an oversized file before the full
read completes.

Validation order (per the phase-2 shared contract):

    a) extension in ALLOWED_FILE_TYPES
    b) declared content_type MIME whitelist
    c) magic-byte signature sniff on the first N bytes of the stream
    d) declared size vs settings.MAX_UPLOAD_BYTES (reject early)
    e) zip-bomb guard for zip-based archives (member count + uncompressed size)

The typed errors live in ``copilot.domain.document.exceptions`` (owned by the
status-transition subtask). This module imports them read-only; if the extended
exception hierarchy has not landed yet, local shims preserve the public API so
validation stays importable and testable in isolation.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import AsyncIterator
from typing import IO, BinaryIO

from copilot.application.document.constants import ALLOWED_FILE_TYPES
from copilot.config import settings

# --- typed errors (read-only import of the canonical hierarchy) -------------
# t1 owns copilot.domain.document.exceptions and is expected to add:
#   OversizedFileError(declared_size, limit), FileSignatureMismatchError(expected, detected)
# The base DocumentError + InvalidFileTypeError already exist. Import defensively
# so this module is usable even before the extended hierarchy lands.
try:  # pragma: no cover - import path depends on sibling subtask merge order
    from copilot.domain.document.exceptions import (
        DocumentError,
        FileSignatureMismatchError,
        InvalidFileTypeError,
        OversizedFileError,
    )
except ImportError:  # pragma: no cover - fallback shims, never canonical
    from copilot.domain.document.exceptions import (
        DocumentError,
        InvalidFileTypeError,
    )

    class OversizedFileError(DocumentError):  # type: ignore[no-redef]
        """Raised when an upload exceeds the configured byte limit."""

        def __init__(self, message: str, *, declared_size: int | None, limit: int) -> None:
            super().__init__(message)
            self.declared_size = declared_size
            self.limit = limit

    class FileSignatureMismatchError(DocumentError):  # type: ignore[no-redef]
        """Raised when detected magic bytes do not match the declared type."""

        def __init__(self, message: str, *, expected: str, detected: str | None) -> None:
            super().__init__(message)
            self.expected = expected
            self.detected = detected


__all__ = [
    "ALLOWED_MIME_TYPES",
    "MAGIC_SIGNATURES",
    "MAX_UPLOAD_BYTES",
    "ZIP_MAX_MEMBERS",
    "ZIP_MAX_UNCOMPRESSED_FACTOR",
    "BoundedReader",
    "stream_bounded",
    "validate_upload",
    "validate_zip_archive",
    "OversizedFileError",
    "FileSignatureMismatchError",
    "InvalidFileTypeError",
]


def _max_upload_bytes() -> int:
    """Return the configured upload byte limit with a safe default.

    ``settings.MAX_UPLOAD_BYTES`` is owned by the synthesis agent (config.py).
    If the field is absent at runtime (synthesis has not merged it yet) we fall
    back to 50 MiB, the documented default in the shared contract.
    """
    configured = getattr(settings, "MAX_UPLOAD_BYTES", None)
    if isinstance(configured, int) and configured > 0:
        return configured
    return 50 * 1024 * 1024


# Public alias so callers/tests can read the resolved limit without re-resolving.
def MAX_UPLOAD_BYTES() -> int:  # noqa: N802 - keep the contract-style name
    return _max_upload_bytes()


# Declared MIME whitelist. Keys are the canonical file_type; values are the set
# of accepted content_type strings. An empty ``content_type`` is tolerated (the
# signature sniff is the authoritative check) but a non-empty, unknown MIME is
# rejected.
ALLOWED_MIME_TYPES: dict[str, set[str]] = {
    "pdf": {"application/pdf"},
    "docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    },
    "xlsx": {
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    },
    "pptx": {
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    },
    "txt": {"text/plain"},
    "md": {"text/markdown", "text/x-markdown"},
}

# Magic-byte signatures: (file_type, prefix-bytes). The first N bytes of the
# stream are matched against these. ZIP-based OOXML formats all begin with the
# local PK header; the signature sniff confirms the family, and the dedicated
# zip-bomb guard (validate_zip_archive) inspects member structure.
MAGIC_SIGNATURES: dict[str, tuple[bytes, ...]] = {
    "pdf": (b"%PDF",),
    "docx": (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"),
    "xlsx": (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"),
    "pptx": (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"),
    # text types have no fixed magic; they are validated by decode-ability only.
}

# Zip-bomb caps. A zip-based archive is rejected when it has more than
# ZIP_MAX_MEMBERS entries or its total uncompressed size exceeds
# MAX_UPLOAD_BYTES() * ZIP_MAX_UNCOMPRESSED_FACTOR.
ZIP_MAX_MEMBERS: int = 10_000
ZIP_MAX_UNCOMPRESSED_FACTOR: int = 10


def _file_type_from_filename(filename: str) -> str:
    base = filename.replace("\\", "/").rsplit("/", 1)[-1]
    return base.rsplit(".", 1)[-1].lower() if "." in base else ""


def _check_extension(file_type: str) -> None:
    if file_type not in ALLOWED_FILE_TYPES:
        raise InvalidFileTypeError(f"File type '{file_type}' is not supported")


def _check_mime(file_type: str, content_type: str) -> None:
    ct = (content_type or "").strip().lower()
    if not ct:
        return  # signature sniff is authoritative when MIME is absent
    allowed = ALLOWED_MIME_TYPES.get(file_type, set())
    if allowed and ct not in allowed:
        raise InvalidFileTypeError(
            f"Declared content_type '{ct}' is not valid for '{file_type}'"
        )


def _check_signature(file_type: str, head_bytes: bytes) -> None:
    signatures = MAGIC_SIGNATURES.get(file_type)
    if not signatures:
        return  # text types have no magic; nothing to sniff
    if not head_bytes:
        raise FileSignatureMismatchError(
            "Empty file header; cannot verify signature",
            expected=file_type,
            detected=None,
        )
    if not any(head_bytes.startswith(sig) for sig in signatures):
        detected = head_bytes[:8].hex()
        raise FileSignatureMismatchError(
            f"File signature does not match '{file_type}'",
            expected=file_type,
            detected=detected,
        )


def _check_size(size: int) -> None:
    limit = _max_upload_bytes()
    if size is not None and size > limit:
        raise OversizedFileError(
            f"Declared size {size} exceeds limit {limit}",
            declared_size=size,
            limit=limit,
        )


def validate_upload(
    filename: str, content_type: str, size: int, head_bytes: bytes
) -> None:
    """Validate an upload before any expensive work.

    Raises the typed errors from ``copilot.domain.document.exceptions``:

    * ``InvalidFileTypeError`` - bad extension or declared MIME
    * ``FileSignatureMismatchError`` - magic bytes do not match the declared type
    * ``OversizedFileError`` - declared size exceeds ``settings.MAX_UPLOAD_BYTES``

    Zip-bomb inspection is intentionally separate (``validate_zip_archive``)
    because it needs the full archive stream, not just the head bytes.
    """
    file_type = _file_type_from_filename(filename)
    _check_extension(file_type)           # (a)
    _check_mime(file_type, content_type)  # (b)
    _check_signature(file_type, head_bytes)  # (c)
    _check_size(size)                     # (d)
    # (e) archive/zip-bomb guard: caller invokes validate_zip_archive for
    # zip-based types once the full stream is available.


async def stream_bounded(
    stream: IO[bytes] | BinaryIO, max_bytes: int | None = None
) -> AsyncIterator[bytes]:
    """Yield bytes from ``stream`` while enforcing a hard size ceiling.

    Reads in bounded chunks and raises ``OversizedFileError`` BEFORE the full
    read completes, the moment the running total exceeds the limit. This keeps
    an attacker from forcing the server to buffer an unbounded upload into
    memory. ``max_bytes`` defaults to ``settings.MAX_UPLOAD_BYTES``.
    """
    limit = max_bytes if max_bytes is not None and max_bytes > 0 else _max_upload_bytes()
    total = 0
    chunk_size = 64 * 1024
    while True:
        # ``read`` on a FastAPI UploadFile is awaitable, but to stay transport
        # agnostic we accept a sync binary stream; callers wrap UploadFile via
        # ``BoundedReader``. For a plain file-like object we read synchronously
        # in bounded pieces - this is a bounded, not unbounded, read.
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise OversizedFileError(
                f"Streamed size {total} exceeds limit {limit}",
                declared_size=total,
                limit=limit,
            )
        yield chunk


class BoundedReader:
    """Wrapper that bounds total bytes read from a binary stream.

    Usage with FastAPI ``UploadFile``::

        reader = BoundedReader(upload_file.file, limit=settings.MAX_UPLOAD_BYTES)
        head = reader.read(16)
        ... validate_upload(filename, content_type, size, head) ...
        async for chunk in stream_bounded(reader):
            ...

    Raises ``OversizedFileError`` the moment the running total would exceed the
    limit, regardless of how many subsequent reads are attempted.
    """

    def __init__(self, stream: IO[bytes] | BinaryIO, limit: int | None = None) -> None:
        self._stream = stream
        self.limit = limit if limit is not None and limit > 0 else _max_upload_bytes()
        self._total = 0

    @property
    def total_read(self) -> int:
        return self._total

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            # Read the next bounded chunk rather than the whole stream, so an
            # unbounded ``read()`` cannot drag the entire file into memory.
            size = 64 * 1024
        remaining = self.limit - self._total
        if remaining <= 0:
            raise OversizedFileError(
                f"Streamed size {self._total} exceeds limit {self.limit}",
                declared_size=self._total,
                limit=self.limit,
            )
        request = min(size, remaining, 64 * 1024)
        chunk = self._stream.read(request)
        if not chunk:
            return b""
        self._total += len(chunk)
        if self._total > self.limit:
            raise OversizedFileError(
                f"Streamed size {self._total} exceeds limit {self.limit}",
                declared_size=self._total,
                limit=self.limit,
            )
        return chunk

    # Delegate attribute access (seek/tell/close) to the underlying stream so
    # this stays a drop-in replacement for a binary file object.
    def __getattr__(self, name: str) -> object:
        return getattr(self._stream, name)


def validate_zip_archive(
    stream_or_path: IO[bytes] | BinaryIO | str | bytes,
    *,
    max_members: int = ZIP_MAX_MEMBERS,
    max_uncompressed: int | None = None,
) -> None:
    """Inspect a zip-based archive for zip-bomb characteristics.

    Rejects archives that:

    * have more than ``max_members`` entries, or
    * declare a total uncompressed size exceeding ``max_uncompressed``
      (defaults to ``MAX_UPLOAD_BYTES() * ZIP_MAX_UNCOMPRESSED_FACTOR``).

    A malformed/corrupt archive raises ``FileSignatureMismatchError``. A
    bomb-shaped archive (too many members, or a single entry whose declared
    uncompressed size alone exceeds the cap, or a running total that exceeds the
    cap) raises ``OversizedFileError``.

    The archive is iterated via ``zipfile``'s metadata (``infolist``), reading
    only entry headers and ``file_size`` - the decompressed payloads are NOT
    expanded, so the guard itself is cheap and memory-safe.
    """
    limit = max_uncompressed if max_uncompressed is not None and max_uncompressed > 0 else (
        _max_upload_bytes() * ZIP_MAX_UNCOMPRESSED_FACTOR
    )

    try:
        if isinstance(stream_or_path, bytes):
            archive = zipfile.ZipFile(io.BytesIO(stream_or_path))
        else:
            archive = zipfile.ZipFile(stream_or_path)
    except zipfile.BadZipFile as exc:
        raise FileSignatureMismatchError(
            "Archive is not a valid zip",
            expected="zip",
            detected="invalid-archive",
        ) from exc

    with archive:
        try:
            infos = archive.infolist()
        except Exception as exc:  # malformed central directory
            raise FileSignatureMismatchError(
                "Archive central directory is unreadable",
                expected="zip",
                detected="malformed-archive",
            ) from exc

        if len(infos) > max_members:
            raise OversizedFileError(
                f"Archive has {len(infos)} members; limit is {max_members}",
                declared_size=len(infos),
                limit=max_members,
            )

        total = 0
        for info in infos:
            member_size = getattr(info, "file_size", 0) or 0
            if member_size > limit:
                raise OversizedFileError(
                    f"Archive member '{info.filename}' decompresses to "
                    f"{member_size} bytes; limit is {limit}",
                    declared_size=member_size,
                    limit=limit,
                )
            total += member_size
            if total > limit:
                raise OversizedFileError(
                    f"Archive uncompressed size {total} exceeds limit {limit}",
                    declared_size=total,
                    limit=limit,
                )

        # Guard against zip bombs that hide behind a zero file_size but a
        # non-trivial compress_type (e.g. encrypted/imploded entries). If the
        # archive advertises compressed bytes far beyond the upload cap we also
        # reject it.
        compressed_total = sum((getattr(i, "compress_size", 0) or 0) for i in infos)
        if compressed_total > _max_upload_bytes():
            raise OversizedFileError(
                f"Archive compressed payload {compressed_total} exceeds "
                f"upload limit {_max_upload_bytes()}",
                declared_size=compressed_total,
                limit=_max_upload_bytes(),
            )
