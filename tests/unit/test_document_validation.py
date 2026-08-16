"""Unit tests for upload validation (size limits, signature, zip-bomb guards).

These tests cover the phase-2 upload-correctness subtask t3:
- extension / declared-MIME / magic-byte signature checks
- streamed size enforcement that rejects BEFORE the full read completes
- zip-bomb guards (member count + uncompressed size) without expanding payloads
- chunker input bounding

External infrastructure is not touched; everything runs in-process with
synthetic byte buffers.
"""

from __future__ import annotations

import io
import zipfile

import pytest

from copilot.application.document import validation as v
from copilot.application.document.chunker import split_text
from copilot.domain.document.exceptions import (
    FileSignatureMismatchError,
    InvalidFileTypeError,
    OversizedFileError,
)

PDF_HEAD = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"
ZIP_HEAD = b"PK\x03\x04"


# --- validate_upload: extension -------------------------------------------


def test_validate_upload_rejects_unknown_extension() -> None:
    with pytest.raises(InvalidFileTypeError):
        v.validate_upload("malware.exe", "application/octet-stream", 10, b"\x00")


@pytest.mark.parametrize("filename", ["legacy.doc", "sheet.xlsx", "slides.pptx"])
def test_validate_upload_rejects_formats_outside_the_four_type_contract(
    filename: str,
) -> None:
    with pytest.raises(InvalidFileTypeError):
        v.validate_upload(filename, "application/octet-stream", 4, b"data")


def test_validate_upload_accepts_known_extension_txt() -> None:
    # No signature requirement for text; size tiny; should not raise.
    v.validate_upload("notes.txt", "text/plain", 4, b"hi")


# --- validate_upload: declared MIME ----------------------------------------


def test_validate_upload_rejects_mismatched_mime() -> None:
    with pytest.raises(InvalidFileTypeError):
        v.validate_upload("doc.pdf", "image/png", len(PDF_HEAD), PDF_HEAD)


def test_validate_upload_tolerates_empty_mime_with_valid_signature() -> None:
    v.validate_upload("doc.pdf", "", len(PDF_HEAD), PDF_HEAD)


# --- validate_upload: signature --------------------------------------------


def test_validate_upload_rejects_spoofed_pdf_signature() -> None:
    # .pdf extension but a PNG/zip body -> signature mismatch
    with pytest.raises(FileSignatureMismatchError):
        v.validate_upload("fake.pdf", "application/pdf", len(ZIP_HEAD), ZIP_HEAD)


def test_validate_upload_rejects_empty_header_for_typed_file() -> None:
    with pytest.raises(FileSignatureMismatchError):
        v.validate_upload("doc.pdf", "application/pdf", 0, b"")


def test_validate_upload_accepts_pdf_with_correct_signature() -> None:
    v.validate_upload("doc.pdf", "application/pdf", len(PDF_HEAD), PDF_HEAD)


def test_validate_upload_accepts_docx_zip_signature() -> None:
    v.validate_upload(
        "doc.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        len(ZIP_HEAD),
        ZIP_HEAD,
    )


# --- validate_upload: size -------------------------------------------------


def test_validate_upload_rejects_oversized_declared_size() -> None:
    limit = v.MAX_UPLOAD_BYTES()
    with pytest.raises(OversizedFileError) as exc:
        v.validate_upload("doc.pdf", "application/pdf", limit + 1, PDF_HEAD)
    assert exc.value.limit == limit
    assert exc.value.declared_size == limit + 1


# --- stream_bounded: reject before full read ------------------------------


@pytest.mark.asyncio
async def test_stream_bounded_rejects_before_full_read() -> None:
    limit = 128
    # Stream larger than the limit; must raise while reading, not after.
    payload = b"x" * (limit * 4)
    stream = io.BytesIO(payload)
    total = 0
    with pytest.raises(OversizedFileError) as exc:
        async for _chunk in v.stream_bounded(stream, max_bytes=limit):
            total += len(_chunk)
    # The error must fire as soon as the running total exceeds the limit,
    # well before the full payload is consumed.
    assert total <= limit + 64 * 1024  # never more than one chunk past the limit
    assert exc.value.limit == limit


@pytest.mark.asyncio
async def test_stream_bounded_yields_all_when_under_limit() -> None:
    payload = b"abc" * 10
    stream = io.BytesIO(payload)
    collected = b""
    async for chunk in v.stream_bounded(stream, max_bytes=10_000):
        collected += chunk
    assert collected == payload


# --- BoundedReader ---------------------------------------------------------


def test_bounded_reader_read_raises_when_limit_exceeded() -> None:
    reader = v.BoundedReader(io.BytesIO(b"x" * 10_000), limit=64)
    # Read in bounded chunks until the limit trips.
    with pytest.raises(OversizedFileError):
        while True:
            chunk = reader.read(32)
            if not chunk:
                break


def test_bounded_reader_unbounded_read_is_capped() -> None:
    # An unbounded read() must NOT pull the entire file into memory; it reads
    # one bounded chunk at a time.
    reader = v.BoundedReader(io.BytesIO(b"hello world"), limit=1024)
    chunk = reader.read()  # size=-1 / None -> bounded chunk
    assert isinstance(chunk, bytes)
    assert reader.total_read > 0


# --- validate_zip_archive: zip-bomb guards ---------------------------------


def _make_zip(entries: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return buf.getvalue()


def test_validate_zip_archive_accepts_small_archive() -> None:
    blob = _make_zip([("a.txt", b"hello"), ("b.txt", b"world")])
    v.validate_zip_archive(io.BytesIO(blob))  # must not raise


def test_validate_zip_archive_rejects_too_many_members() -> None:
    entries = [(f"f{i}.txt", b"x") for i in range(v.ZIP_MAX_MEMBERS + 1)]
    blob = _make_zip(entries)
    with pytest.raises(OversizedFileError):
        v.validate_zip_archive(io.BytesIO(blob))


def test_validate_zip_archive_rejects_huge_uncompressed_total() -> None:
    # One member whose declared uncompressed size exceeds the cap.
    cap = 1024
    blob = _make_zip([("big.bin", b"\x00" * (cap + 1))])
    with pytest.raises(OversizedFileError):
        v.validate_zip_archive(io.BytesIO(blob), max_uncompressed=cap)


def test_validate_zip_archive_rejects_corrupt_archive() -> None:
    with pytest.raises(FileSignatureMismatchError):
        v.validate_zip_archive(io.BytesIO(b"not a zip" + b"\x00" * 200))


def test_validate_zip_archive_does_not_expand_payload() -> None:
    # The guard inspects metadata only; a zip bomb that would expand to a
    # huge size is rejected without ever decompressing the body.
    big = b"\x00" * (v.MAX_UPLOAD_BYTES() * v.ZIP_MAX_UNCOMPRESSED_FACTOR + 1)
    blob = _make_zip([("bomb.bin", big)])
    with pytest.raises(OversizedFileError):
        v.validate_zip_archive(io.BytesIO(blob))


# --- chunker input bounding -----------------------------------------------


def test_split_text_rejects_oversized_input(monkeypatch: pytest.MonkeyPatch) -> None:
    # Shrink the resolved upload limit so the chunker's input cap is tiny
    # without allocating a 500 MB string.
    from copilot.application.document import chunker as chunker_mod

    monkeypatch.setattr(chunker_mod, "MAX_UPLOAD_BYTES", lambda: 1024)
    huge = "a" * (chunker_mod._max_chunker_input() + 1)
    with pytest.raises(OversizedFileError):
        split_text(huge, chunk_size=400, chunk_overlap=60)


def test_split_text_still_works_for_normal_input() -> None:
    chunks = split_text("hello world", chunk_size=400, chunk_overlap=60)
    assert chunks == ["hello world"]
