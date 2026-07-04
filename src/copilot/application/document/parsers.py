"""Document text extraction utilities."""

from __future__ import annotations

import io


class UnsupportedDocumentTypeError(ValueError):
    """Raised when no parser is available for a file type."""


async def extract_text(data: bytes, file_type: str) -> str:
    """Extract plain text from document bytes.

    The parser intentionally keeps dependencies local to each branch so the app
    can still start when optional parsers are not installed. Consumers surface a
    clear failure status if a parser dependency is missing.
    """

    normalized = file_type.lower().lstrip(".")
    if normalized in {"txt", "md"}:
        return _decode_text(data)
    if normalized == "pdf":
        return _extract_pdf_text(data)
    if normalized == "docx":
        return _extract_docx_text(data)
    if normalized == "xlsx":
        return _extract_xlsx_text(data)
    if normalized == "pptx":
        return _extract_pptx_text(data)
    raise UnsupportedDocumentTypeError(f"Unsupported document type: {file_type}")


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def _extract_pdf_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("pypdf is required to parse PDF documents") from exc

    reader = PdfReader(io.BytesIO(data))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(page.strip() for page in pages if page.strip())


def _extract_docx_text(data: bytes) -> str:
    try:
        from docx import Document
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("python-docx is required to parse DOCX documents") from exc

    document = Document(io.BytesIO(data))
    paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs]
    return "\n\n".join(paragraph for paragraph in paragraphs if paragraph)


def _extract_xlsx_text(data: bytes) -> str:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError("openpyxl is required to parse XLSX documents") from exc

    wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    parts: list[str] = []
    for sheet in wb.sheetnames:
        ws = wb[sheet]
        rows = []
        for row in ws.iter_rows(values_only=True):
            cells = [str(c) for c in row if c is not None]
            if cells:
                rows.append("\t".join(cells))
        if rows:
            parts.append(f"[{sheet}]\n" + "\n".join(rows))
    wb.close()
    return "\n\n".join(parts)


def _extract_pptx_text(data: bytes) -> str:
    try:
        from pptx import Presentation
    except ImportError as exc:
        raise RuntimeError("python-pptx is required to parse PPTX documents") from exc

    prs = Presentation(io.BytesIO(data))
    parts: list[str] = []
    for i, slide in enumerate(prs.slides, 1):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    text = paragraph.text.strip()
                    if text:
                        texts.append(text)
        if texts:
            parts.append(f"[Slide {i}]\n" + "\n".join(texts))
    return "\n\n".join(parts)
