"""Type-aware, structure-preserving parsing for the ingestion pipeline.

The four supported formats intentionally use different preprocessing:

* TXT: charset detection, Unicode/control-character cleanup, paragraph preservation.
* Markdown: CommonMark tokenization, front-matter/comment removal, semantic blocks.
* DOCX: body-order headings, paragraphs, lists and tables via ``python-docx``.
* PDF: page extraction, repeated margin removal and line de-hyphenation/reflow.

All branches produce a common ordered element tree.  ``extract_text`` remains a
compatibility view, while ingestion uses ``extract_document`` so headings,
tables, lists, captions, pages and source locators survive into chunk metadata.
"""

from __future__ import annotations

import asyncio
import importlib
import io
import math
import re
import unicodedata
from collections import Counter
from typing import Any

from copilot.application.document.structure import (
    DocumentTreeBuilder,
    StructuredDocument,
)
from copilot.domain.document.exceptions import DocumentProcessingError


class UnsupportedDocumentTypeError(ValueError):
    """Raised when no parser is available for a file type."""


async def extract_text(data: bytes, file_type: str) -> str:
    """Compatibility wrapper returning the structured document as plain text."""

    return (await extract_document(data, file_type)).to_text()


async def extract_document(
    data: bytes,
    file_type: str,
    *,
    prefer_pdf_layout: bool = True,
) -> StructuredDocument:
    """Parse supported bytes into an ordered, format-independent element tree."""

    normalized = file_type.lower().lstrip(".")
    if normalized == "txt":
        return _structure_plain_text(_extract_txt_text(data), "txt", "native-text")
    if normalized == "md":
        marked = await asyncio.to_thread(_extract_markdown_text, data)
        return _structure_marked_text(marked, "md", "markdown-it")
    if normalized == "pdf":
        # Do not initialize the layout stack for an obviously incomplete PDF.
        # The native fallback will raise the canonical processing error.
        if prefer_pdf_layout and b"%%EOF" in data[-2048:]:
            try:
                return await asyncio.to_thread(_extract_docling_document, data, "pdf")
            except (ImportError, RuntimeError, ValueError, OSError):
                pass
        return await asyncio.to_thread(_extract_pdf_document, data)
    if normalized == "docx":
        # OOXML already carries reliable heading/list/table semantics.  The
        # native path is faster and more deterministic than visual inference.
        marked = await asyncio.to_thread(_extract_docx_text, data)
        return _structure_marked_text(marked, "docx", "python-docx")
    raise UnsupportedDocumentTypeError(f"Unsupported document type: {file_type}")


def _structure_plain_text(text: str, file_type: str, parser: str) -> StructuredDocument:
    builder = DocumentTreeBuilder(file_type, parser)
    for block in re.split(r"\n\s*\n", text):
        value = block.strip()
        if value:
            builder.add("paragraph", value)
    return builder.build()


def _structure_marked_text(text: str, file_type: str, parser: str) -> StructuredDocument:
    """Convert the deterministic Markdown-like compatibility form to elements."""

    builder = DocumentTreeBuilder(file_type, parser)
    for block in re.split(r"\n\s*\n", text):
        value = block.strip()
        if not value:
            continue
        heading = re.match(r"^(#{1,6})\s+(.+)$", value)
        if heading:
            builder.add("heading", heading.group(2), heading_level=len(heading.group(1)))
        elif value.startswith("[表格]"):
            builder.add("table", value.removeprefix("[表格]").lstrip())
        elif value.startswith("[题注]"):
            builder.add("caption", value.removeprefix("[题注]").lstrip())
        elif value.startswith("[代码块"):
            builder.add("code", value)
        elif value.startswith(("- ", "* ")) or re.match(r"^\d+[.)]\s+", value):
            builder.add("list_item", value)
        elif value.startswith("> "):
            builder.add("quote", value)
        else:
            builder.add("paragraph", value)
    return builder.build()


# ---------------------------------------------------------------------------
# Shared text primitives
# ---------------------------------------------------------------------------


def _decode_text(data: bytes) -> str:
    """Decode text with BOM/UTF-8 fast paths and charset-normalizer fallback."""

    bom_encodings = (
        (b"\xef\xbb\xbf", "utf-8-sig"),
        (b"\xff\xfe", "utf-16-le"),
        (b"\xfe\xff", "utf-16-be"),
    )
    for prefix, encoding in bom_encodings:
        if data.startswith(prefix):
            return data.decode(encoding).lstrip("\ufeff")

    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass

    # The knowledge base is Chinese-first. Short GB18030 text is frequently
    # misclassified as Korean/Big5 by statistical detectors, so try the
    # backwards-compatible national standard before probability-based
    # detection. UTF-8 was already tested above and therefore cannot be hidden
    # by this branch.
    try:
        return data.decode("gb18030")
    except UnicodeDecodeError:
        pass

    try:
        from charset_normalizer import from_bytes

        match = from_bytes(data).best()
        if match is not None:
            return str(match)
    except (ImportError, UnicodeError):
        pass

    for encoding in ("big5", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _clean_common_text(text: str) -> str:
    """Normalize Unicode/newlines while preserving paragraphs and tabs."""

    value = unicodedata.normalize("NFKC", text)
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = value.replace("\ufeff", "").replace("\u200b", "").replace("\xa0", " ")
    value = "".join(char for char in value if char in {"\n", "\t"} or unicodedata.category(char) != "Cc")
    lines = [re.sub(r"[ \t]+$", "", line) for line in value.split("\n")]
    value = "\n".join(lines).strip()
    return re.sub(r"\n{3,}", "\n\n", value)


def _inline_whitespace(text: str) -> str:
    return re.sub(r"[ \t]+", " ", text).strip()


# ---------------------------------------------------------------------------
# TXT
# ---------------------------------------------------------------------------


def _extract_txt_text(data: bytes) -> str:
    """Decode TXT and remove byte/control noise without changing line semantics."""

    return _clean_common_text(_decode_text(data))


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


_FRONT_MATTER_RE = re.compile(
    r"\A(?:---|\+\+\+)\s*\n.*?\n(?:---|\+\+\+)\s*(?:\n|\Z)",
    flags=re.DOTALL,
)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", flags=re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _markdown_inline_text(token: Any) -> str:
    children = token.children or []
    parts: list[str] = []
    for child in children:
        if child.type in {"text", "code_inline"}:
            parts.append(child.content)
        elif child.type in {"softbreak", "hardbreak"}:
            parts.append(" ")
        elif child.type == "image":
            parts.append(child.content)
        elif child.type == "html_inline":
            parts.append(_HTML_TAG_RE.sub(" ", child.content))
    return _inline_whitespace("".join(parts) if children else token.content)


def _extract_markdown_text(data: bytes) -> str:
    """Parse CommonMark and keep headings/lists/tables/code as semantic text."""

    source = _clean_common_text(_decode_text(data))
    source = _FRONT_MATTER_RE.sub("", source, count=1)
    source = _HTML_COMMENT_RE.sub("", source)

    try:
        from markdown_it import MarkdownIt
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("markdown-it-py is required to parse Markdown documents") from exc

    parser = MarkdownIt("commonmark").enable("table")
    tokens = parser.parse(source)
    blocks: list[str] = []
    heading_level = 0
    blockquote_depth = 0
    list_stack: list[dict[str, int | str]] = []
    pending_list_prefix = ""
    table_rows: list[list[str]] = []
    current_table_row: list[str] | None = None

    for token in tokens:
        token_type = token.type
        if token_type == "heading_open":
            heading_level = int(token.tag.removeprefix("h") or "1")
        elif token_type == "heading_close":
            heading_level = 0
        elif token_type == "blockquote_open":
            blockquote_depth += 1
        elif token_type == "blockquote_close":
            blockquote_depth = max(0, blockquote_depth - 1)
        elif token_type in {"bullet_list_open", "ordered_list_open"}:
            start = int(token.attrGet("start") or "1")
            list_stack.append({"kind": "ordered" if token_type.startswith("ordered") else "bullet", "next": start})
        elif token_type in {"bullet_list_close", "ordered_list_close"}:
            if list_stack:
                list_stack.pop()
        elif token_type == "list_item_open" and list_stack:
            frame = list_stack[-1]
            indent = "  " * max(0, len(list_stack) - 1)
            if frame["kind"] == "ordered":
                number = int(frame["next"])
                pending_list_prefix = f"{indent}{number}. "
                frame["next"] = number + 1
            else:
                pending_list_prefix = f"{indent}- "
        elif token_type == "tr_open":
            current_table_row = []
        elif token_type == "tr_close":
            if current_table_row:
                table_rows.append(current_table_row)
            current_table_row = None
        elif token_type == "table_close":
            if table_rows:
                width = max(len(row) for row in table_rows)
                rendered = ["[表格]"]
                rendered.extend(" | ".join(row + [""] * (width - len(row))) for row in table_rows)
                blocks.append("\n".join(rendered))
            table_rows = []
        elif token_type == "inline":
            text = _markdown_inline_text(token)
            if not text:
                continue
            if current_table_row is not None:
                current_table_row.append(text.replace("|", "\\|"))
            elif heading_level:
                blocks.append(f"{'#' * min(6, heading_level)} {text}")
            elif pending_list_prefix:
                blocks.append(f"{pending_list_prefix}{text}")
                pending_list_prefix = ""
            elif blockquote_depth:
                blocks.append(f"{'> ' * blockquote_depth}{text}")
            else:
                blocks.append(text)
        elif token_type in {"fence", "code_block"}:
            language = _inline_whitespace(token.info or "")
            label = f"[代码块: {language}]" if language else "[代码块]"
            code = token.content.rstrip()
            blocks.append(f"{label}\n{code}" if code else label)
        elif token_type == "html_block":
            text = _inline_whitespace(_HTML_TAG_RE.sub(" ", token.content))
            if text:
                blocks.append(text)

    return _clean_common_text("\n\n".join(blocks))


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------


_HEADING_STYLE_RE = re.compile(r"^(?:Heading|标题)\s*([1-6])$", flags=re.IGNORECASE)


def _docx_heading_level(paragraph: Any) -> int | None:
    style_name = str(getattr(getattr(paragraph, "style", None), "name", "") or "")
    if style_name.casefold() == "title" or style_name == "标题":
        return 1
    match = _HEADING_STYLE_RE.match(style_name.strip())
    if match:
        return int(match.group(1))
    paragraph_properties = paragraph._p.pPr
    if paragraph_properties is not None and paragraph_properties.outlineLvl is not None:
        return min(6, int(paragraph_properties.outlineLvl.val) + 1)
    return None


def _docx_list_prefix(paragraph: Any) -> str:
    paragraph_properties = paragraph._p.pPr
    style_name = str(getattr(getattr(paragraph, "style", None), "name", "") or "")
    style_is_list = style_name.casefold().startswith("list ") or "列表" in style_name
    if paragraph_properties is None or paragraph_properties.numPr is None:
        return "- " if style_is_list else ""
    level = paragraph_properties.numPr.ilvl
    indent = int(level.val) if level is not None else 0
    return f"{'  ' * max(0, indent)}- "


def _docx_table_text(table: Any) -> str:
    rows: list[str] = []
    for row in table.rows:
        cells: list[str] = []
        for cell in row.cells:
            value = _inline_whitespace(" / ".join(p.text for p in cell.paragraphs if p.text.strip()))
            cells.append(value.replace("|", "\\|"))
        if any(cells):
            rows.append(" | ".join(cells))
    return "[表格]\n" + "\n".join(rows) if rows else ""


def _extract_docx_text(data: bytes) -> str:
    """Extract DOCX body blocks in reading order, preserving common structure."""

    try:
        from docx import Document
        from docx.oxml.ns import qn
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("python-docx is required to parse DOCX documents") from exc

    document = Document(io.BytesIO(data))
    blocks: list[str] = []
    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            paragraph = Paragraph(child, document)
            text = _inline_whitespace(paragraph.text)
            if not text:
                continue
            heading_level = _docx_heading_level(paragraph)
            if heading_level is not None:
                blocks.append(f"{'#' * heading_level} {text}")
            elif str(getattr(getattr(paragraph, "style", None), "name", "")).casefold() in {
                "caption",
                "题注",
            }:
                blocks.append(f"[题注] {text}")
            else:
                blocks.append(f"{_docx_list_prefix(paragraph)}{text}")
        elif child.tag == qn("w:tbl"):
            table_text = _docx_table_text(Table(child, document))
            if table_text:
                blocks.append(table_text)

    result = _clean_common_text("\n\n".join(blocks))
    if not result:
        raise DocumentProcessingError("DOCX contains no extractable body text")
    return result


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------


_PAGE_NUMBER_RE = re.compile(
    r"^(?:(?:page|第)\s*)?\d+\s*(?:/\s*\d+|页)?$",
    flags=re.IGNORECASE,
)
_PDF_HEADING_RE = re.compile(
    r"^(?:第[一二三四五六七八九十百千万\d]+[章节条部分]|"
    r"[一二三四五六七八九十]+、|\d+(?:\.\d+)*[、.\s])"
)


def _margin_key(line: str) -> str:
    value = unicodedata.normalize("NFKC", line).casefold()
    # Normalize changing page counters, but keep ordinary section numbers.
    # Otherwise first-line headings such as "第1章/第2章" would collapse to
    # one key and be incorrectly classified as a repeated header.
    if re.search(r"\bpage\b|第\s*\d+\s*页|\d+\s*/\s*\d+", value):
        value = re.sub(r"\d+", "#", value)
    return _inline_whitespace(value)


def _repeated_pdf_margins(pages: list[str]) -> set[str]:
    if len(pages) < 3:
        return set()
    counts: Counter[str] = Counter()
    for page in pages:
        lines = [line.strip() for line in page.splitlines() if line.strip()]
        # Restrict the heuristic to the outermost line. Looking at the first/
        # last two lines can erase a legitimate short paragraph repeated on
        # several pages (for example a policy warning at the page bottom).
        edge_lines = lines[:1] + lines[-1:]
        counts.update({_margin_key(line) for line in edge_lines if len(line) <= 160})
    threshold = max(3, math.ceil(len(pages) * 0.6))
    return {key for key, count in counts.items() if key and count >= threshold}


def _cjk_boundary(left: str, right: str) -> bool:
    return bool(left and right and "\u3400" <= left[-1] <= "\u9fff" and "\u3400" <= right[0] <= "\u9fff")


def _reflow_pdf_page(page: str, repeated_margins: set[str]) -> str:
    raw_lines = [line.strip() for line in page.splitlines()]
    lines = [
        line
        for line in raw_lines
        if not line or (_margin_key(line) not in repeated_margins and not _PAGE_NUMBER_RE.fullmatch(line))
    ]
    paragraphs: list[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current.strip():
            paragraphs.append(current.strip())
        current = ""

    for line in lines:
        if not line:
            flush()
            continue
        if not current:
            current = line
            continue
        if current.endswith("-") and re.match(r"^[a-z]", line):
            current = current[:-1] + line
            continue
        if (
            (_PDF_HEADING_RE.match(current) and len(current) <= 80)
            or re.search(r"[。！？!?；;：:]$", current)
            or _PDF_HEADING_RE.match(line)
            or (len(line) <= 48 and line.endswith(("：", ":")))
        ):
            flush()
            current = line
            continue
        separator = "" if _cjk_boundary(current, line) else " "
        current = f"{current}{separator}{line}"
    flush()
    return "\n\n".join(paragraphs)


def _extract_pdf_text(data: bytes) -> str:
    """Compatibility helper for callers that still need flattened PDF text."""

    return _extract_pdf_document(data).to_text()


def _extract_pdf_document(data: bytes) -> StructuredDocument:
    """Fallback native-PDF parser with page-aware deterministic cleanup."""

    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("pypdf is required to parse PDF documents") from exc

    reader = PdfReader(io.BytesIO(data))
    raw_pages: list[str] = []
    for page in reader.pages:
        try:
            text = page.extract_text(extraction_mode="layout") or ""
        except TypeError:  # older pypdf compatibility
            text = page.extract_text() or ""
        raw_pages.append(_clean_common_text(text))

    repeated_margins = _repeated_pdf_margins(raw_pages)
    builder = DocumentTreeBuilder("pdf", "pypdf-layout-fallback")
    for page_number, raw_page in enumerate(raw_pages, start=1):
        cleaned_page = _reflow_pdf_page(raw_page, repeated_margins)
        for block in re.split(r"\n\s*\n", cleaned_page):
            value = block.strip()
            if not value:
                continue
            if _PDF_HEADING_RE.match(value) or (len(value) <= 48 and value.endswith(("：", ":"))):
                builder.add("heading", value, heading_level=1, page_number=page_number)
            else:
                builder.add("paragraph", value, page_number=page_number)
    result = builder.build(metadata={"layout_aware": False, "ocr_used": False})
    if not result.elements:
        raise DocumentProcessingError("PDF contains no extractable text; scanned PDFs require OCR")
    return result


def _extract_docling_document(data: bytes, file_type: str) -> StructuredDocument:
    """Use Docling's layout model and unified document representation.

    Docling is the preferred PDF path because it retains reading order,
    headings, lists, tables, captions, page provenance and OCR output.  Any
    conversion failure is normalized to ``RuntimeError`` so native parsers can
    provide a deterministic fallback for malformed or unusually simple files.
    """

    try:
        base_models = importlib.import_module("docling.datamodel.base_models")
        converter_module = importlib.import_module("docling.document_converter")
        document_stream_type = base_models.DocumentStream
        input_format_type = base_models.InputFormat
        document_converter_type = converter_module.DocumentConverter

        input_format = input_format_type.PDF if file_type == "pdf" else input_format_type.DOCX
        stream = document_stream_type(name=f"document.{file_type}", stream=io.BytesIO(data))
        result = document_converter_type(allowed_formats=[input_format]).convert(stream)
        document = result.document
        builder = DocumentTreeBuilder(file_type, "docling-layout")

        for item, tree_level in document.iterate_items():
            raw_label = getattr(item, "label", "text")
            label = str(getattr(raw_label, "value", raw_label)).casefold()
            if label in {"page_header", "page_footer"}:
                continue

            text = _docling_item_text(item, document)
            if not text:
                continue
            page_number, bbox = _docling_provenance(item)
            metadata = {"docling_label": label, "tree_level": int(tree_level or 0)}

            if label in {"title", "section_header"}:
                builder.add(
                    "title" if label == "title" else "heading",
                    text,
                    heading_level=1 if label == "title" else min(6, max(1, int(tree_level or 1))),
                    page_number=page_number,
                    bbox=bbox,
                    metadata=metadata,
                )
            elif label in {"list_item"}:
                builder.add("list_item", text, page_number=page_number, bbox=bbox, metadata=metadata)
            elif label in {"table"}:
                builder.add("table", text, page_number=page_number, bbox=bbox, metadata=metadata)
            elif label in {"caption"}:
                builder.add("caption", text, page_number=page_number, bbox=bbox, metadata=metadata)
            elif label in {"code"}:
                builder.add("code", text, page_number=page_number, bbox=bbox, metadata=metadata)
            elif label not in {"picture", "formula"}:
                builder.add("paragraph", text, page_number=page_number, bbox=bbox, metadata=metadata)

        parsed = builder.build(metadata={"layout_aware": True, "ocr_capable": True})
        if not parsed.elements:
            raise RuntimeError("Docling produced no searchable document elements")
        return parsed
    except ImportError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Docling conversion failed: {exc}") from exc


def _docling_item_text(item: Any, document: Any) -> str:
    """Serialize one Docling item without depending on private concrete types."""

    label = str(getattr(getattr(item, "label", ""), "value", getattr(item, "label", ""))).casefold()
    if label == "table" and hasattr(item, "export_to_markdown"):
        try:
            return _clean_common_text(str(item.export_to_markdown(doc=document)))
        except (TypeError, ValueError, AttributeError):
            pass
    text = str(getattr(item, "text", "") or "")
    return _clean_common_text(text)


def _docling_provenance(
    item: Any,
) -> tuple[int | None, tuple[float, float, float, float] | None]:
    provenance = list(getattr(item, "prov", None) or [])
    if not provenance:
        return None, None
    first = provenance[0]
    page_number = int(getattr(first, "page_no", 0) or 0) or None
    box = getattr(first, "bbox", None)
    if box is None:
        return page_number, None
    try:
        bbox = tuple(float(getattr(box, key)) for key in ("l", "t", "r", "b"))
    except (TypeError, ValueError, AttributeError):
        return page_number, None
    return page_number, bbox  # type: ignore[return-value]
