from __future__ import annotations

import io
from types import SimpleNamespace

import pytest

from copilot.application.document.parsers import (
    UnsupportedDocumentTypeError,
    extract_document,
    extract_text,
)
from copilot.domain.document.exceptions import DocumentProcessingError


async def test_txt_detects_gb18030_and_cleans_controls() -> None:
    data = "ＡＢＣ\x00\n\n\n中文制度".encode("gb18030")
    assert await extract_text(data, "txt") == "ABC\n\n中文制度"


async def test_txt_strips_utf8_bom() -> None:
    assert await extract_text(b"\xef\xbb\xbfhello", "txt") == "hello"


async def test_markdown_keeps_semantic_blocks_and_removes_noise() -> None:
    data = b"""---
title: internal metadata
---
# Policy

<!-- editor note -->
Read the **official** [guide](https://example.com).

- First item

| Name | Limit |
| --- | --- |
| Hotel | 600 |

```python
print(1)
```
"""
    text = await extract_text(data, "md")
    assert "# Policy" in text
    assert "Read the official guide." in text
    assert "- First item" in text
    assert "[表格]" in text and "Hotel | 600" in text
    assert "[代码块: python]\nprint(1)" in text
    assert "internal metadata" not in text
    assert "editor note" not in text
    assert "https://example.com" not in text


async def test_markdown_produces_heading_paths_and_typed_elements() -> None:
    document = await extract_document(
        "# 制度\n\n## 住宿标准\n\n正文。\n\n| 职级 | 标准 |\n|---|---|\n| P7 | 800 |".encode(),
        "md",
    )
    assert [element.element_type for element in document.elements] == [
        "heading",
        "heading",
        "paragraph",
        "table",
    ]
    assert document.elements[-1].heading_path == ("制度", "住宿标准")
    assert document.elements[-1].element_id == "e000003"


async def test_docx_preserves_body_order_headings_lists_and_tables() -> None:
    from docx import Document

    document = Document()
    document.add_heading("差旅制度", level=1)
    document.add_paragraph("适用于全体员工。")
    document.add_paragraph("提交申请", style="List Bullet")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "城市"
    table.cell(0, 1).text = "限额"
    table.cell(1, 0).text = "上海"
    table.cell(1, 1).text = "600"
    buffer = io.BytesIO()
    document.save(buffer)

    text = await extract_text(buffer.getvalue(), "docx")
    assert text.index("# 差旅制度") < text.index("适用于全体员工")
    assert "- 提交申请" in text
    assert "[表格]\n城市 | 限额\n上海 | 600" in text


async def test_pdf_removes_repeated_margins_page_numbers_and_repairs_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pypdf

    pages = [
        SimpleNamespace(
            extract_text=lambda i=i, **_kwargs: (
                f"企业内部制度\n第{i}章 内容\nThis is an inter-\nnational policy.\nPage {i} / 3"
            )
        )
        for i in range(1, 4)
    ]
    monkeypatch.setattr(pypdf, "PdfReader", lambda _stream: SimpleNamespace(pages=pages))

    text = await extract_text(b"%PDF fake", "pdf")
    assert "企业内部制度" not in text
    assert "Page 1 / 3" not in text
    assert "international policy" in text
    assert "第1章 内容" in text


async def test_valid_pdf_prefers_layout_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    from copilot.application.document import parsers
    from copilot.application.document.structure import DocumentTreeBuilder

    def fake_docling(_data: bytes, _file_type: str):
        builder = DocumentTreeBuilder("pdf", "docling-layout")
        builder.add("heading", "差旅制度", heading_level=1, page_number=1)
        builder.add("table", "城市 | 限额\n上海 | 600", page_number=1)
        return builder.build(metadata={"layout_aware": True})

    monkeypatch.setattr(parsers, "_extract_docling_document", fake_docling)
    document = await extract_document(b"%PDF valid\n%%EOF", "pdf")

    assert document.parser == "docling-layout"
    assert document.metadata["layout_aware"] is True
    assert document.elements[-1].element_type == "table"


async def test_pdf_without_text_requires_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    import pypdf

    page = SimpleNamespace(extract_text=lambda **_kwargs: "")
    monkeypatch.setattr(pypdf, "PdfReader", lambda _stream: SimpleNamespace(pages=[page]))
    with pytest.raises(DocumentProcessingError, match="require OCR"):
        await extract_text(b"%PDF scan", "pdf")


@pytest.mark.parametrize("file_type", ["xlsx", "pptx", "doc", "csv"])
async def test_extract_text_rejects_unsupported_types(file_type: str) -> None:
    with pytest.raises(UnsupportedDocumentTypeError):
        await extract_text(b"data", file_type)
