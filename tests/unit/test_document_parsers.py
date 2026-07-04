from __future__ import annotations

import pytest

from copilot.application.document.parsers import UnsupportedDocumentTypeError, extract_text


async def test_extract_text_utf8() -> None:
    assert await extract_text("你好".encode("utf-8"), "txt") == "你好"


async def test_extract_text_markdown() -> None:
    assert await extract_text(b"# Title", "md") == "# Title"


async def test_extract_text_unsupported() -> None:
    with pytest.raises(UnsupportedDocumentTypeError):
        await extract_text(b"data", "csv")
