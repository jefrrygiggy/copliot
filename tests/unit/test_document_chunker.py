from __future__ import annotations

from copilot.application.document.chunker import split_text


def test_split_text_short_text() -> None:
    assert split_text("hello") == ["hello"]


def test_split_text_paragraph_overlap() -> None:
    text = "\n\n".join([f"paragraph {i} " + "x" * 80 for i in range(6)])
    chunks = split_text(text, chunk_size=180, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(chunk) <= 220 for chunk in chunks)
    assert "paragraph 0" in chunks[0]


def test_split_text_long_paragraph() -> None:
    chunks = split_text("x" * 450, chunk_size=100, chunk_overlap=10)
    assert len(chunks) == 5
    assert all(chunk for chunk in chunks)
