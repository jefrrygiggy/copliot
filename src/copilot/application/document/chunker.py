"""Text chunking utilities for document ingestion."""

from __future__ import annotations


def split_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 120) -> list[str]:
    """Split text into paragraph-aware overlapping chunks.

    This lightweight splitter avoids pulling another framework into the ingestion
    consumer while keeping enough overlap for RAG context continuity.
    """

    cleaned = _normalize_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    current = ""
    for paragraph in _paragraphs(cleaned):
        if len(paragraph) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.extend(_split_long_paragraph(paragraph, chunk_size, chunk_overlap))
            continue

        separator = "\n\n" if current else ""
        candidate = f"{current}{separator}{paragraph}"
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current.strip())
            current = _overlap_prefix(current, chunk_overlap)
        current = f"{current}\n\n{paragraph}".strip() if current else paragraph

    if current:
        chunks.append(current.strip())
    return [chunk for chunk in chunks if chunk]


def _normalize_text(text: str) -> str:
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(lines).strip()


def _paragraphs(text: str) -> list[str]:
    raw_parts = text.split("\n\n")
    parts = [part.strip() for part in raw_parts if part.strip()]
    if len(parts) == 1:
        parts = [line.strip() for line in text.split("\n") if line.strip()]
    return parts


def _split_long_paragraph(paragraph: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - chunk_overlap)
    while start < len(paragraph):
        chunk = paragraph[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


def _overlap_prefix(text: str, chunk_overlap: int) -> str:
    if chunk_overlap <= 0:
        return ""
    suffix = text[-chunk_overlap:].strip()
    return suffix
