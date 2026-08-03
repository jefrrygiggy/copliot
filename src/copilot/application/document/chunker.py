"""Text chunking utilities for document ingestion."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from copilot.application.document.validation import (
    MAX_UPLOAD_BYTES,
    OversizedFileError,
)


def _max_chunker_input() -> int:
    """Upper bound on text fed to ``split_text``.

    Chunking runs in-process and builds several derived structures (paragraph
    list, overlap windows). A pathologically large input can exhaust memory
    before any vector work starts. We cap the input at the resolved upload
    limit times the documented uncompressed factor so a document that passes
    upload validation can still be chunked, while a maliciously huge blob
    fed directly to the chunker (bypassing the upload path) is rejected.
    """
    return MAX_UPLOAD_BYTES() * 10


def split_text(text: str, chunk_size: int = 400, chunk_overlap: int = 60) -> list[str]:
    """Split text into paragraph-aware overlapping chunks.

    This lightweight splitter avoids pulling another framework into the ingestion
    consumer while keeping enough overlap for RAG context continuity.

    Defaults (400/60) are tuned for Chinese text - Chinese characters are denser
    than Latin tokens, so a 1000-char chunk bundles multiple topics and dilutes
    vector recall. ~400 chars keeps a chunk to one policy section.

    The input is bounded: if ``text`` exceeds the configured limit (resolved
    upload limit x uncompressed factor, same cap used by the zip-bomb guard),
    ``OversizedFileError`` is raised before any chunking work runs. Archive/zip
    inputs must be validated upstream via ``validation.validate_zip_archive``;
    ``split_text`` only ever receives extracted text.
    """
    if text is not None and len(text) > _max_chunker_input():
        raise OversizedFileError(
            f"Chunker input length {len(text)} exceeds limit {_max_chunker_input()}",
            declared_size=len(text),
            limit=_max_chunker_input(),
        )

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


@dataclass(frozen=True, slots=True)
class ChunkSpec:
    """Framework-free chunk plan consumed by the async parse pipeline."""

    text: str
    chunk_type: str
    parent_group: int | None
    strategy: str
    metadata: dict[str, str | int | float] = field(default_factory=dict)


def build_chunk_specs(
    text: str,
    *,
    strategy: str = "parent_child_semantic",
    parent_size: int = 1200,
    child_size: int = 400,
    child_overlap: int = 60,
    semantic_threshold: float = 0.12,
    semantic_min_size: int = 240,
) -> list[ChunkSpec]:
    """Plan fixed, semantic, parent-child, or combined hierarchical chunks.

    Semantic boundaries are detected with heading cues and adjacent-paragraph
    character-bigram similarity. This deliberately avoids an embedding/LLM
    call during parsing, so ingestion remains deterministic and inexpensive.
    Parent text is stored in MySQL but only child specs are embedded.
    """
    normalized = _normalize_text(text)
    if not normalized:
        return []
    if len(normalized) > _max_chunker_input():
        raise OversizedFileError(
            f"Chunker input length {len(normalized)} exceeds limit {_max_chunker_input()}",
            declared_size=len(normalized),
            limit=_max_chunker_input(),
        )
    if strategy == "fixed_window":
        return [
            ChunkSpec(chunk, "child", None, strategy, {"ordinal": index})
            for index, chunk in enumerate(split_text(normalized, child_size, child_overlap))
        ]
    if strategy not in {"semantic", "parent_child", "parent_child_semantic"}:
        raise ValueError(f"Unknown chunking strategy: {strategy}")

    if "semantic" in strategy:
        parents = _semantic_groups(
            normalized,
            max_size=parent_size,
            min_size=semantic_min_size,
            threshold=semantic_threshold,
        )
    else:
        parents = [(chunk, _section_title(chunk)) for chunk in split_text(normalized, parent_size, 0)]

    specs: list[ChunkSpec] = []
    hierarchical = strategy.startswith("parent_child")
    for group_index, (parent_text, title) in enumerate(parents):
        common_metadata: dict[str, str | int | float] = {
            "section_title": title,
            "parent_ordinal": group_index,
        }
        if hierarchical:
            specs.append(
                ChunkSpec(parent_text, "parent", group_index, strategy, common_metadata)
            )
        children = split_text(parent_text, child_size, child_overlap)
        for child_ordinal, child in enumerate(children):
            specs.append(
                ChunkSpec(
                    child,
                    "child",
                    group_index if hierarchical else None,
                    strategy,
                    {**common_metadata, "child_ordinal": child_ordinal},
                )
            )
    return specs


_HEADING_RE = re.compile(
    r"^(?:#{1,6}\s+|第[一二三四五六七八九十百千万\d]+[章节条部分]|[一二三四五六七八九十]+、|\d+(?:\.\d+)*[、.\s])"
)


def _semantic_groups(
    text: str, *, max_size: int, min_size: int, threshold: float
) -> list[tuple[str, str]]:
    paragraphs = _paragraphs(text)
    groups: list[tuple[str, str]] = []
    current: list[str] = []
    current_length = 0
    title = ""

    def flush() -> None:
        nonlocal current, current_length, title
        if current:
            value = "\n\n".join(current).strip()
            groups.append((value, title or _section_title(value)))
        current, current_length, title = [], 0, ""

    for paragraph in paragraphs:
        if len(paragraph) > max_size:
            flush()
            for part in _split_long_paragraph(paragraph, max_size, 0):
                groups.append((part, _section_title(part)))
            continue
        heading = _is_heading(paragraph)
        projected = current_length + (2 if current else 0) + len(paragraph)
        similarity = _semantic_similarity(current[-1], paragraph) if current else 1.0
        semantic_boundary = (
            bool(current)
            and current_length >= min_size
            and len(paragraph) >= 24
            and similarity < threshold
        )
        if current and (heading or projected > max_size or semantic_boundary):
            flush()
        if heading and not title:
            title = paragraph.strip().lstrip("#").strip()[:120]
        current.append(paragraph)
        current_length += (2 if current_length else 0) + len(paragraph)
    flush()
    return groups


def _is_heading(text: str) -> bool:
    stripped = text.strip()
    return bool(_HEADING_RE.match(stripped)) or (
        len(stripped) <= 40
        and "\n" not in stripped
        and stripped.endswith(("：", ":"))
    )


def _section_title(text: str) -> str:
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    return first.lstrip("#").strip()[:120] if _is_heading(first) else ""


def _semantic_similarity(left: str, right: str) -> float:
    left_terms = _character_terms(left)
    right_terms = _character_terms(right)
    if not left_terms or not right_terms:
        return 0.0
    return len(left_terms & right_terms) / len(left_terms | right_terms)


def _character_terms(text: str) -> set[str]:
    compact = re.sub(r"\s+", "", text.lower())
    return {compact[index : index + 2] for index in range(max(0, len(compact) - 1))}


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
