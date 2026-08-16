"""Text chunking utilities for document ingestion."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from copilot.application.document.structure import DocumentElement, StructuredDocument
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
    metadata: dict[str, Any] = field(default_factory=dict)


def build_chunk_specs(
    text: str | StructuredDocument,
    *,
    strategy: str = "parent_child_semantic",
    parent_size: int = 1200,
    child_size: int = 400,
    child_overlap: int = 60,
    semantic_threshold: float = 0.12,
    semantic_min_size: int = 240,
    hard_max_tokens: int = 480,
    tokenizer_name: str | None = None,
) -> list[ChunkSpec]:
    """Plan fixed, semantic, parent-child, or combined hierarchical chunks.

    Semantic boundaries are detected with heading cues and adjacent-paragraph
    character-bigram similarity. This deliberately avoids an embedding/LLM
    call during parsing, so ingestion remains deterministic and inexpensive.
    Parent text is stored in MySQL but only child specs are embedded.
    """
    if isinstance(text, StructuredDocument):
        if strategy != "heading_aware_parent_child":
            # Structured parsing is useful for every strategy, but the legacy
            # modes intentionally retain their old serialized behaviour for
            # reproducible baselines.
            text = text.to_text()
        else:
            return _build_heading_aware_specs(
                text,
                parent_max_tokens=parent_size,
                child_target_tokens=child_size,
                child_hard_tokens=hard_max_tokens,
                overlap_tokens=child_overlap,
                tokenizer_name=tokenizer_name,
            )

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


@dataclass(frozen=True, slots=True)
class _ElementUnit:
    text: str
    element_ids: tuple[str, ...]
    element_types: tuple[str, ...]
    heading_path: tuple[str, ...]
    page_start: int | None
    page_end: int | None
    is_table: bool = False


def _build_heading_aware_specs(
    document: StructuredDocument,
    *,
    parent_max_tokens: int,
    child_target_tokens: int,
    child_hard_tokens: int,
    overlap_tokens: int,
    tokenizer_name: str | None,
) -> list[ChunkSpec]:
    """Combine whole elements under heading boundaries and token limits."""

    if child_target_tokens <= 0 or child_hard_tokens < child_target_tokens:
        raise ValueError("Token limits must satisfy 0 < child_target_tokens <= child_hard_tokens")
    if overlap_tokens < 0 or overlap_tokens >= child_hard_tokens:
        raise ValueError("overlap_tokens must satisfy 0 <= overlap_tokens < child_hard_tokens")
    if parent_max_tokens < child_hard_tokens:
        raise ValueError("parent_size must be at least child_hard_tokens")

    count = _token_counter(tokenizer_name)
    content_elements = [
        element
        for element in document.elements
        if element.element_type not in {"title", "heading"} and element.text.strip()
    ]
    units: list[_ElementUnit] = []
    index = 0
    while index < len(content_elements):
        element = content_elements[index]
        if element.element_type == "caption" and index + 1 < len(content_elements):
            following = content_elements[index + 1]
            if following.element_type == "table" and following.heading_path == element.heading_path:
                units.extend(
                    _units_for_element(
                        following,
                        count=count,
                        hard_tokens=child_hard_tokens,
                        overlap_tokens=overlap_tokens,
                        caption=element,
                    )
                )
                index += 2
                continue
        units.extend(
            _units_for_element(
                element,
                count=count,
                hard_tokens=child_hard_tokens,
                overlap_tokens=overlap_tokens,
            )
        )
        index += 1

    # A parent never crosses a heading path and is split only when its token
    # budget is exhausted. Child chunks are independently packed inside it.
    parent_groups: list[list[_ElementUnit]] = []
    current_parent: list[_ElementUnit] = []
    for unit in units:
        projected = _render_units([*current_parent, unit])
        if current_parent and (
            unit.heading_path != current_parent[-1].heading_path
            or count(projected) > parent_max_tokens
        ):
            parent_groups.append(current_parent)
            current_parent = []
        current_parent.append(unit)
    if current_parent:
        parent_groups.append(current_parent)

    specs: list[ChunkSpec] = []
    for parent_ordinal, parent_units in enumerate(parent_groups):
        parent_text = _render_units(parent_units)
        parent_metadata = _unit_metadata(parent_units)
        parent_metadata.update(
            {
                "parent_ordinal": parent_ordinal,
                "token_count": count(parent_text),
                "parser": document.parser,
                "file_type": document.file_type,
            }
        )
        specs.append(
            ChunkSpec(
                parent_text,
                "parent",
                parent_ordinal,
                "heading_aware_parent_child",
                parent_metadata,
            )
        )

        child_groups: list[list[_ElementUnit]] = []
        current_child: list[_ElementUnit] = []
        for unit in parent_units:
            projected = _render_units([*current_child, unit])
            should_isolate = unit.is_table
            if current_child and (should_isolate or count(projected) > child_target_tokens):
                child_groups.append(current_child)
                current_child = []
            current_child.append(unit)
            if should_isolate or count(_render_units(current_child)) >= child_target_tokens:
                child_groups.append(current_child)
                current_child = []
        if current_child:
            child_groups.append(current_child)

        for child_ordinal, child_units in enumerate(child_groups):
            child_text = _render_units(child_units)
            # Every atomic oversized element was already split. This assertion
            # fails closed if a future element serializer violates the model
            # input limit instead of silently truncating the embedding.
            token_count = count(child_text)
            if token_count > child_hard_tokens:
                raise ValueError(
                    f"Chunk token count {token_count} exceeds hard limit {child_hard_tokens}"
                )
            metadata = _unit_metadata(child_units)
            metadata.update(
                {
                    "parent_ordinal": parent_ordinal,
                    "child_ordinal": child_ordinal,
                    "token_count": token_count,
                    "parser": document.parser,
                    "file_type": document.file_type,
                }
            )
            specs.append(
                ChunkSpec(
                    child_text,
                    "child",
                    parent_ordinal,
                    "heading_aware_parent_child",
                    metadata,
                )
            )
    return specs


def _units_for_element(
    element: DocumentElement,
    *,
    count: Any,
    hard_tokens: int,
    overlap_tokens: int,
    caption: DocumentElement | None = None,
) -> list[_ElementUnit]:
    prefix = f"{caption.text}\n" if caption is not None else ""
    text = f"{prefix}{element.text}".strip()
    element_ids = ((caption.element_id,) if caption is not None else ()) + (element.element_id,)
    element_types = ((caption.element_type,) if caption is not None else ()) + (element.element_type,)
    page_values = [page for page in (getattr(caption, "page_number", None), element.page_number) if page]

    available_tokens = max(1, hard_tokens - count(_heading_prefix(element.heading_path)))
    if element.element_type == "table":
        pieces = _split_table(text, available_tokens, count)
    elif count(_with_heading(element.heading_path, text)) > hard_tokens:
        pieces = _split_oversized_text(
            text,
            hard_tokens=available_tokens,
            overlap_tokens=overlap_tokens,
            count=count,
        )
    else:
        pieces = [text]

    return [
        _ElementUnit(
            text=piece,
            element_ids=element_ids,
            element_types=element_types,
            heading_path=element.heading_path,
            page_start=min(page_values) if page_values else None,
            page_end=max(page_values) if page_values else None,
            is_table=element.element_type == "table",
        )
        for piece in pieces
    ]


def _split_table(text: str, hard_tokens: int, count: Any) -> list[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if count(text) <= hard_tokens:
        return [text]
    caption_lines: list[str] = []
    while lines and "|" not in lines[0]:
        caption_lines.append(lines.pop(0))
    if not lines:
        return _split_oversized_text(text, hard_tokens, 0, count)
    header = lines[0]
    prefix = "\n".join([*caption_lines, header]).strip()
    # A pathological header can consume the entire budget. In that case
    # repeating it is impossible without violating the embedding limit, so
    # use bounded plain-text windows instead of silently truncating.
    if count(prefix) >= hard_tokens:
        return _split_oversized_text(text, hard_tokens, 0, count)

    chunks: list[str] = []
    current = prefix
    for row in lines[1:]:
        row_budget = hard_tokens - count(prefix)
        row_parts = (
            [row]
            if count(f"{prefix}\n{row}") <= hard_tokens
            else _split_oversized_text(row, row_budget, 0, count)
        )
        for row_part in row_parts:
            candidate = f"{current}\n{row_part}"
            if current != prefix and count(candidate) > hard_tokens:
                chunks.append(current)
                current = f"{prefix}\n{row_part}"
            else:
                current = candidate
    if current != prefix:
        chunks.append(current)
    return chunks or _split_oversized_text(text, hard_tokens, 0, count)


def _split_oversized_text(
    text: str,
    hard_tokens: int,
    overlap_tokens: int,
    count: Any,
) -> list[str]:
    sentences = [part.strip() for part in re.split(r"(?<=[。！？!?；;])\s*", text) if part.strip()]
    if not sentences:
        sentences = [text]
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        if count(sentence) > hard_tokens:
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(_hard_token_windows(sentence, hard_tokens, overlap_tokens, count))
            continue
        candidate = f"{current}{sentence}" if current else sentence
        if current and count(candidate) > hard_tokens:
            pieces.append(current)
            overlap = _token_suffix(current, overlap_tokens, count)
            current = f"{overlap}{sentence}"
            if count(current) > hard_tokens:
                pieces.extend(_hard_token_windows(current, hard_tokens, overlap_tokens, count))
                current = ""
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def _hard_token_windows(text: str, hard_tokens: int, overlap_tokens: int, count: Any) -> list[str]:
    pieces: list[str] = []
    remaining = text
    while remaining:
        end = _max_prefix_chars(remaining, hard_tokens, count)
        piece = remaining[:end].strip()
        if not piece:
            break
        pieces.append(piece)
        if end >= len(remaining):
            break
        overlap = _token_suffix(piece, overlap_tokens, count)
        remaining = f"{overlap}{remaining[end:]}".strip()
    return pieces


def _max_prefix_chars(text: str, token_limit: int, count: Any) -> int:
    low, high, best = 1, len(text), 1
    while low <= high:
        middle = (low + high) // 2
        if count(text[:middle]) <= token_limit:
            best = middle
            low = middle + 1
        else:
            high = middle - 1
    return best


def _token_suffix(text: str, token_limit: int, count: Any) -> str:
    if token_limit <= 0:
        return ""
    low, high, best = 0, len(text), len(text)
    while low <= high:
        middle = (low + high) // 2
        if count(text[middle:]) <= token_limit:
            best = middle
            high = middle - 1
        else:
            low = middle + 1
    return text[best:].strip()


def _render_units(units: list[_ElementUnit]) -> str:
    if not units:
        return ""
    body = "\n\n".join(unit.text for unit in units)
    return _with_heading(units[0].heading_path, body)


def _heading_prefix(path: tuple[str, ...]) -> str:
    return " > ".join(value for value in path if value).strip()


def _with_heading(path: tuple[str, ...], text: str) -> str:
    prefix = _heading_prefix(path)
    return f"{prefix}\n\n{text}" if prefix else text


def _unit_metadata(units: list[_ElementUnit]) -> dict[str, Any]:
    pages = [page for unit in units for page in (unit.page_start, unit.page_end) if page]
    element_ids = list(dict.fromkeys(value for unit in units for value in unit.element_ids))
    element_types = list(dict.fromkeys(value for unit in units for value in unit.element_types))
    heading_path = list(units[0].heading_path) if units else []
    return {
        "section_title": heading_path[-1] if heading_path else "",
        "heading_path": heading_path,
        "element_ids": element_ids,
        "element_types": element_types,
        "page_start": min(pages) if pages else None,
        "page_end": max(pages) if pages else None,
    }


@lru_cache(maxsize=4)
def _load_tokenizer(name: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


def _token_counter(tokenizer_name: str | None) -> Any:
    tokenizer: Any | None = None
    if tokenizer_name:
        try:
            tokenizer = _load_tokenizer(tokenizer_name)
        except Exception:  # noqa: BLE001 - deterministic conservative fallback
            tokenizer = None

    def count(text: str) -> int:
        if tokenizer is not None:
            return len(tokenizer.encode(text, add_special_tokens=False))
        # Conservative BERT-like fallback: each CJK character/punctuation is a
        # token and Latin words count as at least one. It never depends on an
        # LLM and keeps parsing available when the tokenizer registry is down.
        return len(re.findall(r"[\u3400-\u9fff]|[A-Za-z0-9_]+|[^\s]", text))

    return count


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
