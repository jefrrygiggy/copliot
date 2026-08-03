"""Context Builder — optimizes retrieval results for LLM generation.

Strategies:
- Preserve the authoritative reranker/RRF order
- Dynamic context packing to stay within token budget
- Citation mapping for source attribution
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_MAX_TOKENS = 3000
DEFAULT_TOP_N = 8


@dataclass
class Citation:
    index: int
    chunk_id: str
    source: str
    doc_id: str
    score: float


@dataclass
class PackedContext:
    text: str
    citations: list[Citation]
    total_tokens: int
    dropped_count: int = 0


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~1 token per Chinese char, ~3 chars per English token."""
    chinese_chars = sum(1 for c in text if '一' <= c <= '鿿')
    other_chars = len(text) - chinese_chars
    return chinese_chars + other_chars // 3


def pack_context(
    docs: list[dict],
    question: str = "",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    top_n: int = DEFAULT_TOP_N,
) -> PackedContext:
    """Pack retrieved docs into an optimized context string.

    1. Preserve the retrieval/rerank order
    2. Fill context until budget is reached
    3. Generate citations [1] [2] ...
    """
    if not docs:
        return PackedContext(text="", citations=[], total_tokens=0)
    del question  # Kept in the public signature for caller compatibility.

    # Retrieval already performs stable chunk-id deduplication and enforces a
    # per-document diversity cap. A second embedding/MMR pass here duplicated
    # work and could reorder the cross-encoder's authoritative ranking.
    selected = docs[:top_n]

    # Pack until budget.
    parts: list[str] = []
    citations: list[Citation] = []
    current_tokens = 0
    dropped = 0

    for doc in selected:
        content = doc.get("content", "").strip()
        if not content:
            continue
        doc_tokens = _estimate_tokens(content)
        if current_tokens + doc_tokens > max_tokens and parts:
            dropped += 1
            continue
        citation_index = len(citations) + 1
        parts.append(f"[{citation_index}] {content}")
        current_tokens += doc_tokens
        citations.append(
            Citation(
                index=citation_index,
                chunk_id=doc.get("id", ""),
                source=doc.get("source", ""),
                doc_id=doc.get("document_id", doc.get("source", "")),
                score=round(doc.get("score", 0), 4),
            )
        )

    text = "\n\n".join(parts)
    return PackedContext(
        text=text, citations=citations, total_tokens=current_tokens, dropped_count=dropped
    )
