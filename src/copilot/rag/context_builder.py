"""Context Builder — optimizes retrieval results for LLM generation.

Strategies:
- MMR (Maximal Marginal Relevance) dedup to remove redundant chunks
- Dynamic context packing to stay within token budget
- Citation mapping for source attribution
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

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


def _jaccard_sim(a: str, b: str) -> float:
    """Character-level Jaccard similarity for dedup."""
    set_a = set(a)
    set_b = set(b)
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union else 0.0


def _dedup_by_content(docs: list[dict], top_n: int) -> list[dict]:
    """Simple dedup: remove chunks that are >80% similar to already-selected."""
    selected: list[dict] = []
    for doc in docs:
        if len(selected) >= top_n:
            break
        content = doc.get("content", "")
        is_dup = False
        for sel in selected:
            sel_content = sel.get("content", "")
            if _jaccard_sim(content, sel_content) > 0.8:
                is_dup = True
                break
        if not is_dup:
            selected.append(doc)
    return selected if selected else docs[:top_n]


def mmr_dedup(
    docs: list[dict],
    query: str = "",
    top_n: int = DEFAULT_TOP_N,
    lambda_param: float = 0.7,
) -> list[dict]:
    """Maximal Marginal Relevance dedup.

    Balances relevance (score) with diversity (penalizes content similarity).
    Uses simple embedding cosine similarity when available, falls back to
    content-based Jaccard dedup on any failure.
    """
    if not docs or len(docs) <= top_n:
        return docs[:top_n] if docs else []

    # Try embedding-based MMR
    try:
        from copilot.infrastructure.langchain.embeddings import get_embedding_model
        model = get_embedding_model()
        contents = [d.get("content", "")[:500] for d in docs]
        embeddings = model.embed_documents(contents)

        selected: list[int] = []
        remaining = list(range(len(docs)))

        # First: pick highest-scored doc
        first = max(remaining, key=lambda i: docs[i].get("score", 0))
        selected.append(first)
        remaining.remove(first)

        while len(selected) < top_n and remaining:
            best_score = -float("inf")
            best_idx = remaining[0]

            for idx in remaining:
                relevance = docs[idx].get("score", 0)
                # Max cosine similarity to already-selected
                max_sim = max(
                    _cosine_sim(embeddings[idx], embeddings[s]) for s in selected
                )
                mmr = lambda_param * relevance - (1 - lambda_param) * max_sim
                if mmr > best_score:
                    best_score = mmr
                    best_idx = idx

            selected.append(best_idx)
            remaining.remove(best_idx)

        return [docs[i] for i in selected]
    except Exception:
        # Fallback: content-based dedup + score sort
        return _dedup_by_content(docs, top_n)


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def pack_context(
    docs: list[dict],
    question: str = "",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    top_n: int = DEFAULT_TOP_N,
) -> PackedContext:
    """Pack retrieved docs into an optimized context string.

    1. Apply MMR dedup
    2. Sort by relevance score
    3. Fill context until budget reached
    4. Generate citations [1] [2] ...
    """
    if not docs:
        return PackedContext(text="", citations=[], total_tokens=0)

    # Step 1: MMR dedup
    deduped = mmr_dedup(docs, question, top_n)

    # Step 2: Sort by score (highest first)
    deduped.sort(key=lambda d: d.get("score", 0), reverse=True)

    # Step 3: Pack until budget
    parts: list[str] = []
    citations: list[Citation] = []
    current_tokens = 0
    dropped = 0

    for i, doc in enumerate(deduped, 1):
        content = doc.get("content", "").strip()
        if not content:
            continue
        doc_tokens = _estimate_tokens(content)
        if current_tokens + doc_tokens > max_tokens and parts:
            dropped += 1
            continue
        parts.append(f"[{i}] {content}")
        current_tokens += doc_tokens
        citations.append(
            Citation(
                index=i,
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
