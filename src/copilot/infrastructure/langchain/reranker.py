"""Reranker — remote HTTP service first, local model / score-sort as fallback.

When ``settings.RERANK_SERVICE_URL`` is set, reranking is delegated to a remote
BGE cross-encoder service. On any failure it falls back to the local model,
and ultimately to sorting by the original retrieval score.
"""

import time

from copilot.config import settings
from copilot.infrastructure.monitoring.metrics import rerank_latency_seconds

_reranker = None


def get_reranker():
    """Lazy-load BGE reranker model (local fallback only)."""
    global _reranker
    if _reranker is None:
        from langchain_community.cross_encoders import HuggingFaceCrossEncoder
        from langchain.retrievers.document_compressors import CrossEncoderReranker

        cross_encoder = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-large")
        _reranker = CrossEncoderReranker(model=cross_encoder, top_n=20)
    return _reranker


def _score_sort(documents: list[dict], top_k: int) -> list[dict]:
    return sorted(documents, key=lambda d: d.get("score", 0), reverse=True)[:top_k]


async def _rerank_remote(query: str, documents: list[dict], top_k: int) -> list[dict]:
    import httpx

    base_url = settings.RERANK_SERVICE_URL.rstrip("/")
    contents = [d.get("content", "") for d in documents]
    # trust_env=False: bypass system HTTP_PROXY (raw server IP, not proxied).
    async with httpx.AsyncClient(base_url=base_url, timeout=30.0, trust_env=False) as client:
        resp = await client.post("/rerank", json={"query": query, "documents": contents, "top_n": top_k})
        resp.raise_for_status()
        scored = resp.json()["scores"]
    return [
        {
            "id": documents[item["index"]].get("id", ""),
            "content": documents[item["index"]].get("content", ""),
            "source": documents[item["index"]].get("source", ""),
            "score": item["score"],
        }
        for item in scored
    ]


async def _rerank_local(query: str, documents: list[dict], top_k: int) -> list[dict]:
    from langchain_core.documents import Document as LCDocument

    lc_docs = [
        LCDocument(
            page_content=d.get("content", ""),
            metadata={"id": d.get("id", ""), "source": d.get("source", ""), "score": d.get("score", 0)},
        )
        for d in documents
    ]
    reranker = get_reranker()
    reranked = await reranker.acompress_documents(lc_docs, query)
    return [
        {
            "id": doc.metadata.get("id", ""),
            "content": doc.page_content,
            "source": doc.metadata.get("source", ""),
            "score": doc.metadata.get("score", 0),
        }
        for doc in reranked[:top_k]
    ]


async def rerank_documents(query: str, documents: list[dict], top_k: int = 20) -> list[dict]:
    """Rerank documents using BGE reranker.

    Each document should be a dict with at least a "content" field.
    Tries remote service -> local model -> score sort.
    """
    if not documents:
        return []

    start_time = time.monotonic()
    try:
        if settings.RERANK_SERVICE_URL:
            result = await _rerank_remote(query, documents, top_k)
        else:
            result = await _rerank_local(query, documents, top_k)
        rerank_latency_seconds.observe(time.monotonic() - start_time)
        return result
    except Exception:
        # Ultimate fallback: return top-k by original retrieval score.
        rerank_latency_seconds.observe(time.monotonic() - start_time)
        return _score_sort(documents, top_k)
