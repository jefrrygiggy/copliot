"""RAG Experiment — compare retrieval strategies on the same question."""

from __future__ import annotations

import time
from typing import Any

from copilot.infrastructure.elasticsearch.client import es_client
from copilot.infrastructure.langchain.embeddings import aembed_query
from copilot.infrastructure.langchain.reranker import rerank_documents
from copilot.infrastructure.milvus.client import milvus_client


async def run_experiment(
    question: str,
    user_id: str,
    top_k: int = 20,
    accessible_doc_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Run 4 retrieval strategies on the same question and return comparison."""

    # Get query embedding once
    query_vector = await aembed_query(question)

    # Get raw results from both engines
    vector_results: list[dict] = []
    text_results: list[dict] = []

    if query_vector:
        try:
            vector_results = await milvus_client.search(
                query_vector=query_vector, top_k=top_k,
                user_id=user_id, document_ids=accessible_doc_ids,
            )
        except Exception:
            pass

    try:
        text_results = await es_client.search(
            query=question, top_k=top_k,
            user_id=user_id, document_ids=accessible_doc_ids,
        )
    except Exception:
        pass

    # Merge & deduplicate
    seen: set[str] = set()
    merged: list[dict] = []
    for doc in vector_results + text_results:
        did = doc.get("id", "")
        if did and did not in seen:
            seen.add(did)
            merged.append(doc)

    # Strategy 1: Pure Vector
    t0 = time.monotonic()
    pv_docs = vector_results[:top_k]
    pv_latency = round((time.monotonic() - t0) * 1000, 2)

    # Strategy 2: BM25 Only
    t0 = time.monotonic()
    bm_docs = text_results[:top_k]
    bm_latency = round((time.monotonic() - t0) * 1000, 2)

    # Strategy 3: Hybrid (no rerank)
    t0 = time.monotonic()
    hy_docs = merged[:top_k]
    hy_latency = round((time.monotonic() - t0) * 1000, 2)

    # Strategy 4: Hybrid + Rerank
    t0 = time.monotonic()
    if merged:
        try:
            hr_docs = await rerank_documents(question, merged, top_k=top_k)
        except Exception:
            hr_docs = merged[:top_k]
    else:
        hr_docs = []
    hr_latency = round((time.monotonic() - t0) * 1000, 2)

    def _summarize(docs: list[dict]) -> list[dict]:
        return [
            {"id": d.get("id", ""), "score": round(d.get("score", 0.0), 4), "content": d.get("content", "")[:150]}
            for d in docs[:5]
        ]

    return {
        "question": question,
        "strategies": [
            {"name": "pure_vector", "latency_ms": pv_latency, "hit_count": len(pv_docs), "top_score": round(pv_docs[0]["score"], 4) if pv_docs else 0.0, "docs": _summarize(pv_docs)},
            {"name": "bm25_only", "latency_ms": bm_latency, "hit_count": len(bm_docs), "top_score": round(bm_docs[0]["score"], 4) if bm_docs else 0.0, "docs": _summarize(bm_docs)},
            {"name": "hybrid", "latency_ms": hy_latency, "hit_count": len(hy_docs), "top_score": round(hy_docs[0]["score"], 4) if hy_docs else 0.0, "docs": _summarize(hy_docs)},
            {"name": "hybrid_rerank", "latency_ms": hr_latency, "hit_count": len(hr_docs), "top_score": round(hr_docs[0]["score"], 4) if hr_docs else 0.0, "docs": _summarize(hr_docs)},
        ],
    }
