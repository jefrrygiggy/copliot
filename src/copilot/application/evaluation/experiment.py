"""RAG Experiment — compare retrieval strategies on the same question."""

from __future__ import annotations

import contextlib
import time
from typing import Any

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
        with contextlib.suppress(Exception):
            vector_results = await milvus_client.search(
                query_vector=query_vector, top_k=top_k,
                user_id=user_id, document_ids=accessible_doc_ids,
            )

    # Lexical leg: Elasticsearch (BM25-scored inverted index, query-time
    # ACL filtering). Replaced the in-process rank_bm25 fit (2026-08-28).
    try:
        from copilot.infrastructure.elasticsearch.retrieval import (
            es_lexical_aretrieve,
        )

        lexical_nodes = await es_lexical_aretrieve(question, top_k, accessible_doc_ids)
        text_results = [
            {
                "id": n.node.id_,
                "content": n.node.get_content(),
                "score": float(n.score or 0.0),
                "source": n.node.ref_doc_id or "",
                "document_id": n.node.ref_doc_id or "",
            }
            for n in lexical_nodes
        ]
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

    def _strategy(name: str, latency: float, docs: list[dict]) -> dict:
        return {
            "name": name,
            "latency_ms": latency,
            "hit_count": len(docs),
            "top_score": round(docs[0]["score"], 4) if docs else 0.0,
            "docs": _summarize(docs),
        }

    return {
        "question": question,
        "strategies": [
            _strategy("pure_vector", pv_latency, pv_docs),
            _strategy("bm25_only", bm_latency, bm_docs),
            _strategy("hybrid", hy_latency, hy_docs),
            _strategy("hybrid_rerank", hr_latency, hr_docs),
        ],
    }
