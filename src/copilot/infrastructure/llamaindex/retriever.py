"""HybridLlamaRetriever — LlamaIndex CustomRetriever.

Wraps the project's existing Milvus vector search and Elasticsearch BM25
full-text search into a single LlamaIndex ``BaseRetriever``. Results from
both sources are merged using Reciprocal Rank Fusion (RRF) and returned as
``NodeWithScore`` objects.
"""

from __future__ import annotations

import logging
from typing import Any

from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from copilot.infrastructure.elasticsearch.client import es_client
from copilot.infrastructure.langchain.embeddings import aembed_query
from copilot.infrastructure.milvus.client import milvus_client
from copilot.infrastructure.monitoring.metrics import degradation_events_total

logger = logging.getLogger(__name__)


def _rrf_merge(
    list_a: list[dict],
    list_b: list[dict],
    k: int = 60,
) -> list[dict]:
    """Reciprocal Rank Fusion.

    For each document, its RRF score is:
        score = Σ 1 / (k + rank_in_list)
    Documents appearing in both lists get a higher combined score.
    """
    scores: dict[str, float] = {}
    doc_map: dict[str, dict] = {}

    for rank, doc in enumerate(list_a, start=1):
        doc_id = doc["id"]
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        doc_map[doc_id] = doc

    for rank, doc in enumerate(list_b, start=1):
        doc_id = doc["id"]
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        doc_map[doc_id] = doc

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    results: list[dict] = []
    for doc_id, rrf_score in ranked:
        d = dict(doc_map[doc_id])
        d["rrf_score"] = rrf_score
        results.append(d)
    return results


class HybridLlamaRetriever(BaseRetriever):
    """Custom LlamaIndex Retriever combining Milvus + Elasticsearch.

    Parameters
    ----------
    similarity_top_k : int
        Number of results to fetch from each source before merging.
    user_id : str
        Optional user ID for ACL-filtered retrieval.
    """

    similarity_top_k: int = 20
    user_id: str = ""

    def __init__(self, similarity_top_k: int = 20, user_id: str = "") -> None:
        self.similarity_top_k = similarity_top_k
        self.user_id = user_id
        super().__init__()  # BaseRetriever doesn't accept similarity_top_k

    async def _aretrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        return await self._areretrieve_impl(query_bundle)

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        # Sync version - run async in event loop (for compatibility)
        import asyncio

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # Use ThreadPoolExecutor to run async from sync context
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(asyncio.run, self._areretrieve_impl(query_bundle))
                return future.result(timeout=60)
        else:
            return asyncio.run(self._areretrieve_impl(query_bundle))

    async def _areretrieve_impl(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        query_text = query_bundle.query_str
        top_k = self.similarity_top_k

        # 1. Build ACL filter for this user
        accessible_document_ids: list[str] | None = None
        if self.user_id:
            try:
                from copilot.application.document.acl_service import ACLService
                from copilot.infrastructure.database.connection import async_session_factory

                async with async_session_factory() as session:
                    acl_filter = await ACLService(session).build_filter(self.user_id)
                    if not acl_filter.is_admin:
                        accessible_document_ids = acl_filter.accessible_document_ids
            except Exception as e:
                logger.warning("ACL filter unavailable in LlamaIndex retriever: %s", e)
                accessible_document_ids = None

        # 2. Embed query for vector search
        try:
            query_vector = await aembed_query(query_text)
        except Exception as e:
            logger.warning("Embedding unavailable in LlamaIndex retriever: %s", e)
            degradation_events_total.labels(component="embedding").inc()
            query_vector = []

        # 3. Milvus vector search
        vector_results: list[dict] = []
        if query_vector:
            try:
                vector_results = await milvus_client.search(
                    query_vector=query_vector,
                    top_k=top_k,
                    user_id=self.user_id,
                    document_ids=accessible_document_ids,
                )
            except Exception as e:
                logger.warning("Milvus unavailable in LlamaIndex retriever, ES-only mode: %s", e)
                degradation_events_total.labels(component="milvus").inc()

        # 4. Elasticsearch BM25 search
        text_results: list[dict] = []
        try:
            text_results = await es_client.search(
                query=query_text,
                top_k=top_k,
                user_id=self.user_id,
                document_ids=accessible_document_ids,
            )
        except Exception as e:
            logger.warning("ES unavailable in LlamaIndex retriever, Milvus-only mode: %s", e)
            degradation_events_total.labels(component="elasticsearch").inc()

        # 5. RRF merge
        merged = _rrf_merge(vector_results, text_results)

        # 6. Convert to LlamaIndex NodeWithScore
        nodes: list[NodeWithScore] = []
        for doc in merged:
            node = TextNode(
                id_=doc["id"],
                text=doc["content"],
                metadata={
                    "source": doc.get("source", ""),
                    "document_id": doc.get("document_id", doc.get("source", "")),
                    "vector_score": doc.get("score", 0.0),
                    "rrf_score": doc.get("rrf_score", 0.0),
                    "department_ids": doc.get("department_ids", []),
                    "role_ids": doc.get("role_ids", []),
                    "title": doc.get("title", ""),
                    "filename": doc.get("filename", ""),
                },
            )
            nodes.append(
                NodeWithScore(
                    node=node,
                    score=doc.get("rrf_score", doc.get("score", 0.0)),
                )
            )
        return nodes
