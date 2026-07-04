"""Retrieval node — Hybrid Search (Milvus + Elasticsearch) → Merge → Rerank."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from copilot.infrastructure.elasticsearch.client import es_client
from copilot.infrastructure.langchain.embeddings import aembed_query
from copilot.infrastructure.langchain.reranker import rerank_documents
from copilot.infrastructure.milvus.client import milvus_client
from copilot.rag.acl import filter_by_acl
from copilot.rag.security import detect_injection
from copilot.infrastructure.monitoring.metrics import (
    degradation_events_total,
    retrieval_hits_total,
)

logger = logging.getLogger(__name__)


class RetrievalNode:
    """Performs hybrid search: vector + full-text, then reranks results."""

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        question = state.get("rewritten_question") or state.get("question", "")
        user_id = state.get("user_id", "")

        # Security: detect prompt injection
        is_injection, _ = detect_injection(question)
        if is_injection:
            return {
                **state,
                "retrieved_docs": [],
                "metadata": {
                    **state.get("metadata", {}),
                    "security_flag": "injection_detected",
                },
            }

        if not question:
            return {**state, "retrieved_docs": []}

        accessible_document_ids: list[str] | None = None
        if user_id:
            try:
                from copilot.application.document.acl_service import ACLService
                from copilot.infrastructure.database.connection import async_session_factory

                async with async_session_factory() as session:
                    acl_filter = await ACLService(session).build_filter(user_id)
                    if not acl_filter.is_admin:
                        accessible_document_ids = acl_filter.accessible_document_ids
            except Exception as e:
                logger.warning("ACL filter unavailable, proceeding without filter: %s", e)
                accessible_document_ids = None

        # 1. Check for expanded queries (multi-query retrieval)
        expanded_queries = state.get("expanded_queries", [])
        if expanded_queries and len(expanded_queries) > 1:
            # Parallel retrieval for each expanded query
            tasks = [
                self._retrieve_single(eq, user_id, accessible_document_ids)
                for eq in expanded_queries
            ]
            all_results = await asyncio.gather(*tasks, return_exceptions=True)

            # Merge all results
            vector_results: list[dict] = []
            text_results: list[dict] = []
            for r in all_results:
                if isinstance(r, tuple):
                    vector_results.extend(r[0])
                    text_results.extend(r[1])
        else:
            # Single-query path
            try:
                query_vector = await aembed_query(question)
            except Exception as e:
                logger.warning("Embedding service unavailable: %s", e)
                degradation_events_total.labels(component="embedding").inc()
                query_vector = []

            # 2. Milvus vector search (Top 20)
            vector_results: list[dict] = []
            if query_vector:
                try:
                    vector_results = await milvus_client.search(
                        query_vector=query_vector,
                        top_k=20,
                        user_id=user_id,
                        document_ids=accessible_document_ids,
                    )
                except Exception as e:
                    logger.warning("Milvus unavailable, falling back to ES-only: %s", e)
                    degradation_events_total.labels(component="milvus").inc()

            # 3. Elasticsearch full-text search (Top 20)
            text_results: list[dict] = []
            try:
                text_results = await es_client.search(
                    query=question,
                    top_k=20,
                    user_id=user_id,
                    document_ids=accessible_document_ids,
                )
            except Exception as e:
                logger.warning("Elasticsearch unavailable, falling back to Milvus-only: %s", e)
                degradation_events_total.labels(component="elasticsearch").inc()

        # 4. Merge and deduplicate
        all_docs = self._merge_results(vector_results, text_results)

        # Record retrieval hit metrics
        retrieval_hits_total.labels(source="milvus").observe(len(vector_results))
        retrieval_hits_total.labels(source="elasticsearch").observe(len(text_results))
        retrieval_hits_total.labels(source="merged").observe(len(all_docs))

        # 5. Rerank
        if all_docs:
            try:
                reranked = await rerank_documents(question, all_docs, top_k=20)
            except Exception as e:
                logger.warning("Reranker unavailable, using unranked results: %s", e)
                degradation_events_total.labels(component="reranker").inc()
                reranked = all_docs[:20]
        else:
            reranked = []

        # Stage 2: Post-rerank ACL double-check (zero-trust)
        # Re-verify each chunk effective ACL
        try:
            from copilot.application.document.acl_service import ACLService as _ACLService
            from copilot.infrastructure.database.connection import async_session_factory
            async with async_session_factory() as acl_session:
                acl_svc = _ACLService(acl_session)
                acl_f = await acl_svc.build_filter(user_id)
                if not acl_f.is_admin and accessible_document_ids is not None:
                    reranked, denied = filter_by_acl(
                        reranked, user_id, acl_f.department_id, acl_f.role_ids, accessible_document_ids
                    )
                    if denied:
                        logger.debug("Stage 2 ACL denied %d chunks after rerank", len(denied))
        except Exception as e:
            logger.warning("Stage 2 ACL check failed, keeping results: %s", e)

        # Stage 3 ACL is enforced in answer_generation.py before LLM call

        return {**state, "retrieved_docs": reranked}

    def _merge_results(self, vector_results: list[dict], text_results: list[dict]) -> list[dict]:
        seen: set = set()
        merged: list[dict] = []
        for doc in vector_results + text_results:
            doc_id = doc.get("id", "")
            if doc_id and doc_id not in seen:
                seen.add(doc_id)
                merged.append(doc)
        return merged

    async def _retrieve_single(
        self,
        query: str,
        user_id: str,
        accessible_document_ids: list[str] | None,
    ) -> tuple[list[dict], list[dict]]:
        """Retrieve for a single query. Returns (vector_results, text_results)."""
        query_vector = await aembed_query(query)
        vector_results: list[dict] = []
        text_results: list[dict] = []

        if query_vector:
            try:
                vector_results = await milvus_client.search(
                    query_vector=query_vector,
                    top_k=20,
                    user_id=user_id,
                    document_ids=accessible_document_ids,
                )
            except Exception:
                pass

        try:
            text_results = await es_client.search(
                query=query,
                top_k=20,
                user_id=user_id,
                document_ids=accessible_document_ids,
            )
        except Exception:
            pass

        return vector_results, text_results
