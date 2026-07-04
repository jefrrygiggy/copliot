"""RAG Failure Handling Framework — unified degradation chains.

Provides configurable fallback strategies for each stage of the RAG pipeline:
- Retrieval degradation: Milvus+ES → Milvus-only → ES-only → LLM-only
- Rerank degradation: remote → local → skip
- LLM degradation: primary → retry(smaller context) → preset answer
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from copilot.config import settings
from copilot.infrastructure.monitoring.metrics import degradation_events_total

logger = logging.getLogger(__name__)


class RetrievalDegradation:
    """Handles retrieval failures with cascading fallbacks."""

    @staticmethod
    async def retrieve_with_fallback(
        question: str,
        query_vector: list[float],
        user_id: str,
        document_ids: list[str] | None,
    ) -> tuple[list[dict], list[dict]]:
        """Retrieve with graceful degradation.

        Returns (vector_results, text_results). Each may be empty if that
        subsystem failed. If both fail, returns ([], []).
        """
        from copilot.infrastructure.elasticsearch.client import es_client
        from copilot.infrastructure.milvus.client import milvus_client

        vector_results: list[dict] = []
        text_results: list[dict] = []
        milvus_ok = False
        es_ok = False
        timeout = getattr(settings, "RETRIEVAL_TIMEOUT_SECONDS", 10.0)

        # Try Milvus
        if query_vector:
            try:
                vector_results = await asyncio.wait_for(
                    milvus_client.search(
                        query_vector=query_vector, top_k=20,
                        user_id=user_id, document_ids=document_ids,
                    ),
                    timeout=timeout,
                )
                milvus_ok = True
            except asyncio.TimeoutError:
                logger.warning("Milvus timeout after %.1fs", timeout)
                degradation_events_total.labels(component="milvus_timeout").inc()
            except Exception as e:
                logger.warning("Milvus failed: %s", e)
                degradation_events_total.labels(component="milvus_error").inc()

        # Try Elasticsearch
        try:
            text_results = await asyncio.wait_for(
                es_client.search(
                    query=question, top_k=20,
                    user_id=user_id, document_ids=document_ids,
                ),
                timeout=timeout,
            )
            es_ok = True
        except asyncio.TimeoutError:
            logger.warning("ES timeout after %.1fs", timeout)
            degradation_events_total.labels(component="elasticsearch_timeout").inc()
        except Exception as e:
            logger.warning("ES failed: %s", e)
            degradation_events_total.labels(component="elasticsearch_error").inc()

        # If both failed, record full degradation
        if not milvus_ok and not es_ok:
            logger.error("All retrieval backends failed for: %s", question[:50])
            degradation_events_total.labels(component="all_retrieval_failed").inc()

        return vector_results, text_results


class RerankDegradation:
    """Handles rerank failures with cascading fallbacks."""

    @staticmethod
    async def rerank_with_fallback(
        query: str, documents: list[dict], top_k: int = 20
    ) -> list[dict]:
        """Rerank with fallback chain: remote → local → score-sort."""
        if not documents:
            return []

        timeout = getattr(settings, "RERANK_TIMEOUT_SECONDS", 5.0)

        # Try remote with timeout
        if settings.RERANK_SERVICE_URL:
            try:
                from copilot.infrastructure.langchain.reranker import rerank_documents

                return await asyncio.wait_for(
                    rerank_documents(query, documents, top_k=top_k),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                logger.warning("Rerank remote timeout, trying local")
                degradation_events_total.labels(component="rerank_timeout").inc()
            except Exception as e:
                logger.warning("Rerank remote failed: %s", e)
                degradation_events_total.labels(component="rerank_error").inc()

        # Try local model (also with timeout as safeguard)
        try:
            from copilot.infrastructure.langchain.reranker import rerank_documents

            return await asyncio.wait_for(
                rerank_documents(query, documents, top_k=top_k),
                timeout=timeout * 2,
            )
        except Exception as e:
            logger.warning("Rerank local failed, skipping rerank: %s", e)
            degradation_events_total.labels(component="rerank_skipped").inc()
            return sorted(documents, key=lambda d: d.get("score", 0), reverse=True)[
                :top_k
            ]


class LLMDegradation:
    """Handles LLM failures with cascading fallbacks."""

    @staticmethod
    async def generate_with_fallback(
        messages: list,
        max_retries: int = 2,
        context_trim_ratio: float = 0.5,
    ) -> str:
        """Generate answer with fallback chain.

        1. Try primary model
        2. On failure, retry with smaller context (trim messages)
        3. On still failing, return preset fallback answer
        """
        from langchain_core.messages import HumanMessage, SystemMessage

        from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm

        last_error = None
        for attempt in range(max_retries + 1):
            try:
                llm = get_chat_llm(temperature=0.2)
                response = await asyncio.wait_for(
                    llm.ainvoke(messages),
                    timeout=30.0,
                )
                return extract_text(response)
            except asyncio.TimeoutError:
                last_error = "timeout"
                logger.warning("LLM timeout (attempt %d/%d)", attempt + 1, max_retries + 1)
                degradation_events_total.labels(component="llm_timeout").inc()
            except Exception as e:
                last_error = str(e)
                logger.warning(
                    "LLM error (attempt %d/%d): %s", attempt + 1, max_retries + 1, e
                )
                degradation_events_total.labels(component="llm_error").inc()

            # Trim context for retry (keep system message, half of content)
            if attempt < max_retries and len(messages) > 2:
                trim_point = len(messages) // 2
                messages = messages[:trim_point] + messages[-1:]

        return "抱歉，服务暂时不可用。请稍后再试或联系管理员。"


# --- Convenience functions ---


async def safe_retrieval(
    question: str,
    query_vector: list[float],
    user_id: str,
    document_ids: list[str] | None,
) -> tuple[list[dict], list[dict]]:
    """Safe retrieval with degradation built in."""
    return await RetrievalDegradation.retrieve_with_fallback(
        question, query_vector, user_id, document_ids
    )


async def safe_rerank(
    query: str, documents: list[dict], top_k: int = 20
) -> list[dict]:
    """Safe rerank with degradation built in."""
    return await RerankDegradation.rerank_with_fallback(query, documents, top_k)


async def safe_generate(messages: list, max_retries: int = 2) -> str:
    """Safe generation with degradation built in."""
    return await LLMDegradation.generate_with_fallback(messages, max_retries=max_retries)
