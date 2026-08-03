"""RAG Failure Handling Framework - unified degradation chains.

Provides configurable fallback strategies for each stage of the RAG pipeline:
- Rerank degradation: remote -> local -> skip
- LLM degradation: primary -> retry(smaller context) -> preset answer

Retrieval degradation is owned by ``HybridLlamaRetriever.aretrieve`` (dense
Milvus + in-process BM25, RRF-fused, per-leg try/except): a Milvus/embedding
failure degrades to BM25-only, a BM25 failure degrades to dense-only, both
failing returns ``[]``. The legacy ``RetrievalDegradation``/``safe_retrieval``
helpers (which referenced the removed ``es_client``) were dead code and have
been deleted; the active retrieval path does not route through this module.
"""

from __future__ import annotations

import asyncio
import logging

from copilot.infrastructure.monitoring.metrics import degradation_events_total

logger = logging.getLogger(__name__)


class RerankDegradation:
    """Handles rerank failures with cascading fallbacks."""

    @staticmethod
    async def rerank_with_fallback(
        query: str, documents: list[dict], top_k: int = 20
    ) -> list[dict]:
        """Rerank with fallback chain: remote -> local -> preserve RRF order."""
        if not documents:
            return []
        from copilot.infrastructure.langchain.reranker import rerank_documents

        # ``rerank_documents`` owns the three-level chain. Keeping it in one
        # place prevents a fallback invocation from accidentally re-selecting
        # the same failed remote provider.
        return await rerank_documents(query, documents, top_k=top_k)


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

        from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm

        for attempt in range(max_retries + 1):
            try:
                llm = get_chat_llm(temperature=0.2, streaming=True)
                response = await asyncio.wait_for(
                    llm.ainvoke(messages),
                    timeout=30.0,
                )
                return extract_text(response)
            except TimeoutError:
                logger.warning("LLM timeout (attempt %d/%d)", attempt + 1, max_retries + 1)
                degradation_events_total.labels(component="llm_timeout").inc()
            except Exception as e:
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


async def safe_rerank(
    query: str, documents: list[dict], top_k: int = 20
) -> list[dict]:
    """Safe rerank with degradation built in."""
    return await RerankDegradation.rerank_with_fallback(query, documents, top_k)


async def safe_generate(messages: list, max_retries: int = 2) -> str:
    """Safe generation with degradation built in."""
    return await LLMDegradation.generate_with_fallback(messages, max_retries=max_retries)
