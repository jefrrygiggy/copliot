"""LlamaIndex RAGEngine — wraps LlamaIndex QueryEngine."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator

from copilot.infrastructure.monitoring.metrics import rag_latency_seconds, rag_queries_total
from copilot.rag.engines.base import RAGResult, RAGStreamEvent
from copilot.rag.tracing import RAGTraceCollector


class LlamaIndexRAGEngine:
    """RAG engine backed by LlamaIndex QueryEngine.

    Uses HybridLlamaRetriever (Milvus + ES + RRF) + BGERerankPostprocessor
    + COMPACT ResponseSynthesizer.
    """

    async def query(
        self,
        question: str,
        user_id: str,
        session_id: str,
    ) -> RAGResult:
        from copilot.infrastructure.llamaindex.query_engine import build_query_engine
        from copilot.infrastructure.langchain.llm import get_chat_llm, extract_text

        trace = RAGTraceCollector(user_id=user_id, session_id=session_id, question=question, engine="llamaindex")
        start_time = time.monotonic()
        answer_text = ""
        sources: list[dict] = []
        try:
            with trace.step("build_query_engine", {"similarity_top_k": 20, "rerank_top_n": 8}) as step:
                engine = build_query_engine(
                    similarity_top_k=20,
                    rerank_top_n=8,
                    user_id=user_id,
                )
                step.output = {"engine": "RetrieverQueryEngine"}

            with trace.step("query", {"question": question}) as step:
                response = await engine.aquery(question)
                source_nodes = response.source_nodes or []
                step.output = {"source_node_count": len(source_nodes)}
                answer_text = str(response) or ""

                # If RAG returns empty or useless response, fallback to direct LLM
                if not answer_text.strip() or answer_text.strip().lower() in ("empty response", "none", ""):
                    with trace.step("fallback_llm", {}) as fb_step:
                        llm = get_chat_llm()
                        fb_response = await llm.ainvoke(question)
                        answer_text = extract_text(fb_response)
                        fb_step.output = {"fallback": True, "length": len(answer_text)}

            # Build sources
            for node in (response.source_nodes or [])[:8]:
                sources.append({
                    "id": node.node.id_,
                    "content": node.node.get_content()[:200],
                    "source": node.node.metadata.get("source", ""),
                    "score": node.score or 0.0,
                    "document_id": node.node.metadata.get("document_id", ""),
                    "title": node.node.metadata.get("title", ""),
                    "filename": node.node.metadata.get("filename", ""),
                })
        finally:
            trace.finish()

        elapsed = time.monotonic() - start_time
        rag_latency_seconds.labels(engine="llamaindex").observe(elapsed)
        rag_queries_total.labels(engine="llamaindex", intent="knowledge", status="success").inc()

        faithfulness = 1.0 if sources else 0.5
        metadata = {
            "engine": "llamaindex",
            "node_count": len(sources),
            "response_mode": "compact",
            "fallback_used": not bool(answer_text) or answer_text == "Empty Response",
        }

        return RAGResult(
            answer=answer_text,
            sources=sources,
            faithfulness_score=faithfulness,
            metadata=metadata,
            engine="llamaindex",
            trace_id=trace.trace_id,
        )

    async def stream_query(
        self,
        question: str,
        user_id: str,
        session_id: str,
    ) -> AsyncIterator[RAGStreamEvent]:
        yield RAGStreamEvent(type="step", data={"name": "retrieval", "status": "running"})
        result = await self.query(question=question, user_id=user_id, session_id=session_id)
        yield RAGStreamEvent(
            type="step",
            data={"name": "generation", "status": "running", "trace_id": result.trace_id},
        )
        chunk_size = 10
        for i in range(0, len(result.answer), chunk_size):
            yield RAGStreamEvent(type="token", data={"content": result.answer[i : i + chunk_size]})
        if result.sources:
            yield RAGStreamEvent(type="citations", data={"sources": result.sources})
        yield RAGStreamEvent(
            type="done",
            data={"trace_id": result.trace_id, "engine": result.engine, "faithfulness": result.faithfulness_score},
        )
