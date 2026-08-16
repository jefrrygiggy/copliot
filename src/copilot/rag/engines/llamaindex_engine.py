"""LlamaIndex RAGEngine — wraps LlamaIndex QueryEngine."""

from __future__ import annotations

import contextlib
import time
from collections.abc import AsyncIterator
from typing import Any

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
        strategy_name: str | None = None,
        *,
        tenant_id: str = "default",
        acl_fingerprint: str = "default",
        corpus_version: str | None = None,
        security_context_snapshot: dict[str, Any] | None = None,
        latency_budget: str = "normal",
    ) -> RAGResult:
        from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm
        from copilot.infrastructure.llamaindex.query_engine import build_query_engine
        from copilot.rag.orchestrator import orchestrator

        strategy = orchestrator.select_strategy(
            question,
            latency_budget=latency_budget,
            strategy_name=strategy_name,
        )
        del security_context_snapshot, corpus_version

        trace = RAGTraceCollector(user_id=user_id, session_id=session_id, question=question, engine="llamaindex")
        start_time = time.monotonic()
        answer_text = ""
        sources: list[dict] = []
        try:
            with trace.step(
                "build_query_engine",
                {
                    "similarity_top_k": strategy.top_k_retrieval,
                    "rerank_top_n": strategy.top_k_rerank,
                },
            ) as step:
                engine = build_query_engine(
                    similarity_top_k=strategy.top_k_retrieval,
                    rerank_top_n=strategy.top_k_rerank,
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
                sources.append(
                    {
                        "id": node.node.id_,
                        "content": node.node.get_content(),
                        "source": node.node.metadata.get("source", ""),
                        "score": node.score or 0.0,
                        "document_id": node.node.metadata.get("document_id", ""),
                        "title": node.node.metadata.get("title", ""),
                        "filename": node.node.metadata.get("filename", ""),
                        "parent_chunk_id": node.node.metadata.get("parent_chunk_id", ""),
                        "chunk_type": node.node.metadata.get("chunk_type", "child"),
                        "chunk_strategy": node.node.metadata.get("chunk_strategy", "fixed_window"),
                        "section_title": node.node.metadata.get("section_title", ""),
                        "heading_path": node.node.metadata.get("heading_path", []) or [],
                        "element_ids": node.node.metadata.get("element_ids", []) or [],
                        "element_types": node.node.metadata.get("element_types", []) or [],
                        "page_start": node.node.metadata.get("page_start"),
                        "page_end": node.node.metadata.get("page_end"),
                        "token_count": node.node.metadata.get("token_count", 0),
                        "parser": node.node.metadata.get("parser", ""),
                    }
                )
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
            "rag_strategy": strategy.name,
            "tenant_id": tenant_id,
            "acl_fingerprint": acl_fingerprint,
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
        strategy_name: str | None = None,
        *,
        tenant_id: str = "default",
        acl_fingerprint: str = "default",
        corpus_version: str | None = None,
        security_context_snapshot: dict[str, Any] | None = None,
        latency_budget: str = "normal",
    ) -> AsyncIterator[RAGStreamEvent]:
        from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm
        from copilot.infrastructure.llamaindex.query_engine import build_query_engine
        from copilot.rag.orchestrator import orchestrator

        strategy = orchestrator.select_strategy(
            question,
            latency_budget=latency_budget,
            strategy_name=strategy_name,
        )
        del security_context_snapshot, corpus_version
        trace = RAGTraceCollector(
            user_id=user_id,
            session_id=session_id,
            question=question,
            engine="llamaindex",
        )
        started_at = time.monotonic()
        yield RAGStreamEvent(type="step", data={"name": "retrieval", "status": "running"})
        stream: AsyncIterator[Any] | None = None
        answer_parts: list[str] = []
        sources: list[dict[str, Any]] = []
        completed = False
        try:
            with trace.step(
                "build_query_engine",
                {
                    "similarity_top_k": strategy.top_k_retrieval,
                    "rerank_top_n": strategy.top_k_rerank,
                    "streaming": True,
                },
            ):
                engine = build_query_engine(
                    similarity_top_k=strategy.top_k_retrieval,
                    rerank_top_n=strategy.top_k_rerank,
                    user_id=user_id,
                    streaming=True,
                )

            response = await engine.aquery(question)
            source_nodes = getattr(response, "source_nodes", None) or []
            for node in source_nodes[:8]:
                sources.append(
                    {
                        "id": node.node.id_,
                        "content": node.node.get_content(),
                        "source": node.node.metadata.get("source", ""),
                        "score": node.score or 0.0,
                        "document_id": node.node.metadata.get("document_id", ""),
                        "title": node.node.metadata.get("title", ""),
                        "filename": node.node.metadata.get("filename", ""),
                        "parent_chunk_id": node.node.metadata.get("parent_chunk_id", ""),
                        "chunk_type": node.node.metadata.get("chunk_type", "child"),
                        "chunk_strategy": node.node.metadata.get("chunk_strategy", "fixed_window"),
                        "section_title": node.node.metadata.get("section_title", ""),
                        "heading_path": node.node.metadata.get("heading_path", []) or [],
                        "element_ids": node.node.metadata.get("element_ids", []) or [],
                        "element_types": node.node.metadata.get("element_types", []) or [],
                        "page_start": node.node.metadata.get("page_start"),
                        "page_end": node.node.metadata.get("page_end"),
                        "token_count": node.node.metadata.get("token_count", 0),
                        "parser": node.node.metadata.get("parser", ""),
                    }
                )

            yield RAGStreamEvent(
                type="step",
                data={"name": "generation", "status": "running", "trace_id": trace.trace_id},
            )
            response_stream = getattr(response, "async_response_gen", None)
            if callable(response_stream):
                stream = response_stream()
                async for chunk in stream:
                    text = extract_text(chunk)
                    if text:
                        answer_parts.append(text)
                        yield RAGStreamEvent(type="token", data={"content": text})
            else:
                # A custom LlamaIndex adapter may not expose streaming. This is
                # a compatibility path, not artificial fixed-size chunking.
                text = str(response) or ""
                if text.strip() and text.strip().lower() not in {"empty response", "none"}:
                    answer_parts.append(text)
                    yield RAGStreamEvent(type="token", data={"content": text})

            if not "".join(answer_parts).strip():
                # Preserve true streaming even when retrieval synthesis is empty.
                llm = get_chat_llm(streaming=True)
                async for chunk in llm.astream(question):
                    text = extract_text(chunk)
                    if text:
                        answer_parts.append(text)
                        yield RAGStreamEvent(type="token", data={"content": text})

            faithfulness = 1.0 if sources else 0.5
            if sources:
                yield RAGStreamEvent(type="citations", data={"sources": sources})
            yield RAGStreamEvent(
                type="done",
                data={
                    "trace_id": trace.trace_id,
                    "engine": "llamaindex",
                    "faithfulness": faithfulness,
                    "sources": sources,
                    "tenant_id": tenant_id,
                    "acl_fingerprint": acl_fingerprint,
                },
            )
            completed = True
        finally:
            if stream is not None:
                with contextlib.suppress(Exception):
                    await stream.aclose()
            trace.finish()
            if completed:
                rag_latency_seconds.labels(engine="llamaindex").observe(time.monotonic() - started_at)
                rag_queries_total.labels(engine="llamaindex", intent="knowledge", status="success").inc()
