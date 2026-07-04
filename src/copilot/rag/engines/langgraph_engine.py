"""LangGraph RAGEngine — wraps the existing LangGraph StateGraph."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator

from copilot.infrastructure.monitoring.metrics import rag_latency_seconds, rag_queries_total
from copilot.rag.cache import get_cached_result, record_cache_hit, record_cache_miss, set_cached_result
from copilot.rag.engines.base import RAGResult, RAGStreamEvent
from copilot.rag.token_counter import count_tokens
from copilot.rag.tracing import RAGTraceCollector


class LangGraphRAGEngine:
    """Adapter that invokes the existing LangGraph rag_graph."""

    async def query(
        self,
        question: str,
        user_id: str,
        session_id: str,
    ) -> RAGResult:
        from copilot.rag.graph import rag_graph, rag_checkpointer

        trace = RAGTraceCollector(user_id=user_id, session_id=session_id, question=question, engine="langgraph")

        # Check cache first
        cached = await get_cached_result(question)
        if cached:
            await record_cache_hit()
            return RAGResult(
                answer=cached.get("answer", ""),
                sources=cached.get("sources", []),
                faithfulness_score=cached.get("faithfulness_score", 0.0),
                metadata={**(cached.get("metadata", {})), "cache_hit": True},
                engine="langgraph",
                trace_id="cache",
            )
        await record_cache_miss()

        initial_state = {
            "user_id": user_id,
            "session_id": session_id,
            "question": question,
            "rewritten_question": "",
            "intent": "",
            "retrieved_docs": [],
            "graded_docs": [],
            "answer": "",
            "faithfulness_score": 0.0,
            "retry_count": 0,
            "metadata": {"trace_id": trace.trace_id},
        }

        # Build config for checkpointer (thread_id enables state persistence)
        config = {"configurable": {"thread_id": session_id}} if rag_checkpointer else {}

        start_time = time.monotonic()
        status = "success"
        intent = "knowledge"
        try:
            with trace.step("langgraph", {"question": question}) as step:
                result = await rag_graph.ainvoke(initial_state, config=config)
                intent = result.get("intent", "knowledge")
                step.output = {
                    "intent": intent,
                    "retrieved_docs": len(result.get("retrieved_docs", [])),
                    "graded_docs": len(result.get("graded_docs", [])),
                    "faithfulness_score": result.get("faithfulness_score", 0.0),
                }
        except Exception:
            status = "error"
            raise
        finally:
            elapsed = time.monotonic() - start_time
            rag_latency_seconds.labels(engine="langgraph").observe(elapsed)
            rag_queries_total.labels(engine="langgraph", intent=intent, status=status).inc()
            trace.finish()

        # Extract sources from graded or retrieved docs
        docs = result.get("graded_docs") or result.get("retrieved_docs", [])
        sources = [
            {
                "id": d.get("id", ""),
                "content": d.get("content", "")[:200],
                "source": d.get("source", ""),
                "score": d.get("score", 0.0),
            }
            for d in docs[:8]
        ]

        rag_result = RAGResult(
            answer=result.get("answer", ""),
            sources=sources,
            faithfulness_score=result.get("faithfulness_score", 0.0),
            metadata=result.get("metadata", {}),
            engine="langgraph",
            trace_id=trace.trace_id,
        )

        # Count tokens
        prompt_tokens = count_tokens(question)
        completion_tokens = count_tokens(rag_result.answer)
        rag_result.metadata["token_usage"] = {
            "prompt": prompt_tokens,
            "completion": completion_tokens,
            "total": prompt_tokens + completion_tokens,
        }

        # Cache the result
        await set_cached_result(question, {
            "answer": rag_result.answer,
            "sources": rag_result.sources,
            "faithfulness_score": rag_result.faithfulness_score,
            "metadata": rag_result.metadata,
        })

        return rag_result

    async def stream_query(
        self,
        question: str,
        user_id: str,
        session_id: str,
    ) -> AsyncIterator[RAGStreamEvent]:
        yield RAGStreamEvent(type="step", data={"name": "langgraph", "status": "running"})
        result = await self.query(question=question, user_id=user_id, session_id=session_id)
        chunk_size = 10
        for i in range(0, len(result.answer), chunk_size):
            yield RAGStreamEvent(type="token", data={"content": result.answer[i : i + chunk_size]})
        if result.sources:
            yield RAGStreamEvent(type="citations", data={"sources": result.sources})
        yield RAGStreamEvent(
            type="done",
            data={"trace_id": result.trace_id, "engine": result.engine, "faithfulness": result.faithfulness_score},
        )
