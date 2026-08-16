"""Multi-agent engine — implements the RAGEngine protocol."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langgraph.types import Command

from copilot.infrastructure.langchain.llm import extract_text
from copilot.multi_agent import orchestrator as agent_orchestrator
from copilot.multi_agent.capabilities import canonical_agent_name
from copilot.multi_agent.router import ComplexityRouter
from copilot.rag.engines.base import RAGResult, RAGStreamEvent
from copilot.rag.security import mask_sensitive


class _SynthesisTokenHandler(AsyncCallbackHandler):
    """Forward only tokens from the tagged final multi-agent synthesis call."""

    def __init__(self, queue: asyncio.Queue[str]) -> None:
        self.queue = queue
        self.active_runs: set[UUID] = set()
        self.emitted_parts: list[str] = []

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        del serialized, messages, kwargs
        if "final_synthesis" in (tags or []):
            self.active_runs.add(run_id)

    async def on_llm_new_token(
        self,
        token: str | list[str | dict[str, Any]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        del kwargs
        if run_id not in self.active_runs:
            return
        text = mask_sensitive(extract_text(token))
        if text:
            self.emitted_parts.append(text)
            await self.queue.put(text)

    async def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        del response, kwargs
        self.active_runs.discard(run_id)

    async def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        del error, kwargs
        self.active_runs.discard(run_id)


class MultiAgentEngine:
    """Routes between single-graph (fast) and multi-agent (complex) paths.

    Implements the RAGEngine protocol so it can drop into get_rag_engine().
    """

    def __init__(self) -> None:
        self.router = ComplexityRouter()

    @staticmethod
    def _entry_route(metadata: dict[str, Any]) -> str:
        """Read the capability route while accepting legacy router results."""
        route = metadata.get("entry_route")
        canonical = canonical_agent_name(str(route))
        if canonical in {"rag_fast", "ops", "quality", "multi_agent"}:
            return canonical
        return "multi_agent" if metadata.get("complexity") == "complex" else "rag_fast"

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
        _callbacks: list[AsyncCallbackHandler] | None = None,
    ) -> RAGResult:
        # 1. 复杂度判定
        route_state: dict[str, Any] = {"question": question, "metadata": {}}
        route_state = await self.router(route_state)
        entry_route = self._entry_route(route_state["metadata"])

        if entry_route == "rag_fast":
            # 快路径：直接走现有 rag_graph
            return await self._fast_path(
                question,
                user_id,
                session_id,
                strategy_name=strategy_name,
                tenant_id=tenant_id,
                acl_fingerprint=acl_fingerprint,
                corpus_version=corpus_version,
                security_context_snapshot=security_context_snapshot,
                latency_budget=latency_budget,
            )

        return await self._query_multi_agent(
            question=question,
            user_id=user_id,
            session_id=session_id,
            tenant_id=tenant_id,
            acl_fingerprint=acl_fingerprint,
            security_context_snapshot=security_context_snapshot,
            callbacks=_callbacks,
            entry_agent=entry_route if entry_route in {"ops", "quality"} else None,
        )

    async def _query_multi_agent(
        self,
        *,
        question: str,
        user_id: str,
        session_id: str,
        tenant_id: str,
        acl_fingerprint: str,
        security_context_snapshot: dict[str, Any] | None,
        callbacks: list[AsyncCallbackHandler] | None = None,
        entry_agent: str | None = None,
    ) -> RAGResult:
        """Execute a request that has already been classified as complex."""
        initial_plan = None
        entry_agent = canonical_agent_name(entry_agent or "") or None
        if entry_agent in {"ops", "quality"}:
            initial_plan = {
                "steps": [
                    {
                        "agent": entry_agent,
                        "task": question,
                        "depends_on": [],
                    }
                ],
                "parallel_groups": [[0]],
                # Tool risk, not the router's guess, is the source of truth.
                "needs_human_approval": False,
            }
        initial: dict[str, Any] = {
            "user_id": user_id,
            "session_id": session_id,
            "question": question,
            "plan": initial_plan,
            "current_step": 0,
            "agent_outputs": [],
            "handoff_count": 0,
            "pending_approval": None,
            "final_answer": "",
            "metadata": {
                "engine": "multi_agent",
                "tenant_id": tenant_id,
                "acl_fingerprint": acl_fingerprint,
                "security_context": security_context_snapshot or {},
            },
        }
        # config 带 thread_id 以支持 interrupt/resume（HITL）
        config: dict[str, Any] = {"configurable": {"thread_id": session_id}}
        if callbacks:
            config["callbacks"] = callbacks
        result = await agent_orchestrator.get_multi_agent_graph().ainvoke(initial, config=config)
        agent_outputs = result.get("agent_outputs", [])
        interrupts = result.get("__interrupt__", ())
        pending_approval: dict[str, Any] | None = None
        if interrupts:
            value = getattr(interrupts[0], "value", interrupts[0])
            if isinstance(value, dict):
                pending_approval = value

        # Preserve the evidence contract of the fast path. Sources and
        # faithfulness are aggregated from Research/Reviewer outputs instead
        # of returning an unconditional empty list and perfect score.
        sources: list[dict[str, Any]] = []
        seen_source_ids: set[str] = set()
        faithfulness_scores: list[float] = []
        for output in agent_outputs:
            output_result = output.get("result", {})
            for source in output_result.get("sources", []) or []:
                source_id = str(source.get("id") or source.get("document_id") or source)
                if source_id in seen_source_ids:
                    continue
                seen_source_ids.add(source_id)
                sources.append(source)
            if "faithfulness" in output_result:
                faithfulness_scores.append(float(output_result["faithfulness"]))
            elif "faithfulness_score" in output_result:
                faithfulness_scores.append(float(output_result["faithfulness_score"]))

        return RAGResult(
            answer=result.get("final_answer", ""),
            sources=sources[:8],
            faithfulness_score=min(faithfulness_scores) if faithfulness_scores else 1.0,
            metadata={
                **result.get("metadata", {}),
                "agent_outputs": agent_outputs,
                "pending_approval": pending_approval,
            },
            engine="multi_agent",
        )

    async def _fast_path(
        self,
        question: str,
        user_id: str,
        session_id: str,
        *,
        strategy_name: str | None,
        tenant_id: str,
        acl_fingerprint: str,
        corpus_version: str | None,
        security_context_snapshot: dict[str, Any] | None,
        latency_budget: str,
    ) -> RAGResult:
        from copilot.rag.engines.langgraph_engine import LangGraphRAGEngine

        return await LangGraphRAGEngine().query(
            question=question,
            user_id=user_id,
            session_id=session_id,
            strategy_name=strategy_name,
            tenant_id=tenant_id,
            acl_fingerprint=acl_fingerprint,
            corpus_version=corpus_version,
            security_context_snapshot=security_context_snapshot,
            latency_budget=latency_budget,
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
        route_state = await self.router({"question": question, "metadata": {}})
        metadata = route_state["metadata"]
        complexity = metadata["complexity"]
        entry_route = self._entry_route(metadata)
        yield RAGStreamEvent(
            type="step",
            data={
                "name": "request_router",
                "status": "done",
                "complexity": complexity,
                "route": entry_route,
            },
        )

        if entry_route == "rag_fast":
            from copilot.rag.engines.langgraph_engine import LangGraphRAGEngine

            async for event in LangGraphRAGEngine().stream_query(
                question=question,
                user_id=user_id,
                session_id=session_id,
                strategy_name=strategy_name,
                tenant_id=tenant_id,
                acl_fingerprint=acl_fingerprint,
                corpus_version=corpus_version,
                security_context_snapshot=security_context_snapshot,
                latency_budget=latency_budget,
            ):
                yield event
            return

        yield RAGStreamEvent(type="step", data={"name": "experts", "status": "running"})
        queue: asyncio.Queue[str] = asyncio.Queue()
        handler = _SynthesisTokenHandler(queue)
        query_task = asyncio.create_task(
            self._query_multi_agent(
                question=question,
                user_id=user_id,
                session_id=session_id,
                tenant_id=tenant_id,
                acl_fingerprint=acl_fingerprint,
                security_context_snapshot=security_context_snapshot,
                callbacks=[handler],
                entry_agent=entry_route if entry_route in {"ops", "quality"} else None,
            )
        )
        try:
            while not query_task.done() or not queue.empty():
                try:
                    token = await asyncio.wait_for(queue.get(), timeout=0.05)
                except TimeoutError:
                    continue
                yield RAGStreamEvent(type="token", data={"content": token})

            result = await query_task
            pending_approval = result.metadata.get("pending_approval")
            if isinstance(pending_approval, dict):
                yield RAGStreamEvent(type="approval_required", data=pending_approval)
            emitted_answer = "".join(handler.emitted_parts)
            if not emitted_answer and result.answer:
                # Provider adapters without token callbacks retain a truthful
                # single final event instead of fake fixed-size chunks.
                yield RAGStreamEvent(type="token", data={"content": result.answer})
            elif emitted_answer != result.answer:
                yield RAGStreamEvent(type="replace", data={"content": result.answer})
            yield RAGStreamEvent(
                type="done",
                data={
                    "trace_id": result.trace_id,
                    "engine": result.engine,
                    "faithfulness": result.faithfulness_score,
                    "sources": result.sources,
                },
            )
        finally:
            if not query_task.done():
                query_task.cancel()
                await asyncio.gather(query_task, return_exceptions=True)


async def resume_after_approval(session_id: str, approved: bool) -> RAGResult:
    """Resume a paused multi-agent graph after HITL approval."""
    config = {"configurable": {"thread_id": session_id}}
    result = await agent_orchestrator.get_multi_agent_graph().ainvoke(
        Command(resume={"approved": approved}), config=config
    )
    return RAGResult(answer=result.get("final_answer", ""), engine="multi_agent")
