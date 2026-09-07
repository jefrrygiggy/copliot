"""LangGraph RAGEngine — wraps the existing LangGraph StateGraph."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler

from copilot.infrastructure.langchain.llm import extract_text
from copilot.infrastructure.monitoring.metrics import (
    rag_latency_seconds,
    rag_queries_total,
    rag_strategy_latency_seconds,
    rag_strategy_selections_total,
    verification_verdicts_total,
)
from copilot.rag.cache import (
    get_cached_result,
    record_cache_hit,
    record_cache_miss,
    set_cached_result,
)
from copilot.rag.engines.base import RAGResult, RAGStreamEvent
from copilot.rag.nodes.intent_analysis import classify_intent_by_rule
from copilot.rag.orchestrator import classify_complexity_by_rule, orchestrator
from copilot.rag.security import mask_sensitive
from copilot.rag.token_counter import count_tokens
from copilot.rag.tracing import RAGTraceCollector

logger = logging.getLogger(__name__)

_ANSWER_NODES = frozenset({"answer_generation", "chat", "clarification", "fallback"})
_STREAM_TAIL_SIZE = 20
_EMAIL_TOKEN_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._%+-@")


def _retrieved_document_to_source(document: dict[str, Any]) -> dict[str, Any]:
    """Preserve the retriever's complete, structure-aware evidence contract."""

    return {
        "id": document.get("id", ""),
        "content": document.get("content", ""),
        "source": document.get("source", ""),
        "score": document.get("score", 0.0),
        "document_id": document.get("document_id", ""),
        "filename": document.get("filename", ""),
        "title": document.get("title", ""),
        "parent_chunk_id": document.get("parent_chunk_id", ""),
        "chunk_type": document.get("chunk_type", "child"),
        "chunk_strategy": document.get("chunk_strategy", "fixed_window"),
        "section_title": document.get("section_title", ""),
        "heading_path": document.get("heading_path", []) or [],
        "element_ids": document.get("element_ids", []) or [],
        "element_types": document.get("element_types", []) or [],
        "page_start": document.get("page_start"),
        "page_end": document.get("page_end"),
        "token_count": document.get("token_count", 0),
        "parser": document.get("parser", ""),
        # Actual runtime backend, not merely configured backend. Evaluation
        # uses this to reject silent remote->local->RRF degradation.
        "rerank_backend": document.get("rerank_backend", "unknown"),
    }


class _AnswerTokenHandler(AsyncCallbackHandler):
    """Forward only final-answer model tokens while retaining a masking tail."""

    def __init__(self, queue: asyncio.Queue[str]) -> None:
        self._queue = queue
        self._active_runs: set[UUID] = set()
        self._buffers: dict[UUID, str] = {}
        self.emitted_parts: list[str] = []

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        del serialized, messages, parent_run_id, kwargs
        node = str((metadata or {}).get("langgraph_node", ""))
        if not node:
            node = next(
                (tag.removeprefix("langgraph_node:") for tag in (tags or []) if tag.startswith("langgraph_node:")),
                "",
            )
        if node in _ANSWER_NODES:
            self._active_runs.add(run_id)
            self._buffers[run_id] = ""

    async def on_llm_new_token(
        self,
        token: str | list[str | dict[str, Any]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        del parent_run_id, tags, kwargs
        if run_id not in self._active_runs:
            return
        text = extract_text(token)
        if not text:
            return
        self._buffers[run_id] += text
        await self._flush(run_id, final=False)

    async def on_llm_end(
        self,
        response: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        del response, parent_run_id, tags, kwargs
        if run_id in self._active_runs:
            await self._flush(run_id, final=True)
            self._active_runs.discard(run_id)
            self._buffers.pop(run_id, None)

    async def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        del error, parent_run_id, tags, kwargs
        self._active_runs.discard(run_id)
        self._buffers.pop(run_id, None)

    async def _flush(self, run_id: UUID, *, final: bool) -> None:
        buffer = self._buffers.get(run_id, "")
        emit_length = len(buffer) if final else max(0, len(buffer) - _STREAM_TAIL_SIZE)
        # Do not split a possible email token at the masking boundary. Numeric
        # secrets are bounded by the 20-char tail; email addresses are not, so
        # a continuous RFC-like token is retained until its delimiter arrives.
        while (
            not final
            and 0 < emit_length < len(buffer)
            and buffer[emit_length - 1] in _EMAIL_TOKEN_CHARS
            and buffer[emit_length] in _EMAIL_TOKEN_CHARS
        ):
            emit_length -= 1
        if emit_length == 0:
            return
        safe_text = mask_sensitive(buffer[:emit_length])
        self._buffers[run_id] = buffer[emit_length:]
        if safe_text:
            self.emitted_parts.append(safe_text)
            await self._queue.put(safe_text)


class LangGraphRAGEngine:
    """Adapter that invokes the existing LangGraph rag_graph."""

    def __init__(self) -> None:
        # Compile/import the graph when the singleton is created, not inside
        # the first measured/user request. This avoids making the first
        # concurrent batch wait on Python's import lock.
        from copilot.rag.graph import rag_checkpointer, rag_graph

        self._rag_graph = rag_graph
        self._rag_checkpointer = rag_checkpointer
        self._prepared = False

    async def prepare(self) -> None:
        """Warm local retrieval/tokenization dependencies before readiness."""
        if self._prepared:
            return

        import jieba  # type: ignore[import-untyped]

        from copilot.infrastructure.llamaindex.vector_stores import (
            get_milvus_vector_store,
        )
        from copilot.rag.token_counter import _get_encoder

        warmups = await asyncio.gather(
            asyncio.to_thread(jieba.initialize),
            asyncio.to_thread(_get_encoder),
            asyncio.to_thread(get_milvus_vector_store),
            return_exceptions=True,
        )
        for component, result in zip(
            ("jieba", "token_counter", "milvus"),
            warmups,
            strict=True,
        ):
            if isinstance(result, Exception):
                logger.warning("%s warmup failed; runtime degradation applies: %s", component, result)
        self._prepared = True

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
        _forced_intent: str | None = None,
    ) -> RAGResult:
        """Execute the RAG pipeline.

        Parameters
        ----------
        strategy_name:
            Optional explicit strategy override (``"fast_faq"``,
            ``"standard"`` or ``"deep_research"``). Passthrough from
            ``POST /rag/query?strategy=``.
            Unknown names fall back to orchestrator auto-selection.
        tenant_id:
            Tenant scope from the request's SecurityContext. Defaults to
            ``"default"`` for single-tenant / legacy callers. Used to
            isolate the RAG cache across tenants.
        acl_fingerprint:
            ``SecurityContext.acl_fingerprint()`` for the requesting
            principal. Primitives are accepted (rather than the
            ``SecurityContext`` dataclass itself) so this infrastructure
            adapter does not have to import a domain type and the domain
            layer stays infrastructure-free.

            AUTHORIZATION GUARD (requirement 4): the cache lookup key is
            built from this fingerprint, so an entry written under
            fingerprint A is a natural cache miss for fingerprint B. The
            fingerprint encoded in the key IS the fresh authorization
            decision - therefore a cache hit can never bypass
            authorization, and no second DB ACL lookup is performed on a
            hit (that would defeat caching). Callers obtain the fingerprint
            from request-state SecurityContext and pass it here.
        """
        trace = RAGTraceCollector(user_id=user_id, session_id=session_id, question=question, engine="langgraph")

        # 0. Select strategy BEFORE checking cache — ``use_cache=False``
        #    strategies bypass the cache read below.
        route_intent = _forced_intent or classify_intent_by_rule(question)
        route_complexity = classify_complexity_by_rule(question)
        strategy = orchestrator.select_strategy(
            question,
            intent=route_intent,
            complexity=route_complexity,
            latency_budget=latency_budget,
            strategy_name=strategy_name,
        )
        rag_strategy_selections_total.labels(strategy=strategy.name).inc()

        # Check cache first (only when strategy allows caching). The cache
        # key is ACL/tenant/strategy/corpus-scoped via ``acl_fingerprint``;
        # a different fingerprint yields a different key -> natural miss,
        # so a cache hit never bypasses the fresh authorization decision.
        cache_scope: dict[str, Any] = {
            "tenant_id": tenant_id,
            "acl_fingerprint": acl_fingerprint,
            "strategy": strategy.name,
        }
        # Compatibility: older engine fakes/cache seams do not accept the new
        # keyword. Runtime callers provide it from the transactional tenant
        # corpus counter; legacy callers continue using the configured static
        # generation until they are migrated.
        if corpus_version is not None:
            cache_scope["corpus_version"] = corpus_version

        if strategy.use_cache:
            cached = await get_cached_result(question, **cache_scope)
            if cached:
                await record_cache_hit()
                return RAGResult(
                    answer=cached.get("answer", ""),
                    sources=cached.get("sources", []),
                    faithfulness_score=cached.get("faithfulness_score", 0.0),
                    metadata={
                        **(cached.get("metadata", {})),
                        "cache_hit": True,
                        "rag_strategy": strategy.name,
                    },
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
            "action_result": None,
            "metadata": {
                "trace_id": trace.trace_id,
                **orchestrator.to_metadata(strategy),
                "routing": {
                    "intent": route_intent,
                    "complexity": route_complexity,
                    "latency_budget": latency_budget,
                    "zero_llm": True,
                },
                "security_context": security_context_snapshot or {},
                **({"forced_intent": _forced_intent} if _forced_intent else {}),
            },
        }

        # Build config for checkpointer (thread_id enables state persistence)
        config: dict[str, Any] = (
            {"configurable": {"thread_id": f"{tenant_id}:{user_id}:{session_id}"}} if self._rag_checkpointer else {}
        )
        if _callbacks:
            config["callbacks"] = _callbacks

        start_time = time.monotonic()
        status = "success"
        intent = "knowledge"
        try:
            with trace.step("langgraph", {"question": question, "strategy": strategy.name}) as step:
                result = await self._rag_graph.ainvoke(initial_state, config=config)
                intent = result.get("intent", "knowledge")
                step.output = {
                    "intent": intent,
                    "strategy": strategy.name,
                    "retrieved_docs": len(result.get("retrieved_docs", [])),
                    "graded_docs": len(result.get("graded_docs", [])),
                    "faithfulness_score": result.get("faithfulness_score", 0.0),
                    "verification": result.get("metadata", {}).get("verification", {}).get("verdict", "none"),
                }
        except Exception:
            status = "error"
            raise
        finally:
            elapsed = time.monotonic() - start_time
            rag_latency_seconds.labels(engine="langgraph").observe(elapsed)
            rag_strategy_latency_seconds.labels(engine="langgraph", strategy=strategy.name).observe(elapsed)
            rag_queries_total.labels(engine="langgraph", intent=intent, status=status).inc()
            trace.finish()

        # Extract sources from graded or retrieved docs
        docs = result.get("graded_docs") or result.get("retrieved_docs", [])
        # Evaluation, citations and downstream clients must observe the same
        # evidence contract emitted by the retriever. In particular, do not
        # truncate content or drop the stable structural locators.
        sources = [_retrieved_document_to_source(document) for document in docs[:8]]

        rag_result = RAGResult(
            answer=result.get("answer", ""),
            sources=sources,
            faithfulness_score=result.get("faithfulness_score", 0.0),
            metadata=result.get("metadata", {}),
            engine="langgraph",
            trace_id=trace.trace_id,
        )

        # Emit verification verdict metric (if verification ran)
        verification = rag_result.metadata.get("verification")
        if verification:
            verification_verdicts_total.labels(
                verdict=verification.get("verdict", "none"),
                strategy=strategy.name,
            ).inc()

        # Count tokens
        prompt_tokens = count_tokens(question)
        completion_tokens = count_tokens(rag_result.answer)
        rag_result.metadata["token_usage"] = {
            "prompt": prompt_tokens,
            "completion": completion_tokens,
            "total": prompt_tokens + completion_tokens,
        }
        rag_result.metadata.setdefault("rag_strategy", strategy.name)
        rag_result.metadata.setdefault("intent", intent)

        # Cache the result (only when strategy allows caching). Written
        # under the same ACL/tenant/strategy-scoped key as the read, so only
        # the same-fingerprint principal can ever observe this entry.
        if strategy.use_cache:
            await set_cached_result(
                question,
                {
                    "answer": rag_result.answer,
                    "sources": rag_result.sources,
                    "faithfulness_score": rag_result.faithfulness_score,
                    "metadata": rag_result.metadata,
                },
                **cache_scope,
            )

        return rag_result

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
        yield RAGStreamEvent(type="step", data={"name": "langgraph", "status": "running"})
        queue: asyncio.Queue[str] = asyncio.Queue()
        handler = _AnswerTokenHandler(queue)
        query_kwargs: dict[str, Any] = {
            "question": question,
            "user_id": user_id,
            "session_id": session_id,
            "strategy_name": strategy_name,
            "tenant_id": tenant_id,
            "acl_fingerprint": acl_fingerprint,
            "security_context_snapshot": security_context_snapshot,
            "_callbacks": [handler],
        }
        if corpus_version is not None:
            query_kwargs["corpus_version"] = corpus_version
        if latency_budget != "normal":
            query_kwargs["latency_budget"] = latency_budget
        query_task = asyncio.create_task(self.query(**query_kwargs))

        try:
            while not query_task.done() or not queue.empty():
                try:
                    token = await asyncio.wait_for(queue.get(), timeout=0.05)
                except TimeoutError:
                    continue
                yield RAGStreamEvent(type="token", data={"content": token})

            result = await query_task
            emitted_answer = "".join(handler.emitted_parts)
            if not emitted_answer and result.answer:
                # Cache hits do not invoke a model and can be returned immediately.
                yield RAGStreamEvent(type="token", data={"content": result.answer})
            elif emitted_answer != result.answer:
                # Verification/security may normalize the final graph answer. Let
                # consumers replace the draft so UI and persisted history agree.
                yield RAGStreamEvent(type="replace", data={"content": result.answer})
            if result.sources:
                yield RAGStreamEvent(type="citations", data={"sources": result.sources})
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
            # Closing the SSE response must also stop the provider request; without
            # this the browser appears stopped while the model keeps consuming tokens.
            if not query_task.done():
                query_task.cancel()
                await asyncio.gather(query_task, return_exceptions=True)
