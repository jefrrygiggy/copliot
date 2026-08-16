"""Application entrypoint for authenticated RAG queries."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, cast
from uuid import uuid4

from copilot.application.ports import (
    KnowledgeGapRecorderPort,
    RagEnginePort,
    UnitOfWork,
)
from copilot.domain.auth.value_objects import SecurityContext

logger = logging.getLogger(__name__)


def _default_engine_factory() -> RagEnginePort:
    from copilot.rag.engines import get_rag_engine

    return cast("RagEnginePort", get_rag_engine())


class RAGApplicationService:
    """Own RAG context propagation and best-effort gap recording.

    HTTP adapters no longer construct graph state or invoke LangGraph
    directly. Chat, MCP and evaluation can depend on the same engine port,
    while this use case additionally handles the query endpoint's knowledge
    gap side effect in the caller-owned transaction.
    """

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        engine_factory: Callable[[], RagEnginePort] | None = None,
        gap_recorder: KnowledgeGapRecorderPort | None = None,
    ) -> None:
        self._uow = uow
        self._engine_factory = engine_factory or _default_engine_factory
        self._gap_recorder = gap_recorder

    async def query(
        self,
        question: str,
        session_id: str,
        ctx: SecurityContext,
        *,
        strategy_name: str | None = None,
        latency_budget: str = "normal",
    ) -> Any:
        engine_kwargs: dict[str, Any] = {
            "question": question,
            "user_id": ctx.user_id,
            "session_id": session_id,
            "strategy_name": strategy_name,
            "tenant_id": ctx.tenant_id,
            "acl_fingerprint": ctx.acl_fingerprint(),
        }
        # The counter is advanced in the same DB transaction that activates a
        # newly indexed document version.  Supplying it to the engine makes
        # old RAG cache entries unreachable without an expensive key scan.
        corpus_version_getter = getattr(
            self._uow.document_repo, "get_corpus_version", None
        )
        if callable(corpus_version_getter):
            try:
                corpus_version = await corpus_version_getter(ctx.tenant_id)
            except Exception:
                # Fail closed for cache freshness: a one-shot generation forces
                # a miss (and makes the resulting write unreachable) while the
                # underlying RAG query remains available.
                logger.warning("tenant corpus version lookup failed", exc_info=True)
                engine_kwargs["corpus_version"] = f"unavailable-{uuid4()}"
            else:
                if isinstance(corpus_version, (int, str)):
                    engine_kwargs["corpus_version"] = str(corpus_version)
        if latency_budget != "normal":
            engine_kwargs["latency_budget"] = latency_budget
        result = await self._engine_factory().query(
            **engine_kwargs,
        )

        gap = getattr(result, "metadata", {}).get("knowledge_gap")
        if self._gap_recorder is not None:
            try:
                await self._gap_recorder.observe_question(
                    question=gap.get("question", question) if gap else question,
                    tenant_id=ctx.tenant_id,
                    failure_type=gap.get("gap_type", "no_result") if gap else None,
                )
                await self._uow.commit()
            except Exception:
                await self._uow.rollback()
                logger.warning("knowledge-gap recording failed", exc_info=True)
        return result
