"""Authenticated HTTP adapter for the RAG application service."""

from __future__ import annotations

import logging
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from copilot.application.knowledge_gap.service import KnowledgeGapService
from copilot.application.ports import UnitOfWork
from copilot.application.rag.service import RAGApplicationService
from copilot.dependencies import get_uow
from copilot.domain.auth.value_objects import SecurityContext
from copilot.interfaces.users.router import get_security_context, require_permission
from copilot.rag.tracing import get_trace_async, list_traces_async

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/rag", tags=["Agentic RAG"])


class RAGQueryRequest(BaseModel):
    session_id: str
    question: str
    latency_budget: Literal["low", "normal", "unlimited"] = "normal"


class RAGQueryResponse(BaseModel):
    answer: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    faithfulness: float = 0.0
    intent: str = ""
    trace_id: str | None = None
    engine: str = ""


def _filter_traces_for_principal(traces: list[dict[str, Any]], ctx: SecurityContext) -> list[dict[str, Any]]:
    if ctx.can_observe():
        return traces
    return [trace for trace in traces if str(trace.get("user_id", "")) == ctx.user_id]


@router.get("/traces")
async def rag_traces(
    ctx: Annotated[SecurityContext, Depends(get_security_context)],
    session_id: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    traces = await list_traces_async(session_id=session_id, limit=limit)
    return {"traces": _filter_traces_for_principal(traces, ctx)}


@router.get("/traces/{trace_id}")
async def rag_trace(
    trace_id: str,
    ctx: Annotated[SecurityContext, Depends(get_security_context)],
) -> dict[str, Any]:
    trace = await get_trace_async(trace_id)
    if trace is None or (not ctx.can_observe() and str(trace.get("user_id", "")) != ctx.user_id):
        raise HTTPException(status_code=404, detail="Trace not found")
    return {"trace": trace}


@router.post("/query", response_model=RAGQueryResponse)
async def rag_query(
    req: RAGQueryRequest,
    ctx: Annotated[SecurityContext, Depends(require_permission("rag:query"))],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
    strategy: str | None = Query(
        default=None,
        description=(
            "Optional strategy override: fast_faq | standard | procedural | deep_research | low_latency | high_accuracy"
        ),
    ),
) -> RAGQueryResponse:
    service = RAGApplicationService(
        uow,
        gap_recorder=KnowledgeGapService(uow.session),
    )
    try:
        result = await service.query(
            req.question,
            req.session_id,
            ctx,
            strategy_name=strategy,
            latency_budget=req.latency_budget,
        )
    except Exception as exc:
        logger.exception("RAG query failed")
        raise HTTPException(status_code=503, detail="RAG service unavailable") from exc

    metadata = getattr(result, "metadata", {}) or {}
    return RAGQueryResponse(
        answer=getattr(result, "answer", ""),
        sources=getattr(result, "sources", []) or [],
        faithfulness=float(getattr(result, "faithfulness_score", 0.0)),
        intent=str(metadata.get("intent", "")),
        trace_id=getattr(result, "trace_id", None),
        engine=str(getattr(result, "engine", "")),
    )


@router.get("/stats")
async def rag_stats(
    ctx: Annotated[
        SecurityContext, Depends(require_permission("observability:read"))
    ],
) -> dict[str, Any]:
    from copilot.rag.cache import get_cache_stats
    from copilot.rag.tracing import list_traces

    cache = await get_cache_stats()
    traces = _filter_traces_for_principal(list_traces(limit=1000), ctx)
    total_tokens = 0
    prompt_tokens = 0
    completion_tokens = 0
    for trace in traces:
        for step in trace.get("steps", []):
            usage = step.get("output", {}).get("token_usage", {})
            total_tokens += int(usage.get("total", 0))
            prompt_tokens += int(usage.get("prompt", 0))
            completion_tokens += int(usage.get("completion", 0))

    latencies = [float(trace.get("total_latency_ms", 0)) for trace in traces]
    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    return {
        "cache": cache,
        "tokens": {
            "total": total_tokens,
            "prompt": prompt_tokens,
            "completion": completion_tokens,
        },
        "queries": {"total": len(traces), "avg_latency_ms": avg_latency},
    }
