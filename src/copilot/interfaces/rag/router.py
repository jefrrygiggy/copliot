"""RAG API router — exposes the Agentic RAG engine over HTTP."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.application.knowledge_gap.service import KnowledgeGapService
from copilot.dependencies import get_db
from copilot.infrastructure.database.models.user import UserModel
from copilot.interfaces.users.router import get_current_user
from copilot.rag.graph import rag_graph
from copilot.rag.tracing import get_trace, list_traces, get_trace_async, list_traces_async

router = APIRouter(prefix="/rag", tags=["Agentic RAG"])


class RAGQueryRequest(BaseModel):
    session_id: str
    question: str


class RAGQueryResponse(BaseModel):
    answer: str
    sources: list[dict[str, Any]] = []
    faithfulness: float = 0.0
    intent: str = ""


@router.get("/traces")
async def rag_traces(
    session_id: str | None = None,
    limit: int = 50,
    user: UserModel = Depends(get_current_user),
) -> dict[str, Any]:
    """List recent RAG traces (in-memory + Redis)."""
    traces = await list_traces_async(session_id=session_id, limit=limit)
    return {"traces": traces}


@router.get("/traces/{trace_id}")
async def rag_trace(
    trace_id: str,
    user: UserModel = Depends(get_current_user),
) -> dict[str, Any]:
    """Get a single RAG trace."""
    trace = await get_trace_async(trace_id)
    return {"trace": trace}


@router.post("/query", response_model=RAGQueryResponse)
async def rag_query(
    req: RAGQueryRequest,
    user: UserModel = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> RAGQueryResponse:
    """Execute the Agentic RAG pipeline and return the answer + sources."""
    initial_state = {
        "user_id": str(user.id),
        "session_id": req.session_id,
        "question": req.question,
        "rewritten_question": "",
        "intent": "",
        "retrieved_docs": [],
        "graded_docs": [],
        "answer": "",
        "faithfulness_score": 0.0,
        "retry_count": 0,
        "metadata": {},
    }

    try:
        from copilot.rag.graph import rag_checkpointer
        config = {"configurable": {"thread_id": req.session_id}} if rag_checkpointer else {}
        result = await rag_graph.ainvoke(initial_state, config=config)
    except Exception as e:
        return RAGQueryResponse(answer=f"RAG pipeline error: {e}", sources=[], faithfulness=0.0)

    sources = [
        {
            "id": d.get("id", ""),
            "source": d.get("source", ""),
            "score": d.get("score", 0),
        }
        for d in result.get("graded_docs", [])[:5]
    ]

    # Record Knowledge Gap if metadata indicates one
    metadata = result.get("metadata", {})
    if "knowledge_gap" in metadata:
        try:
            gap_service = KnowledgeGapService(db)
            await gap_service.record_gap(
                question=metadata["knowledge_gap"].get("question", req.question),
                gap_type=metadata["knowledge_gap"].get("gap_type", "no_result"),
            )
            await db.commit()
        except Exception:
            pass

    return RAGQueryResponse(
        answer=result.get("answer", ""),
        sources=sources,
        faithfulness=result.get("faithfulness_score", 0.0),
        intent=result.get("intent", ""),
    )


@router.get("/stats")
async def rag_stats(
    user: UserModel = Depends(get_current_user),
) -> dict:
    """Get RAG pipeline statistics: cache hit rate, token usage, query count."""
    from copilot.rag.cache import get_cache_stats
    from copilot.rag.tracing import list_traces

    cache = await get_cache_stats()
    traces = list_traces(limit=1000)

    total_tokens = 0
    prompt_tokens = 0
    completion_tokens = 0
    for t in traces:
        for step in t.get("steps", []):
            usage = step.get("output", {}).get("token_usage", {})
            if usage:
                total_tokens += usage.get("total", 0)
                prompt_tokens += usage.get("prompt", 0)
                completion_tokens += usage.get("completion", 0)

    latencies = [t.get("total_latency_ms", 0) for t in traces]
    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

    return {
        "cache": cache,
        "tokens": {"total": total_tokens, "prompt": prompt_tokens, "completion": completion_tokens},
        "queries": {"total": len(traces), "avg_latency_ms": avg_latency},
    }
