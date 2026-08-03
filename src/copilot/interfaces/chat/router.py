from __future__ import annotations

import asyncio
import json
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from copilot.application.agent.workflow_service import ApprovalWorkflowService
from copilot.application.audit.service import AuditLogService
from copilot.application.chat.dto import (
    ChatRequest,
    CreateSessionRequest,
    MessageResponse,
    SessionResponse,
    UpdateSessionStrategyRequest,
)
from copilot.application.chat.service import ChatService
from copilot.application.knowledge_gap.service import KnowledgeGapService
from copilot.application.ports import SystemSettingsRepositoryPort, UnitOfWork
from copilot.application.system_settings.service import SystemSettingsService
from copilot.dependencies import get_system_settings_repository, get_uow
from copilot.domain.auth.value_objects import SecurityContext
from copilot.infrastructure.monitoring.metrics import knowledge_gaps_total
from copilot.infrastructure.repositories.agent_approvals import AgentApprovalRepository
from copilot.interfaces.users.router import get_current_user, get_security_context

router = APIRouter(prefix="/chat", tags=["Chat"])

# Owner-scoped not-found contract (requirement 2): a chat session / message /
# feedback that exists but belongs to another user MUST surface as a consistent
# 404 (SessionNotFoundError), never 403, so resource existence is never leaked.
# ``SessionNotFoundError`` is left to propagate: the global app-level handler
# registered in ``copilot.main`` maps it to HTTP 404 with a sanitized detail
# (req 8 - no id / stack trace echoed). Every owner-scoped read/write below
# raises ``SessionNotFoundError`` for both genuinely-missing and cross-user ids,
# so the not-found response is identical in both cases (existence not revealed).
# Note: ``APIRouter`` exposes no ``exception_handler`` decorator in this FastAPI
# version, so the mapping must live at the app level (already done in main.py).
#
# Identity contract: ``get_current_user`` resolves the bearer token to the
# authenticated user id as a plain ``str`` (never an ORM model). Endpoints
# receive ``user_id: str`` and derive ownership from it; no ``str(user.id)``
# unwrapping is needed (and would have masked the real ``user`` type).


@router.post("/sessions", response_model=SessionResponse)
async def create_session(
    req: CreateSessionRequest,
    user_id: Annotated[str, Depends(get_current_user)],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
    settings_repository: Annotated[
        SystemSettingsRepositoryPort, Depends(get_system_settings_repository)
    ],
) -> SessionResponse:
    service = ChatService(uow)
    strategy = req.strategy
    if strategy is None:
        strategy = await SystemSettingsService(settings_repository).get_value(
            "default_rag_strategy"
        )
    session = await service.create_session(user_id, req.title, strategy=strategy)
    await uow.commit()
    return SessionResponse(
        id=str(session.id),
        title=session.title,
        summary=session.summary or "",
        strategy=session.strategy,
        created_at=str(session.created_at) if session.created_at else None,
        updated_at=str(session.updated_at) if session.updated_at else None,
    )


@router.get("/sessions", response_model=list[SessionResponse])
async def list_sessions(
    user_id: Annotated[str, Depends(get_current_user)],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> list[SessionResponse]:
    service = ChatService(uow)
    sessions = await service.list_sessions(user_id)
    return [
        SessionResponse(
            id=str(s.id),
            title=s.title,
            summary=s.summary or "",
            strategy=s.strategy,
            created_at=str(s.created_at) if s.created_at else None,
            updated_at=str(s.updated_at) if s.updated_at else None,
        )
        for s in sessions
    ]


@router.get("/sessions/{session_id}", response_model=SessionResponse)
async def get_session(
    session_id: str,
    user_id: Annotated[str, Depends(get_current_user)],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> SessionResponse:
    # Ownership-scoped: a session that exists but belongs to another user
    # returns 404 (not 403) so existence is not leaked.
    service = ChatService(uow)
    # Raises SessionNotFoundError for both genuinely missing and cross-user
    # ids; the global handler maps that to a consistent 404.
    session = await service.get_session_for_user(session_id, user_id)
    return SessionResponse(
        id=str(session.id),
        title=session.title,
        summary=session.summary or "",
        strategy=session.strategy,
        created_at=str(session.created_at) if session.created_at else None,
        updated_at=str(session.updated_at) if session.updated_at else None,
    )


@router.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete an owned chat session",
    description="Deletes the authenticated user's session and all of its messages.",
)
async def delete_session(
    session_id: str,
    user_id: Annotated[str, Depends(get_current_user)],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> Response:
    service = ChatService(uow)
    await service.delete_session_for_user(session_id, user_id)
    await uow.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.put(
    "/sessions/{session_id}/strategy",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Update a chat session retrieval strategy",
    description=(
        "Persist a per-session RAG retrieval strategy. Pass null to clear "
        "and let the orchestrator auto-select at the next RAG call."
    ),
)
async def update_session_strategy(
    session_id: str,
    req: UpdateSessionStrategyRequest,
    user_id: Annotated[str, Depends(get_current_user)],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> Response:
    service = ChatService(uow)
    await service.update_session_strategy(session_id, user_id, req.strategy)
    await uow.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/sessions/{session_id}/messages", response_model=list[MessageResponse])
async def get_messages(
    session_id: str,
    user_id: Annotated[str, Depends(get_current_user)],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
    limit: int = 50,
) -> list[MessageResponse]:
    """Get chat messages for a session (owner-scoped)."""
    service = ChatService(uow)
    messages = await service.get_messages_for_user(session_id, user_id, limit)
    return [
        MessageResponse(
            id=str(m.id),
            session_id=str(m.session_id),
            role=m.role,
            content=m.content,
            token_count=m.token_count,
            created_at=str(m.created_at) if m.created_at else None,
            feedback=m.feedback,
            feedback_reason=m.feedback_reason,
        )
        for m in messages
    ]


@router.post("/chat")
async def chat(
    req: ChatRequest,
    ctx: Annotated[SecurityContext, Depends(get_security_context)],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> dict:
    service = ChatService(
        uow,
        approval_request_recorder=ApprovalWorkflowService(
            AgentApprovalRepository(uow.session)
        ),
    )
    user_id = ctx.user_id
    # Only the owner may write to their session.
    await service.get_session_for_user(req.session_id, user_id)
    result = await service.chat(
        req.session_id,
        req.message,
        user_id,
        security_context=ctx,
        latency_budget=req.latency_budget,
    )
    await uow.commit()
    return result


@router.post("/chat/stream")
async def stream_chat(
    req: ChatRequest,
    request: Request,
    ctx: Annotated[SecurityContext, Depends(get_security_context)],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> StreamingResponse:
    service = ChatService(
        uow,
        approval_request_recorder=ApprovalWorkflowService(
            AgentApprovalRepository(uow.session)
        ),
    )
    user_id = ctx.user_id
    # Only the owner may write to their session.
    await service.get_session_for_user(req.session_id, user_id)

    async def event_generator():
        stream = service.stream_chat(
            req.session_id,
            req.message,
            user_id,
            security_context=ctx,
            latency_budget=req.latency_budget,
        )
        try:
            async for chunk in stream:
                if await request.is_disconnected():
                    break
                yield f"data: {json.dumps(chunk)}\n\n"
        except asyncio.CancelledError:
            raise
        finally:
            await stream.aclose()

    return StreamingResponse(event_generator(), media_type="text/event-stream")


class FeedbackRequest(BaseModel):
    sentiment: Literal["positive", "negative"]
    reason: Literal[
        "answer_not_relevant",
        "incorrect",
        "citation_error",
        "incomplete",
        "outdated",
    ] | None = None


@router.post("/messages/{message_id}/feedback")
async def submit_feedback(
    message_id: str,
    req: FeedbackRequest,
    ctx: Annotated[SecurityContext, Depends(get_security_context)],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> dict:
    """Submit user feedback on an assistant message (owner-scoped).

    Negative feedback automatically creates a knowledge gap entry.

    The message must belong to a session owned by the caller; a message that
    exists but belongs to another user's session returns 404 so existence is
    not leaked.
    """
    service = ChatService(
        uow,
        audit_recorder=AuditLogService(uow.session),
        gap_recorder=KnowledgeGapService(uow.session),
        gap_counter=lambda gap_type: knowledge_gaps_total.labels(gap_type=gap_type).inc(),
    )
    result = await service.record_feedback(
        message_id,
        req.sentiment,
        user_id=ctx.user_id,
        tenant_id=ctx.tenant_id,
        reason=req.reason,
    )
    await uow.commit()
    return {
        "status": "ok",
        "sentiment": result.sentiment,
        "reason": result.reason,
        "gap_created": result.gap_created,
    }
