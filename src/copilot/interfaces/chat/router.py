from __future__ import annotations

import json
from typing import Literal

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.application.chat.dto import (
    ChatRequest,
    CreateSessionRequest,
    MessageResponse,
    SessionResponse,
)
from copilot.application.chat.service import ChatService
from copilot.dependencies import get_db
from copilot.domain.chat.exceptions import SessionNotFoundError
from copilot.infrastructure.database.models.chat import ChatMessageModel, ChatSessionModel
from copilot.infrastructure.database.models.user import UserModel
from copilot.interfaces.users.router import get_current_user

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("/sessions", response_model=SessionResponse)
async def create_session(
    req: CreateSessionRequest,
    user: UserModel = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> SessionResponse:
    service = ChatService(db)
    session = await service.create_session(str(user.id), req.title)
    await db.commit()
    return SessionResponse(
        id=str(session.id),
        title=session.title,
        summary=session.summary,
        created_at=str(session.created_at) if session.created_at else None,
        updated_at=str(session.updated_at) if session.updated_at else None,
    )


@router.get("/sessions", response_model=list[SessionResponse])
async def list_sessions(
    user: UserModel = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[SessionResponse]:
    service = ChatService(db)
    sessions = await service.list_sessions(str(user.id))
    return [
        SessionResponse(
            id=str(s.id),
            title=s.title,
            summary=s.summary,
            created_at=str(s.created_at) if s.created_at else None,
            updated_at=str(s.updated_at) if s.updated_at else None,
        )
        for s in sessions
    ]


@router.get("/sessions/{session_id}", response_model=SessionResponse)
async def get_session(
    session_id: str,
    user: UserModel = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> SessionResponse:
    service = ChatService(db)
    session = await service.get_session(session_id)
    return SessionResponse(
        id=str(session.id),
        title=session.title,
        summary=session.summary,
        created_at=str(session.created_at) if session.created_at else None,
        updated_at=str(session.updated_at) if session.updated_at else None,
    )


@router.get("/sessions/{session_id}/messages", response_model=list[MessageResponse])
async def get_messages(
    session_id: str,
    limit: int = 50,
    user: UserModel = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[MessageResponse]:
    """Get chat messages for a session."""
    from copilot.infrastructure.repositories.chat import ChatRepository

    repo = ChatRepository(db)
    messages = await repo.get_messages(session_id, limit)
    return [
        MessageResponse(
            id=str(m.id),
            session_id=str(m.session_id),
            role=m.role,
            content=m.content,
            token_count=m.token_count,
            created_at=str(m.created_at) if m.created_at else None,
        )
        for m in messages
    ]


@router.post("/chat")
async def chat(
    req: ChatRequest,
    user: UserModel = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    service = ChatService(db)
    result = await service.chat(req.session_id, req.message, str(user.id))
    await db.commit()
    return result


@router.post("/chat/stream")
async def stream_chat(
    req: ChatRequest,
    user: UserModel = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    service = ChatService(db)

    async def event_generator():
        async for chunk in service.stream_chat(req.session_id, req.message, str(user.id)):
            yield f"data: {json.dumps(chunk)}\n\n"
        await db.commit()

    return StreamingResponse(event_generator(), media_type="text/event-stream")


class FeedbackRequest(BaseModel):
    sentiment: Literal["positive", "negative"]
    comment: str | None = None


@router.post("/messages/{message_id}/feedback")
async def submit_feedback(
    message_id: str,
    req: FeedbackRequest,
    user: UserModel = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Submit user feedback on an assistant message.

    Negative feedback automatically creates a knowledge gap entry.
    """
    from copilot.application.audit.service import AuditLogService
    from copilot.application.knowledge_gap.service import KnowledgeGapService
    from copilot.infrastructure.repositories.chat import ChatRepository

    # 1. Look up the message to confirm it exists and is an assistant message
    repo = ChatRepository(db)
    # get_messages returns newest-first, so we fetch and filter
    # Use a direct query approach for single message lookup
    from sqlalchemy import select
    from copilot.infrastructure.database.models.chat import ChatMessageModel as M

    result = await db.execute(select(M).where(M.id == message_id))
    message = result.scalar_one_or_none()
    if not message:
        raise SessionNotFoundError(f"Message {message_id} not found")

    # 2. Record audit log
    try:
        await AuditLogService(db).record(
            f"feedback:{req.sentiment}", "message",
            user_id=str(user.id), resource_id=message_id,
        )
    except Exception:
        pass

    # 3. If negative, find the user's question (preceding message) and create gap
    if req.sentiment == "negative":
        # Get the preceding user message in the same session
        prev_result = await db.execute(
            select(M)
            .where(M.session_id == message.session_id, M.role == "user", M.created_at < message.created_at)
            .order_by(M.created_at.desc())
            .limit(1)
        )
        user_question_msg = prev_result.scalar_one_or_none()
        question = user_question_msg.content if user_question_msg else "（未找到原始问题）"

        try:
            gap_service = KnowledgeGapService(db)
            await gap_service.record_gap(question=question, gap_type="user_feedback")
            from copilot.infrastructure.monitoring.metrics import knowledge_gaps_total
            knowledge_gaps_total.labels(gap_type="user_feedback").inc()
        except Exception:
            pass

    await db.commit()
    return {"status": "ok", "sentiment": req.sentiment}
