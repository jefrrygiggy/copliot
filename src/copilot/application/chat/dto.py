from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Application boundary DTOs (returned by ChatRepositoryPort, never ORM objects)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ChatSessionDTO:
    """Frozen application-layer chat-session transfer object.

    The concrete ChatRepository maps ``ChatSessionModel`` -> this DTO at the
    boundary; services and routers never see the ORM object.
    """

    id: str
    user_id: str
    title: str
    summary: str | None = None
    facts: list[str] | None = None
    strategy: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


@dataclass(frozen=True)
class ChatMessageDTO:
    """Frozen application-layer chat-message transfer object."""

    id: str
    session_id: str
    role: str
    content: str
    token_count: int = 0
    created_at: str | None = None
    feedback: str | None = None
    feedback_reason: str | None = None


class CreateSessionRequest(BaseModel):
    title: str = "New Chat"
    strategy: str | None = None


class ChatRequest(BaseModel):
    session_id: str
    message: str
    latency_budget: Literal["low", "normal", "unlimited"] = "normal"


class SessionResponse(BaseModel):
    id: str
    title: str
    summary: str
    strategy: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class MessageResponse(BaseModel):
    id: str
    session_id: str
    role: str
    content: str
    token_count: int
    created_at: str | None = None
    feedback: str | None = None
    feedback_reason: str | None = None


class UpdateSessionStrategyRequest(BaseModel):
    """Per-session RAG retrieval strategy update.

    ``strategy=None`` clears the override and lets the orchestrator
    auto-select a strategy at the next RAG call.
    """

    strategy: str | None = None
