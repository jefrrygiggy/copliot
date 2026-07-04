from __future__ import annotations

from pydantic import BaseModel


class CreateSessionRequest(BaseModel):
    title: str = "New Chat"


class ChatRequest(BaseModel):
    session_id: str
    message: str


class SessionResponse(BaseModel):
    id: str
    title: str
    summary: str
    created_at: str | None = None
    updated_at: str | None = None


class MessageResponse(BaseModel):
    id: str
    session_id: str
    role: str
    content: str
    token_count: int
    created_at: str | None = None
