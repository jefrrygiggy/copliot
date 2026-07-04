from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID


@dataclass
class ChatSession:
    id: UUID
    user_id: UUID
    title: str = ""
    summary: str = ""
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass
class ChatMessage:
    id: UUID
    session_id: UUID
    role: str = "user"  # user, assistant, system
    content: str = ""
    token_count: int = 0
    created_at: datetime | None = None
