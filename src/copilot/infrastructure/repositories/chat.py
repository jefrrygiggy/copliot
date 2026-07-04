from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.infrastructure.database.models.chat import ChatMessageModel, ChatSessionModel


class ChatRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_session(self, chat_session: ChatSessionModel) -> ChatSessionModel:
        self.session.add(chat_session)
        await self.session.flush()
        return chat_session

    async def get_session(self, session_id: str) -> ChatSessionModel | None:
        result = await self.session.execute(
            select(ChatSessionModel).where(ChatSessionModel.id == session_id)
        )
        return result.scalar_one_or_none()

    async def list_sessions(
        self, user_id: str, offset: int = 0, limit: int = 20
    ) -> list[ChatSessionModel]:
        result = await self.session.execute(
            select(ChatSessionModel)
            .where(ChatSessionModel.user_id == user_id)
            .order_by(ChatSessionModel.updated_at.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def count_sessions(self, user_id: str) -> int:
        result = await self.session.execute(
            select(func.count()).select_from(ChatSessionModel).where(
                ChatSessionModel.user_id == user_id
            )
        )
        return result.scalar_one()

    async def add_message(self, message: ChatMessageModel) -> ChatMessageModel:
        self.session.add(message)
        await self.session.flush()
        return message

    async def get_messages(self, session_id: str, limit: int = 50) -> list[ChatMessageModel]:
        result = await self.session.execute(
            select(ChatMessageModel)
            .where(ChatMessageModel.session_id == session_id)
            .order_by(ChatMessageModel.created_at.desc())
            .limit(limit)
        )
        messages = list(result.scalars().all())
        messages.reverse()
        return messages

    async def update_session_summary(self, session_id: str, summary: str) -> None:
        chat_session = await self.get_session(session_id)
        if chat_session:
            chat_session.summary = summary
