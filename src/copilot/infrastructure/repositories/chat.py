"""SQLAlchemy implementation of ``ChatRepositoryPort``.

Maps ORM models (``ChatSessionModel`` / ``ChatMessageModel``) to application
DTOs (``ChatSessionDTO`` / ``ChatMessageDTO``) at the boundary so application
services never touch ORM objects. Implements the ``ChatRepositoryPort``
protocol defined in :mod:`copilot.application.ports`.
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.application.chat.dto import ChatMessageDTO, ChatSessionDTO
from copilot.application.ports import ChatRepositoryPort
from copilot.infrastructure.database.models.chat import (
    ChatMessageModel,
    ChatSessionModel,
)


class ChatRepository(ChatRepositoryPort):
    """Concrete ``ChatRepositoryPort`` backed by SQLAlchemy."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_session(self, chat_session: ChatSessionDTO) -> ChatSessionDTO:
        now = datetime.now(UTC).replace(tzinfo=None)
        model = ChatSessionModel(
            id=chat_session.id,
            user_id=chat_session.user_id,
            title=chat_session.title,
            strategy=chat_session.strategy,
            created_at=now,
            updated_at=now,
        )
        self.session.add(model)
        await self.session.flush()
        return self._to_session_dto(model)

    async def get_session(self, session_id: str) -> ChatSessionDTO | None:
        result = await self.session.execute(
            select(ChatSessionModel).where(ChatSessionModel.id == session_id)
        )
        model = result.scalar_one_or_none()
        if model is None:
            return None
        return self._to_session_dto(model)

    async def list_sessions(
        self, user_id: str, offset: int = 0, limit: int = 20
    ) -> list[ChatSessionDTO]:
        result = await self.session.execute(
            select(ChatSessionModel)
            .where(ChatSessionModel.user_id == user_id)
            .order_by(ChatSessionModel.updated_at.desc())
            .offset(offset)
            .limit(limit)
        )
        return [self._to_session_dto(m) for m in result.scalars().all()]

    async def count_sessions(self, user_id: str) -> int:
        result = await self.session.execute(
            select(func.count())
            .select_from(ChatSessionModel)
            .where(ChatSessionModel.user_id == user_id)
        )
        return int(result.scalar_one())

    async def delete_session(self, session_id: str) -> None:
        """Delete a session and its messages inside the caller's transaction."""
        result = await self.session.execute(
            select(ChatSessionModel).where(ChatSessionModel.id == session_id)
        )
        model = result.scalar_one_or_none()
        if model is not None:
            await self.session.delete(model)
            await self.session.flush()

    async def add_message(self, message: ChatMessageDTO) -> ChatMessageDTO:
        now = datetime.now(UTC).replace(tzinfo=None)
        model = ChatMessageModel(
            id=message.id,
            session_id=message.session_id,
            role=message.role,
            content=message.content,
            token_count=message.token_count,
            created_at=now,
            updated_at=now,
        )
        self.session.add(model)
        session_result = await self.session.execute(
            select(ChatSessionModel).where(ChatSessionModel.id == message.session_id)
        )
        chat_session = session_result.scalar_one_or_none()
        if chat_session is not None:
            chat_session.updated_at = now
        await self.session.flush()
        return self._to_message_dto(model)

    async def get_messages(
        self, session_id: str, limit: int = 50
    ) -> list[ChatMessageDTO]:
        result = await self.session.execute(
            select(ChatMessageModel)
            .where(ChatMessageModel.session_id == session_id)
            .order_by(ChatMessageModel.created_at.desc())
            .limit(limit)
        )
        messages = list(result.scalars().all())
        messages.reverse()
        return [self._to_message_dto(m) for m in messages]

    async def get_message_by_id(self, message_id: str) -> ChatMessageDTO | None:
        """Return a single message by id, or ``None`` if it does not exist."""
        result = await self.session.execute(
            select(ChatMessageModel).where(ChatMessageModel.id == message_id)
        )
        model = result.scalar_one_or_none()
        if model is None:
            return None
        return self._to_message_dto(model)

    async def get_preceding_user_message(
        self, session_id: str, message_id: str
    ) -> ChatMessageDTO | None:
        """Return the most recent ``user`` message in ``session_id`` created
        before the message identified by ``message_id``.

        Used by the feedback use case to recover the question that prompted a
        given assistant answer. Returns ``None`` when the target message does
        not exist or has no preceding user message.
        """
        target = await self.session.execute(
            select(ChatMessageModel).where(ChatMessageModel.id == message_id)
        )
        target_model = target.scalar_one_or_none()
        if target_model is None:
            return None
        result = await self.session.execute(
            select(ChatMessageModel)
            .where(
                ChatMessageModel.session_id == session_id,
                ChatMessageModel.role == "user",
                ChatMessageModel.created_at < target_model.created_at,
            )
            .order_by(ChatMessageModel.created_at.desc())
            .limit(1)
        )
        model = result.scalar_one_or_none()
        if model is None:
            return None
        return self._to_message_dto(model)

    async def set_message_feedback(
        self, message_id: str, *, sentiment: str, reason: str | None
    ) -> tuple[ChatMessageDTO, bool]:
        """Persist feedback and report whether a negative gap must be created.

        The row lock plus ``negative_gap_recorded`` makes repeated requests
        idempotent, including two concurrent browser submissions.
        """
        result = await self.session.execute(
            select(ChatMessageModel)
            .where(ChatMessageModel.id == message_id)
            .with_for_update()
        )
        model = result.scalar_one()
        should_record_gap = sentiment == "negative" and not model.negative_gap_recorded
        model.feedback = sentiment
        model.feedback_reason = reason
        model.feedback_updated_at = datetime.now(UTC).replace(tzinfo=None)
        if should_record_gap:
            model.negative_gap_recorded = True
        await self.session.flush()
        return self._to_message_dto(model), should_record_gap

    async def update_session_summary(self, session_id: str, summary: str) -> None:
        result = await self.session.execute(
            select(ChatSessionModel).where(ChatSessionModel.id == session_id)
        )
        chat_session = result.scalar_one_or_none()
        if chat_session:
            chat_session.summary = summary

    async def update_session_facts(self, session_id: str, facts: list[str]) -> None:
        """Persist compression-extracted key facts (durable fallback for the
        Redis ``chat:memory`` cache). ``facts`` is a list of short strings."""
        result = await self.session.execute(
            select(ChatSessionModel).where(ChatSessionModel.id == session_id)
        )
        chat_session = result.scalar_one_or_none()
        if chat_session:
            chat_session.facts = list(facts) if facts else None

    async def update_session_strategy(self, session_id: str, strategy: str | None) -> None:
        """Persist the per-session RAG retrieval strategy override.

        ``strategy=None`` clears the override (orchestrator auto-selects at
        the next RAG call). ``updated_at`` is intentionally NOT bumped:
        strategy changes do not affect session list ordering.
        """
        result = await self.session.execute(
            select(ChatSessionModel).where(ChatSessionModel.id == session_id)
        )
        chat_session = result.scalar_one_or_none()
        if chat_session is not None:
            chat_session.strategy = strategy

    @staticmethod
    def _to_session_dto(model: ChatSessionModel) -> ChatSessionDTO:
        return ChatSessionDTO(
            id=str(model.id),
            user_id=str(model.user_id),
            title=model.title,
            summary=model.summary or None,
            facts=model.facts if isinstance(model.facts, list) else None,
            strategy=model.strategy,
            created_at=_iso(model.created_at),
            updated_at=_iso(model.updated_at),
        )

    @staticmethod
    def _to_message_dto(model: ChatMessageModel) -> ChatMessageDTO:
        return ChatMessageDTO(
            id=str(model.id),
            session_id=str(model.session_id),
            role=model.role,
            content=model.content,
            token_count=int(model.token_count),
            created_at=_iso(model.created_at),
            feedback=model.feedback,
            feedback_reason=model.feedback_reason,
        )


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.isoformat()
