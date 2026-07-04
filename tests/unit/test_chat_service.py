"""Unit tests for ChatService — tests business logic with mocked repository."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from copilot.application.chat.service import ChatService, SUMMARY_THRESHOLD
from copilot.domain.chat.exceptions import SessionNotFoundError
from copilot.infrastructure.database.models.chat import ChatMessageModel, ChatSessionModel


@pytest.fixture
def mock_session() -> AsyncMock:
    return AsyncMock()


@pytest.fixture
def service(mock_session: AsyncMock) -> ChatService:
    return ChatService(mock_session)


@pytest.fixture
def sample_session() -> ChatSessionModel:
    return ChatSessionModel(
        id=str(uuid4()),
        user_id="user123",
        title="Test Session",
        summary="",
    )


class TestCreateSession:
    async def test_create_session(self, service: ChatService, sample_session: ChatSessionModel) -> None:
        service.repo.create_session = AsyncMock(return_value=sample_session)
        session = await service.create_session("user123", "Test Session")
        assert session.title == "Test Session"
        assert session.user_id == "user123"
        service.repo.create_session.assert_called_once()

    async def test_create_session_default_title(self, service: ChatService) -> None:
        session_id = str(uuid4())
        default_session = ChatSessionModel(id=session_id, user_id="user123", title="New Chat")
        service.repo.create_session = AsyncMock(return_value=default_session)
        session = await service.create_session("user123")
        assert session.title == "New Chat"


class TestListSessions:
    async def test_list_sessions(self, service: ChatService, sample_session: ChatSessionModel) -> None:
        service.repo.list_sessions = AsyncMock(return_value=[sample_session])
        sessions = await service.list_sessions("user123")
        assert len(sessions) == 1
        assert sessions[0].title == "Test Session"


class TestGetSession:
    async def test_get_session_found(self, service: ChatService, sample_session: ChatSessionModel) -> None:
        service.repo.get_session = AsyncMock(return_value=sample_session)
        session = await service.get_session(sample_session.id)
        assert session.title == "Test Session"

    async def test_get_session_not_found(self, service: ChatService) -> None:
        service.repo.get_session = AsyncMock(return_value=None)
        with pytest.raises(SessionNotFoundError):
            await service.get_session("nonexistent-id")


class TestChat:
    @patch("copilot.rag.engines.get_rag_engine")
    async def test_chat_saves_messages_and_returns_response(self, mock_get_engine, service: ChatService) -> None:
        session_id = str(uuid4())

        # Mock RAG engine
        mock_engine = AsyncMock()
        mock_engine.query = AsyncMock(
            return_value=AsyncMock(
                answer="Mock RAG response",
                sources=[],
                faithfulness_score=0.9,
                trace_id="test-trace-123",
                engine="langgraph",
            )
        )
        mock_get_engine.return_value = mock_engine

        # Mock message saving
        saved_messages: list[ChatMessageModel] = []

        async def mock_add_message(msg: ChatMessageModel) -> ChatMessageModel:
            saved_messages.append(msg)
            return msg

        service.repo.add_message = AsyncMock(side_effect=mock_add_message)
        service.repo.get_messages = AsyncMock(return_value=[])

        result = await service.chat(session_id, "Hello", "user123")

        # Should have saved user + assistant messages
        assert len(saved_messages) == 2
        assert saved_messages[0].role == "user"
        assert saved_messages[0].content == "Hello"
        assert saved_messages[1].role == "assistant"
        assert "Mock RAG response" in saved_messages[1].content

        # Response should contain expected fields
        assert "message_id" in result
        assert "content" in result
        assert result["session_id"] == session_id
        assert result["trace_id"] == "test-trace-123"


class TestStreamChat:
    @patch("copilot.rag.engines.get_rag_engine")
    async def test_stream_chat_yields_events(self, mock_get_engine, service: ChatService) -> None:
        session_id = str(uuid4())

        # Mock RAG engine - stream_query yields RAGStreamEvent-like objects
        mock_engine = AsyncMock()

        class MockEvent:
            def __init__(self, event_type: str, data: dict):
                self.type = event_type
                self.data = data

        async def mock_stream(question: str, user_id: str, session_id: str):
            yield MockEvent("token", {"content": "Hello"})
            yield MockEvent("token", {"content": " world"})
            yield MockEvent("done", {"trace_id": "test-trace-456"})

        mock_engine.stream_query = mock_stream
        mock_get_engine.return_value = mock_engine

        service.repo.add_message = AsyncMock(return_value=AsyncMock())

        chunks = []
        async for chunk in service.stream_chat(session_id, "Hello", "user123"):
            chunks.append(chunk)

        # Should yield token + done events
        assert len(chunks) >= 2
        assert chunks[0]["event"] == "token"
        assert chunks[-1]["event"] in ("done", "message_saved")


class TestSummaryThreshold:
    def test_threshold_value(self) -> None:
        assert SUMMARY_THRESHOLD == 20