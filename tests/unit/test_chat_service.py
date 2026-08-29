"""Unit tests for ChatService - tests business logic with mocked repository.

These tests exercise ``ChatService`` through its application ports (a fake
``UnitOfWork`` exposing a ``ChatRepositoryPort``), so no SQLAlchemy / Redis /
concrete infrastructure is imported. They assert the same business behavior the
original tests covered (session creation, listing, get/not-found, chat saving
user+assistant messages, streaming events) against the post-clean-architecture
``ChatService`` API (``self._chat_repo`` via the injected UoW, DTO returns).

The service no longer exposes a public ``repo`` attribute (persistence flows
through ``self._uow.chat_repo``); tests therefore inject an in-memory fake UoW
rather than a bare :class:`AsyncMock`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import pytest

from copilot.application.chat.dto import ChatMessageDTO, ChatSessionDTO
from copilot.application.chat.service import SUMMARY_THRESHOLD, ChatService
from copilot.domain.chat.exceptions import SessionNotFoundError


# ---------------------------------------------------------------------------
# In-memory fakes (ports)
# ---------------------------------------------------------------------------
@dataclass
class _StoredMessage:
    dto: ChatMessageDTO
    order: int


class _FakeChatRepo:
    def __init__(self) -> None:
        self._sessions: dict[str, ChatSessionDTO] = {}
        self._messages: dict[str, _StoredMessage] = {}
        self._counter = 0

    async def create_session(self, chat_session: ChatSessionDTO) -> ChatSessionDTO:
        self._sessions[chat_session.id] = chat_session
        return chat_session

    async def get_session(self, session_id: str) -> ChatSessionDTO | None:
        return self._sessions.get(session_id)

    async def list_sessions(
        self, user_id: str, offset: int = 0, limit: int = 20
    ) -> list[ChatSessionDTO]:
        items = [s for s in self._sessions.values() if s.user_id == user_id]
        return items[offset : offset + limit]

    async def delete_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        self._messages = {
            message_id: stored
            for message_id, stored in self._messages.items()
            if stored.dto.session_id != session_id
        }

    async def add_message(self, message: ChatMessageDTO) -> ChatMessageDTO:
        self._counter += 1
        self._messages[message.id] = _StoredMessage(dto=message, order=self._counter)
        return message

    async def get_messages(self, session_id: str, limit: int = 50) -> list[ChatMessageDTO]:
        msgs = [
            m.dto
            for m in sorted(self._messages.values(), key=lambda x: x.order)
            if m.dto.session_id == session_id
        ]
        return msgs[-limit:] if limit < len(msgs) else msgs

    async def get_message_by_id(self, message_id: str) -> ChatMessageDTO | None:
        stored = self._messages.get(message_id)
        return stored.dto if stored else None

    async def get_preceding_user_message(
        self, session_id: str, message_id: str
    ) -> ChatMessageDTO | None:
        target = self._messages.get(message_id)
        if target is None:
            return None
        candidates = [
            m
            for m in sorted(self._messages.values(), key=lambda x: x.order)
            if m.dto.session_id == session_id
            and m.dto.role == "user"
            and m.order < target.order
        ]
        return candidates[-1].dto if candidates else None

    async def update_session_summary(self, session_id: str, summary: str) -> None:
        session = self._sessions.get(session_id)
        if session is not None:
            self._sessions[session_id] = ChatSessionDTO(
                id=session.id,
                user_id=session.user_id,
                title=session.title,
                summary=summary,
                facts=session.facts,
                created_at=session.created_at,
                updated_at=session.updated_at,
            )

    async def update_session_facts(self, session_id: str, facts: list[str]) -> None:
        session = self._sessions.get(session_id)
        if session is not None:
            self._sessions[session_id] = ChatSessionDTO(
                id=session.id,
                user_id=session.user_id,
                title=session.title,
                summary=session.summary,
                facts=list(facts),
                created_at=session.created_at,
                updated_at=session.updated_at,
            )


class _FakeUnitOfWork:
    def __init__(self, chat_repo: _FakeChatRepo) -> None:
        self.chat_repo = chat_repo
        self.commits = 0
        self.rollbacks = 0

    async def __aenter__(self) -> _FakeUnitOfWork:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    async def commit(self) -> None:
        self.commits += 1

    async def rollback(self) -> None:
        self.rollbacks += 1


@dataclass
class _RagResult:
    answer: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    trace_id: str | None = None
    engine: str = "rag"


@dataclass
class _RagEvent:
    type: str
    data: dict[str, Any] = field(default_factory=dict)


class _FakeRagEngine:
    def __init__(
        self,
        result: _RagResult | None = None,
        events: list[_RagEvent] | None = None,
    ) -> None:
        self._result = result
        self._events = events or []

    async def query(
        self, question: str, user_id: str, session_id: str,
        *, strategy_name: str | None = None,
    ) -> _RagResult:
        return self._result or _RagResult(answer="")

    async def stream_query(
        self, question: str, user_id: str, session_id: str,
        *, strategy_name: str | None = None,
    ) -> AsyncIterator[_RagEvent]:
        for ev in self._events:
            yield ev


class _SeqId:
    def __init__(self) -> None:
        self.n = 0

    def new_id(self) -> str:
        self.n += 1
        return f"id-{self.n}"


class _RecordingLlm:
    def __init__(self, response: str) -> None:
        self._response = response

    async def ainvoke(self, prompt: Any, **_: Any) -> str:
        return self._response


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def chat_repo() -> _FakeChatRepo:
    return _FakeChatRepo()


@pytest.fixture
def uow(chat_repo: _FakeChatRepo) -> _FakeUnitOfWork:
    return _FakeUnitOfWork(chat_repo)


@pytest.fixture
def ids() -> _SeqId:
    return _SeqId()


@pytest.fixture
def llm() -> _RecordingLlm:
    return _RecordingLlm("LLM 兜底回复")


class _FakeCache:
    """In-memory ChatCachePort: history + summary + conversation memory."""

    def __init__(self) -> None:
        self.history: dict[str, list[dict[str, str]]] = {}
        self.summaries: dict[str, str] = {}
        self.memories: dict[str, str] = {}
        self.memory_ttls: dict[str, int] = {}

    async def get_history(self, session_id: str):
        return self.history.get(session_id)

    async def set_history(self, session_id: str, history, ttl: int = 3600) -> None:
        self.history[session_id] = list(history)

    async def get_summary(self, session_id: str):
        return self.summaries.get(session_id)

    async def set_summary(self, session_id: str, summary: str, ttl: int = 3600) -> None:
        self.summaries[session_id] = summary

    async def get_conversation_memory(self, session_id: str):
        return self.memories.get(session_id)

    async def set_conversation_memory(self, session_id: str, memory: str, ttl: int = 3600) -> None:
        self.memories[session_id] = memory
        self.memory_ttls[session_id] = ttl


@pytest.fixture
def cache() -> _FakeCache:
    return _FakeCache()


@pytest.fixture
def service(
    uow: _FakeUnitOfWork,
    ids: _SeqId,
    llm: _RecordingLlm,
) -> ChatService:
    return ChatService(
        uow,
        cache=None,
        llm_factory=lambda: llm,
        rag_engine_factory=lambda: _FakeRagEngine(),
        ids=ids,
    )


@pytest.fixture
def sample_session_dto() -> ChatSessionDTO:
    return ChatSessionDTO(id="sess-1", user_id="user123", title="Test Session", summary=None)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestCreateSession:
    async def test_create_session(
        self, service: ChatService, chat_repo: _FakeChatRepo, sample_session_dto: ChatSessionDTO
    ) -> None:
        session = await service.create_session("user123", "Test Session")
        assert session.title == "Test Session"
        assert session.user_id == "user123"
        # Persisted via the repo port.
        assert (await chat_repo.get_session(session.id)) is not None

    async def test_create_session_default_title(self, service: ChatService) -> None:
        session = await service.create_session("user123")
        assert session.title == "New Chat"


class TestListSessions:
    async def test_list_sessions(
        self, service: ChatService, chat_repo: _FakeChatRepo, sample_session_dto: ChatSessionDTO
    ) -> None:
        await chat_repo.create_session(sample_session_dto)
        sessions = await service.list_sessions("user123")
        assert len(sessions) == 1
        assert sessions[0].title == "Test Session"


class TestDeleteSession:
    async def test_delete_owned_session_and_messages(
        self,
        service: ChatService,
        chat_repo: _FakeChatRepo,
        sample_session_dto: ChatSessionDTO,
    ) -> None:
        await chat_repo.create_session(sample_session_dto)
        await chat_repo.add_message(
            ChatMessageDTO(
                id="message-1",
                session_id=sample_session_dto.id,
                role="user",
                content="temporary",
            )
        )

        await service.delete_session_for_user(sample_session_dto.id, "user123")

        assert await chat_repo.get_session(sample_session_dto.id) is None
        assert await chat_repo.get_messages(sample_session_dto.id) == []

    async def test_delete_cross_user_session_is_not_found(
        self,
        service: ChatService,
        chat_repo: _FakeChatRepo,
        sample_session_dto: ChatSessionDTO,
    ) -> None:
        await chat_repo.create_session(sample_session_dto)

        with pytest.raises(SessionNotFoundError):
            await service.delete_session_for_user(sample_session_dto.id, "other-user")

        assert await chat_repo.get_session(sample_session_dto.id) is not None


class TestGetSession:
    async def test_get_session_found(
        self, service: ChatService, chat_repo: _FakeChatRepo, sample_session_dto: ChatSessionDTO
    ) -> None:
        await chat_repo.create_session(sample_session_dto)
        session = await service.get_session(sample_session_dto.id)
        assert session.title == "Test Session"

    async def test_get_session_not_found(self, service: ChatService) -> None:
        with pytest.raises(SessionNotFoundError):
            await service.get_session("nonexistent-id")


class TestChat:
    async def test_chat_saves_messages_and_returns_response(
        self,
        uow: _FakeUnitOfWork,
        chat_repo: _FakeChatRepo,
        ids: _SeqId,
        llm: _RecordingLlm,
    ) -> None:
        session_id = "sess-1"

        # Mock RAG engine returns a usable answer.
        rag = _FakeRagEngine(
            result=_RagResult(
                answer="Mock RAG response",
                sources=[],
                trace_id="test-trace-123",
                engine="langgraph",
            )
        )
        svc = ChatService(
            uow, cache=None, llm_factory=lambda: llm, rag_engine_factory=lambda: rag, ids=ids
        )

        result = await svc.chat(session_id, "Hello", "user123")

        # Should have saved user + assistant messages.
        messages = await chat_repo.get_messages(session_id)
        assert len(messages) == 2
        assert messages[0].role == "user"
        assert messages[0].content == "Hello"
        assert messages[1].role == "assistant"
        assert "Mock RAG response" in messages[1].content

        # Response should contain expected fields.
        assert "message_id" in result
        assert "content" in result
        assert result["session_id"] == session_id
        assert result["trace_id"] == "test-trace-123"
        assert result["engine"] == "langgraph"


class TestStreamChat:
    async def test_stream_chat_yields_events(
        self,
        uow: _FakeUnitOfWork,
        chat_repo: _FakeChatRepo,
        ids: _SeqId,
        llm: _RecordingLlm,
    ) -> None:
        session_id = "sess-1"

        rag = _FakeRagEngine(
            events=[
                _RagEvent("token", {"content": "Hello"}),
                _RagEvent("token", {"content": " world"}),
                _RagEvent("done", {"trace_id": "test-trace-456"}),
            ]
        )
        svc = ChatService(
            uow, cache=None, llm_factory=lambda: llm, rag_engine_factory=lambda: rag, ids=ids
        )

        chunks: list[dict[str, Any]] = []
        async for chunk in svc.stream_chat(session_id, "Hello", "user123"):
            chunks.append(chunk)

        # Should yield token + terminal events.
        assert len(chunks) >= 2
        types = [c["event"] for c in chunks]
        assert "token" in types
        assert types[-1] in ("done", "message_saved")


class TestSummaryThreshold:
    def test_threshold_value(self) -> None:
        assert SUMMARY_THRESHOLD == 20


class TestConversationMemoryInjection:
    """Key facts extracted at compression time are injected as a system prefix."""

    async def test_cache_hit_injects_summary_and_facts(
        self,
        chat_repo: _FakeChatRepo,
        uow: _FakeUnitOfWork,
        ids: _SeqId,
        llm: _RecordingLlm,
        cache: _FakeCache,
    ) -> None:
        cache.history["sess-1"] = [{"role": "user", "content": "问年假"}]
        cache.summaries["sess-1"] = "用户在咨询考勤制度"
        cache.memories["sess-1"] = "用户是财务部"
        svc = ChatService(
            uow,
            cache=cache,
            llm_factory=lambda: llm,
            rag_engine_factory=lambda: _FakeRagEngine(),
            ids=ids,
        )

        history = await svc._get_conversation_history("sess-1")

        assert history[0]["content"] == "[对话摘要] 用户在咨询考勤制度"
        assert history[1]["content"] == "[关键事实] 用户是财务部"
        assert history[2] == {"role": "user", "content": "问年假"}
        assert history[0]["role"] == "system" and history[1]["role"] == "system"

    async def test_db_fallback_injects_facts(
        self,
        chat_repo: _FakeChatRepo,
        uow: _FakeUnitOfWork,
        ids: _SeqId,
        llm: _RecordingLlm,
    ) -> None:
        # No cache -> DB fallback must still inject the durable facts.
        chat_repo._sessions["sess-1"] = ChatSessionDTO(
            id="sess-1",
            user_id="user123",
            title="S",
            summary="用户在咨询考勤制度",
            facts=["用户是财务部", "年假20天"],
        )
        await chat_repo.add_message(
            ChatMessageDTO(id="m1", session_id="sess-1", role="user", content="年假呢")
        )
        svc = ChatService(
            uow, cache=None, llm_factory=lambda: llm,
            rag_engine_factory=lambda: _FakeRagEngine(), ids=ids,
        )

        history = await svc._get_conversation_history("sess-1")

        assert history[0]["content"] == "[对话摘要] 用户在咨询考勤制度"
        assert "财务部" in history[1]["content"] and "年假20天" in history[1]["content"]

    async def test_no_double_injection_on_round_trip(
        self,
        chat_repo: _FakeChatRepo,
        uow: _FakeUnitOfWork,
        ids: _SeqId,
        llm: _RecordingLlm,
        cache: _FakeCache,
    ) -> None:
        # A cached history that ALREADY carries injected prefixes must not get
        # them duplicated (strip-then-prepend idempotency).
        cache.history["sess-1"] = [
            {"role": "system", "content": "[对话摘要] 用户在咨询考勤制度"},
            {"role": "system", "content": "[关键事实] 用户是财务部"},
            {"role": "user", "content": "年假呢"},
        ]
        cache.summaries["sess-1"] = "用户在咨询考勤制度"
        cache.memories["sess-1"] = "用户是财务部"
        svc = ChatService(
            uow, cache=cache, llm_factory=lambda: llm,
            rag_engine_factory=lambda: _FakeRagEngine(), ids=ids,
        )

        history = await svc._get_conversation_history("sess-1")

        system_msgs = [m for m in history if m["role"] == "system"]
        assert len(system_msgs) == 2  # exactly one summary + one facts prefix
        assert history[-1] == {"role": "user", "content": "年假呢"}

    async def test_compression_persists_facts_to_db(
        self,
        chat_repo: _FakeChatRepo,
        uow: _FakeUnitOfWork,
        ids: _SeqId,
        cache: _FakeCache,
    ) -> None:
        llm = _RecordingLlm("用户在咨询考勤制度\n用户是财务部\n年假20天")
        chat_repo._sessions["sess-1"] = ChatSessionDTO(
            id="sess-1", user_id="user123", title="S", summary=None
        )
        history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"}
            for i in range(SUMMARY_THRESHOLD + 2)
        ]
        svc = ChatService(
            uow, cache=cache, llm_factory=lambda: llm,
            rag_engine_factory=lambda: _FakeRagEngine(), ids=ids,
        )

        await svc._compress_history("sess-1", history)

        session = await chat_repo.get_session("sess-1")
        assert session is not None and session.facts is not None
        assert "用户是财务部" in session.facts
        assert cache.memories["sess-1"]  # cache still written for the fast path
        assert cache.memory_ttls["sess-1"] == 86400 * 7
