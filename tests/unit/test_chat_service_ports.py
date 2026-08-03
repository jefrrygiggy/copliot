"""Unit tests for the refactored ChatService (t3, architecture phase).

These tests exercise ``ChatService`` purely through injected ports - an
in-memory fake ``UnitOfWork`` (backed by a fake ``ChatRepositoryPort``), a
fake ``ChatCachePort``, a fake RAG engine and a deterministic ID generator.
No SQLAlchemy, no Redis, no concrete infrastructure is imported. This is the
clean-architecture acceptance criterion: the service is unit-testable with
pure in-memory fakes.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import pytest

from copilot.application.chat.dto import ChatMessageDTO, ChatSessionDTO
from copilot.application.chat.service import (
    SUMMARY_THRESHOLD,
    ChatService,
    FeedbackResult,
)
from copilot.domain.chat.exceptions import SessionNotFoundError


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
@dataclass
class _StoredMessage:
    dto: ChatMessageDTO
    order: int  # insertion order, used to emulate created_at ordering


class _FakeChatRepo:
    """In-memory ChatRepositoryPort for unit tests."""

    def __init__(self) -> None:
        self._sessions: dict[str, ChatSessionDTO] = {}
        self._messages: dict[str, _StoredMessage] = {}
        self._counter = 0
        self.summaries: dict[str, str] = {}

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

    async def count_sessions(self, user_id: str) -> int:
        return sum(1 for s in self._sessions.values() if s.user_id == user_id)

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
        self.summaries[session_id] = summary


class _FakeCache:
    def __init__(self) -> None:
        self.history: dict[str, list[dict[str, str]]] = {}
        self.summaries: dict[str, str] = {}
        self.memory: dict[str, str] = {}
        self.set_calls: list[tuple[str, list[dict[str, str]]]] = []

    async def get_history(self, session_id: str) -> list[dict[str, str]] | None:
        # Return a defensive copy: a real Redis-backed cache deserializes a
        # fresh list on every read, so callers mutating the result must not
        # mutate the stored cache state.
        hist = self.history.get(session_id)
        return [dict(m) for m in hist] if hist is not None else None

    async def set_history(
        self, session_id: str, history: list[dict[str, str]], ttl: int = 3600
    ) -> None:
        self.history[session_id] = list(history)
        self.set_calls.append((session_id, list(history)))

    async def get_summary(self, session_id: str) -> str | None:
        return self.summaries.get(session_id)

    async def set_summary(self, session_id: str, summary: str, ttl: int = 3600) -> None:
        self.summaries[session_id] = summary

    async def set_conversation_memory(
        self, session_id: str, memory: str, ttl: int = 3600
    ) -> None:
        self.memory[session_id] = memory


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
        raise_on_query: bool = False,
    ) -> None:
        self._result = result
        self._events = events or []
        self.raise_on_query = raise_on_query
        self.closed = False

    async def query(
        self, question: str, user_id: str, session_id: str,
        *, strategy_name: str | None = None,
    ) -> _RagResult:
        if self.raise_on_query:
            raise RuntimeError("rag unavailable")
        return self._result or _RagResult(answer="", trace_id=None)

    async def stream_query(
        self, question: str, user_id: str, session_id: str,
        *, strategy_name: str | None = None,
    ) -> AsyncIterator[_RagEvent]:
        try:
            for ev in self._events:
                yield ev
        finally:
            self.closed = True


class _SeqId:
    def __init__(self) -> None:
        self.n = 0

    def new_id(self) -> str:
        self.n += 1
        return f"id-{self.n}"


class _RecordingLlm:
    """Fake LLM recording the prompt and returning a canned string."""

    def __init__(self, response: str) -> None:
        self._response = response
        self.prompts: list[Any] = []

    async def ainvoke(self, prompt: Any, **_: Any) -> str:
        self.prompts.append(prompt)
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


def _seed_session(repo: _FakeChatRepo, user_id: str = "user1") -> ChatSessionDTO:
    return ChatSessionDTO(id="sess-1", user_id=user_id, title="T", summary=None)


# ---------------------------------------------------------------------------
# Session use cases
# ---------------------------------------------------------------------------
class TestCreateSession:
    async def test_create_session_returns_dto(self, service: ChatService, chat_repo: _FakeChatRepo) -> None:
        dto = await service.create_session("user1", "New Chat")
        assert isinstance(dto, ChatSessionDTO)
        assert dto.user_id == "user1"
        assert dto.title == "New Chat"
        assert dto.id == "id-1"
        # Persisted via the repo port.
        assert (await chat_repo.get_session("id-1")) is not None

    async def test_default_title(self, service: ChatService) -> None:
        dto = await service.create_session("user1")
        assert dto.title == "New Chat"


class TestListAndGetSession:
    async def test_list_sessions(self, service: ChatService) -> None:
        await service.create_session("user1")
        sessions = await service.list_sessions("user1")
        assert len(sessions) == 1

    async def test_get_session_found(self, service: ChatService, chat_repo: _FakeChatRepo) -> None:
        await chat_repo.create_session(_seed_session(chat_repo))
        session = await service.get_session("sess-1")
        assert session.id == "sess-1"

    async def test_get_session_not_found(self, service: ChatService) -> None:
        with pytest.raises(SessionNotFoundError):
            await service.get_session("missing")

    async def test_get_session_for_user_owner(self, service: ChatService, chat_repo: _FakeChatRepo) -> None:
        await chat_repo.create_session(_seed_session(chat_repo, "user1"))
        session = await service.get_session_for_user("sess-1", "user1")
        assert session.id == "sess-1"

    async def test_get_session_for_user_cross_user_is_not_found(
        self, service: ChatService, chat_repo: _FakeChatRepo
    ) -> None:
        await chat_repo.create_session(_seed_session(chat_repo, "user1"))
        # Cross-user access must raise SessionNotFoundError (not a 403 leak).
        with pytest.raises(SessionNotFoundError):
            await service.get_session_for_user("sess-1", "other-user")

    async def test_get_session_for_user_missing(self, service: ChatService) -> None:
        with pytest.raises(SessionNotFoundError):
            await service.get_session_for_user("missing", "user1")


# ---------------------------------------------------------------------------
# chat() use case
# ---------------------------------------------------------------------------
class TestChat:
    async def test_chat_saves_user_and_assistant_messages(
        self,
        uow: _FakeUnitOfWork,
        chat_repo: _FakeChatRepo,
        ids: _SeqId,
        llm: _RecordingLlm,
    ) -> None:
        rag = _FakeRagEngine(result=_RagResult(answer="RAG 答案", trace_id="tr-1", engine="langgraph"))
        svc = ChatService(
            uow, cache=None, llm_factory=lambda: llm, rag_engine_factory=lambda: rag, ids=ids
        )
        result = await svc.chat("sess-1", "Hello", "user1")

        messages = await chat_repo.get_messages("sess-1")
        assert [m.role for m in messages] == ["user", "assistant"]
        assert messages[0].content == "Hello"
        assert "RAG 答案" in messages[1].content

        assert result["message_id"] == messages[1].id
        assert result["content"] == "RAG 答案"
        assert result["session_id"] == "sess-1"
        assert result["trace_id"] == "tr-1"
        assert result["engine"] == "langgraph"
        assert result["sources"] == []

    async def test_chat_falls_back_to_llm_when_rag_returns_empty(
        self,
        uow: _FakeUnitOfWork,
        chat_repo: _FakeChatRepo,
        ids: _SeqId,
        llm: _RecordingLlm,
    ) -> None:
        # RAG returns an empty answer.
        rag = _FakeRagEngine(result=_RagResult(answer="   ", trace_id=None, engine="rag"))
        svc = ChatService(
            uow, cache=None, llm_factory=lambda: llm, rag_engine_factory=lambda: rag, ids=ids
        )
        result = await svc.chat("sess-1", "Hello", "user1")
        assert result["engine"] == "llm_fallback"
        assert result["content"] == "LLM 兜底回复"

    async def test_chat_falls_back_when_rag_raises(
        self,
        uow: _FakeUnitOfWork,
        chat_repo: _FakeChatRepo,
        ids: _SeqId,
        llm: _RecordingLlm,
    ) -> None:
        rag = _FakeRagEngine(raise_on_query=True)
        svc = ChatService(
            uow, cache=None, llm_factory=lambda: llm, rag_engine_factory=lambda: rag, ids=ids
        )
        result = await svc.chat("sess-1", "Hello", "user1")
        assert result["engine"] == "llm_fallback"

    async def test_chat_uses_ids_port_for_message_ids(
        self,
        uow: _FakeUnitOfWork,
        chat_repo: _FakeChatRepo,
        llm: _RecordingLlm,
    ) -> None:
        ids = _SeqId()
        rag = _FakeRagEngine(result=_RagResult(answer="ok"))
        svc = ChatService(
            uow, cache=None, llm_factory=lambda: llm, rag_engine_factory=lambda: rag, ids=ids
        )
        await svc.chat("sess-1", "Hello", "user1")
        messages = await chat_repo.get_messages("sess-1")
        # First id is the user message (id-1), second the assistant (id-2).
        assert messages[0].id == "id-1"
        assert messages[1].id == "id-2"

    async def test_chat_caches_messages_when_cache_provided(
        self,
        uow: _FakeUnitOfWork,
        chat_repo: _FakeChatRepo,
        ids: _SeqId,
        llm: _RecordingLlm,
    ) -> None:
        cache = _FakeCache()
        rag = _FakeRagEngine(result=_RagResult(answer="ok"))
        svc = ChatService(
            uow, cache=cache, llm_factory=lambda: llm, rag_engine_factory=lambda: rag, ids=ids
        )
        await svc.chat("sess-1", "Hello", "user1")
        # Both user and assistant messages appended to the history cache.
        cached = cache.history["sess-1"]
        assert cached[0]["role"] == "user"
        assert cached[1]["role"] == "assistant"


# ---------------------------------------------------------------------------
# stream_chat() use case
# ---------------------------------------------------------------------------
class TestStreamChat:
    async def test_approval_event_is_persisted_and_does_not_fall_back_to_llm(
        self,
        uow: _FakeUnitOfWork,
        chat_repo: _FakeChatRepo,
        ids: _SeqId,
        llm: _RecordingLlm,
    ) -> None:
        class Recorder:
            calls: list[dict[str, Any]] = []

            async def create_pending(self, **kwargs: Any):
                self.calls.append(kwargs)
                return type("Approval", (), {"id": "approval-1", "status": "pending"})()

        recorder = Recorder()
        rag = _FakeRagEngine(
            events=[
                _RagEvent("approval_required", {"tool_name": "delete_document"}),
                _RagEvent("done", {"trace_id": None}),
            ]
        )
        svc = ChatService(
            uow,
            cache=None,
            llm_factory=lambda: llm,
            rag_engine_factory=lambda: rag,
            ids=ids,
            approval_request_recorder=recorder,
        )

        chunks = [chunk async for chunk in svc.stream_chat("sess-1", "delete it", "user1")]
        approval_event = next(chunk for chunk in chunks if chunk["event"] == "approval_required")
        assert approval_event["data"]["approval_id"] == "approval-1"
        assert recorder.calls[0]["payload"]["tool_name"] == "delete_document"
        assert not any(chunk["event"] == "rag_degraded" for chunk in chunks)
        messages = await chat_repo.get_messages("sess-1")
        assert "等待管理员审批" in messages[-1].content
        assert uow.commits == 1

    async def test_closing_stream_closes_rag_generator_without_committing(
        self,
        uow: _FakeUnitOfWork,
        chat_repo: _FakeChatRepo,
        ids: _SeqId,
        llm: _RecordingLlm,
    ) -> None:
        rag = _FakeRagEngine(
            events=[
                _RagEvent("token", {"content": "partial"}),
                _RagEvent("token", {"content": " answer"}),
            ]
        )
        svc = ChatService(
            uow, cache=None, llm_factory=lambda: llm, rag_engine_factory=lambda: rag, ids=ids
        )

        stream = svc.stream_chat("sess-1", "Hi", "user1")
        first = await stream.__anext__()
        assert first["event"] == "token"
        await stream.aclose()

        assert rag.closed is True
        assert uow.commits == 0
        messages = await chat_repo.get_messages("sess-1")
        assert [message.role for message in messages] == ["user"]

    async def test_stream_chat_yields_token_and_message_saved(
        self,
        uow: _FakeUnitOfWork,
        chat_repo: _FakeChatRepo,
        ids: _SeqId,
        llm: _RecordingLlm,
    ) -> None:
        events = [
            _RagEvent("token", {"content": "Hel"}),
            _RagEvent("token", {"content": "lo"}),
            _RagEvent("done", {"trace_id": "trace-9"}),
        ]
        rag = _FakeRagEngine(events=events)
        svc = ChatService(
            uow, cache=None, llm_factory=lambda: llm, rag_engine_factory=lambda: rag, ids=ids
        )

        chunks: list[dict[str, Any]] = []
        async for chunk in svc.stream_chat("sess-1", "Hi", "user1"):
            chunks.append(chunk)

        types = [c["event"] for c in chunks]
        assert "token" in types
        assert types[-1] == "message_saved"
        # Assistant message persisted with the joined answer.
        messages = await chat_repo.get_messages("sess-1")
        assert any(m.role == "assistant" and m.content == "Hello" for m in messages)
        # UOW committed exactly once at the end of the stream.
        assert uow.commits == 1

    async def test_stream_chat_falls_back_to_llm(
        self,
        uow: _FakeUnitOfWork,
        chat_repo: _FakeChatRepo,
        ids: _SeqId,
        llm: _RecordingLlm,
    ) -> None:
        # RAG yields no usable tokens -> LLM fallback path.
        rag = _FakeRagEngine(events=[])
        svc = ChatService(
            uow, cache=None, llm_factory=lambda: llm, rag_engine_factory=lambda: rag, ids=ids
        )

        chunks: list[dict[str, Any]] = []
        async for chunk in svc.stream_chat("sess-1", "Hi", "user1"):
            chunks.append(chunk)

        types = [c["event"] for c in chunks]
        assert "token" in types
        assert "message_saved" in types
        messages = await chat_repo.get_messages("sess-1")
        assert any(m.role == "assistant" and m.content == "LLM 兜底回复" for m in messages)
        assert uow.commits == 1


# ---------------------------------------------------------------------------
# submit_feedback() use case
# ---------------------------------------------------------------------------
class TestSubmitFeedback:
    async def test_submit_feedback_returns_preceding_question(
        self,
        uow: _FakeUnitOfWork,
        chat_repo: _FakeChatRepo,
        ids: _SeqId,
        llm: _RecordingLlm,
    ) -> None:
        # Seed a session owned by user1.
        await chat_repo.create_session(_seed_session(chat_repo, "user1"))
        # user question then assistant answer.
        await chat_repo.add_message(
            ChatMessageDTO(id="m-user", session_id="sess-1", role="user", content="什么是RAG?")
        )
        assistant_msg = await chat_repo.add_message(
            ChatMessageDTO(id="m-asst", session_id="sess-1", role="assistant", content="RAG 是...")
        )

        svc = ChatService(uow, ids=ids, llm_factory=lambda: llm)
        result = await svc.submit_feedback(
            assistant_msg.id, "negative", user_id="user1"
        )

        assert isinstance(result, FeedbackResult)
        assert result.message_id == "m-asst"
        assert result.session_id == "sess-1"
        assert result.sentiment == "negative"
        assert result.question == "什么是RAG?"

    async def test_submit_feedback_no_preceding_question(
        self,
        uow: _FakeUnitOfWork,
        chat_repo: _FakeChatRepo,
        ids: _SeqId,
        llm: _RecordingLlm,
    ) -> None:
        await chat_repo.create_session(_seed_session(chat_repo, "user1"))
        assistant_msg = await chat_repo.add_message(
            ChatMessageDTO(id="m-asst", session_id="sess-1", role="assistant", content="hi")
        )
        svc = ChatService(uow, ids=ids, llm_factory=lambda: llm)
        result = await svc.submit_feedback(assistant_msg.id, "positive", user_id="user1")
        assert result.question == "（未找到原始问题）"
        assert result.sentiment == "positive"

    async def test_submit_feedback_unknown_message(
        self, service: ChatService
    ) -> None:
        with pytest.raises(SessionNotFoundError):
            await service.submit_feedback("nope", "negative", user_id="user1")

    async def test_submit_feedback_cross_user_denied(
        self,
        uow: _FakeUnitOfWork,
        chat_repo: _FakeChatRepo,
        ids: _SeqId,
        llm: _RecordingLlm,
    ) -> None:
        await chat_repo.create_session(_seed_session(chat_repo, "user1"))
        await chat_repo.add_message(
            ChatMessageDTO(id="m-user", session_id="sess-1", role="user", content="q")
        )
        assistant_msg = await chat_repo.add_message(
            ChatMessageDTO(id="m-asst", session_id="sess-1", role="assistant", content="a")
        )
        svc = ChatService(uow, ids=ids, llm_factory=lambda: llm)
        with pytest.raises(SessionNotFoundError):
            await svc.submit_feedback(assistant_msg.id, "negative", user_id="other")


# ---------------------------------------------------------------------------
# Compression
# ---------------------------------------------------------------------------
class TestCompression:
    async def test_compress_history_updates_summary(
        self,
        uow: _FakeUnitOfWork,
        chat_repo: _FakeChatRepo,
        ids: _SeqId,
        llm: _RecordingLlm,
    ) -> None:
        cache = _FakeCache()
        rag = _FakeRagEngine(result=_RagResult(answer="ok"))
        svc = ChatService(
            uow, cache=cache, llm_factory=lambda: llm, rag_engine_factory=lambda: rag, ids=ids
        )
        # Build a history long enough to exceed SUMMARY_THRESHOLD without
        # actually exceeding it in chat() (we call _compress_history directly).
        history = [{"role": "user", "content": str(i)} for i in range(SUMMARY_THRESHOLD + 5)]
        await svc._compress_history("sess-1", history)
        assert chat_repo.summaries["sess-1"] == "LLM 兜底回复"
        assert cache.summaries["sess-1"] == "LLM 兜底回复"
        # Most recent 10 turns retained in history cache.
        assert len(cache.history["sess-1"]) == 10


def test_summary_threshold_constant() -> None:
    assert SUMMARY_THRESHOLD == 20
