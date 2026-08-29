"""Chat application service.

Clean-architecture refactor: depends only on application ports
(``UnitOfWork``, ``ChatRepositoryPort``, ``ChatCachePort``,
``IDGeneratorPort``) and DTOs. It never imports SQLAlchemy, ORM models, the
concrete ``ChatRepository``, ``redis_client``, ``get_chat_llm`` or
``get_rag_engine`` at module import time. Concrete infrastructure is wired only
inside the lazy default factories (and only when no port is injected).

Methods return ``ChatSessionDTO`` / ``ChatMessageDTO`` (or the existing plain
dict shape for ``chat()`` / SSE events for ``stream_chat()``) so the API layer
can serialize without ever touching ORM objects.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import uuid4

from copilot.application.chat.dto import ChatMessageDTO, ChatSessionDTO
from copilot.application.ports import (
    AuditRecorderPort,
    ChatCachePort,
    ChatRepositoryPort,
    IDGeneratorPort,
    KnowledgeGapRecorderPort,
    UnitOfWork,
)
from copilot.domain.auth.value_objects import SecurityContext
from copilot.domain.chat.exceptions import SessionNotFoundError

SUMMARY_THRESHOLD = 20  # 超过 20 轮触发摘要压缩

# Prefixes injected by _get_conversation_history. Stripped before re-adding so
# a history read -> inject -> persist -> read round-trip never duplicates them.
_INJECTED_PREFIXES = ("[对话摘要]", "[关键事实]")


def _strip_injected_prefixes(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove leading injected system prefixes (idempotent re-injection)."""
    while history and history[0].get("role") == "system" and any(
        str(history[0].get("content", "")).startswith(p) for p in _INJECTED_PREFIXES
    ):
        history = history[1:]
    return history


def _build_memory_prefix(
    summary: str | None, memory: str | None
) -> list[dict[str, str]]:
    """Build the system prefix messages for summary + key facts."""
    prefix: list[dict[str, str]] = []
    if summary:
        prefix.append({"role": "system", "content": f"[对话摘要] {summary}"})
    if memory:
        prefix.append({"role": "system", "content": f"[关键事实] {memory}"})
    return prefix

logger = logging.getLogger(__name__)


class ApprovalRequestRecorderPort(Protocol):
    async def create_pending(
        self,
        *,
        session_id: str,
        requester_id: str,
        tenant_id: str,
        question: str,
        payload: dict[str, Any],
    ) -> Any: ...


@dataclass(frozen=True)
class FeedbackResult:
    """Outcome of a feedback submission (owned by the chat use case).

    The router / a dedicated use case orchestrates audit logging, knowledge-gap
    creation and metric increments based on this result; the service itself
    only performs message lookup, ownership enforcement and the lookup of the
    preceding user question.
    """

    message_id: str
    session_id: str
    question: str
    sentiment: str
    answer: str = ""
    reason: str | None = None
    gap_created: bool = False


def _default_llm_factory() -> Any:
    """Lazy default LLM factory importing concrete infra only when called."""
    from copilot.infrastructure.langchain.llm import get_chat_llm

    return get_chat_llm(streaming=True)


def _default_rag_engine_factory() -> Any:
    """Lazy default RAG engine factory importing concrete infra only when called.

    Returns ``Any`` (rather than ``RagEnginePort``) because the concrete
    ``RAGEngine`` declares ``stream_query`` as ``async def`` (returning a
    coroutine resolving to an async iterator) while the structural port
    declares a non-async ``def -> AsyncIterator``. Both are valid async
    generators at runtime; the looser annotation keeps the default factory
    free of a static-typing conflict owned by the port definition.
    """
    from copilot.rag.engines import get_rag_engine

    return get_rag_engine()


def _default_id_factory() -> IDGeneratorPort:
    """Lazy default ID generator backed by :func:`uuid.uuid4`."""
    import uuid

    class _UuidGenerator:
        def new_id(self) -> str:
            return str(uuid.uuid4())

    return _UuidGenerator()


def _extract_text(response: Any) -> str:
    """Best-effort plain-text extraction from an LLM response.

    Delegates to the shared infra helper when available, otherwise falls back
    to a minimal local extraction so the service never hard-imports the LLM
    module at import time.
    """
    try:
        from copilot.infrastructure.langchain.llm import extract_text

        return extract_text(response)
    except Exception:
        content = getattr(response, "content", response)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
            return "".join(parts)
        return str(content)


class ChatService:
    """Application service orchestrating chat sessions, messages and feedback.

    All persistence flows through ``self._uow.chat_repo`` (a
    ``ChatRepositoryPort``); caching through ``self._cache`` (a
    ``ChatCachePort`` or ``None`` to disable caching); RAG retrieval through
    ``self._rag_engine_factory()``; LLM calls through ``self._llm_factory()``;
    and ID generation through ``self._ids.new_id()``.
    """

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        cache: ChatCachePort | None = None,
        llm_factory: Callable[[], Any] | None = None,
        rag_engine_factory: Callable[[], Any] | None = None,
        ids: IDGeneratorPort | None = None,
        audit_recorder: AuditRecorderPort | None = None,
        gap_recorder: KnowledgeGapRecorderPort | None = None,
        gap_counter: Callable[[str], None] | None = None,
        approval_request_recorder: ApprovalRequestRecorderPort | None = None,
    ) -> None:
        self._uow = self._as_uow(uow)
        self._cache = cache
        self._llm_factory = llm_factory or _default_llm_factory
        self._rag_engine_factory = rag_engine_factory or _default_rag_engine_factory
        self._ids = ids or _default_id_factory()
        self._audit_recorder = audit_recorder
        self._gap_recorder = gap_recorder
        self._gap_counter = gap_counter
        self._approval_request_recorder = approval_request_recorder

    async def _tenant_corpus_version(self, tenant_id: str) -> str | None:
        """Resolve the transactional cache generation when the UoW supports it."""
        try:
            repo = self._uow.document_repo
            getter = getattr(repo, "get_corpus_version", None)
        except (AttributeError, RuntimeError):
            return None
        if not callable(getter):
            return None
        try:
            value = await getter(tenant_id)
        except Exception:
            logger.warning("tenant corpus version lookup failed", exc_info=True)
            # A unique generation is a safe cache bypass during a DB/version
            # lookup outage: the answer is still produced, but no stale entry
            # can be read and the one-shot write will never be reused.
            return f"unavailable-{uuid4()}"
        return str(value) if isinstance(value, (int, str)) else None

    @staticmethod
    def _as_uow(uow_or_session: Any) -> UnitOfWork:
        """Coerce a UoW or a bare AsyncSession into a UnitOfWork.

        Application services program against :class:`UnitOfWork`. Modernized
        routers pass a real UoW (wired via :func:`copilot.dependencies.get_uow`);
        security / boundary tests that hand ``ChatService`` a bare
        :class:`~sqlalchemy.ext.asyncio.AsyncSession` are wrapped in the
        infrastructure :class:`SessionUnitOfWork` so the service never opens a
        second transaction and never touches ``session.chat_repo`` on a raw
        AsyncSession (which would raise AttributeError). Mirrors
        :meth:`DocumentService._as_uow`. The wrapping lives in ``infrastructure``
        (imported lazily here) so this application service module imports no
        concrete repository at module top-level.
        """
        if hasattr(uow_or_session, "chat_repo"):
            return uow_or_session  # type: ignore[no-any-return]
        from copilot.infrastructure.database.session_unit_of_work import (
            SessionUnitOfWork,
        )

        return SessionUnitOfWork(uow_or_session)

    @property
    def _chat_repo(self) -> ChatRepositoryPort:
        return self._uow.chat_repo

    async def create_session(
        self, user_id: str, title: str = "New Chat", *,
        strategy: str | None = None,
    ) -> ChatSessionDTO:
        session_id = self._ids.new_id()
        dto = ChatSessionDTO(
            id=session_id,
            user_id=user_id,
            title=title,
            strategy=strategy,
            summary=None,
            created_at=None,
            updated_at=None,
        )
        return await self._chat_repo.create_session(dto)

    async def list_sessions(
        self, user_id: str, offset: int = 0, limit: int = 20
    ) -> list[ChatSessionDTO]:
        return await self._chat_repo.list_sessions(user_id, offset, limit)

    async def get_session(self, session_id: str) -> ChatSessionDTO:
        chat_session = await self._chat_repo.get_session(session_id)
        if not chat_session:
            raise SessionNotFoundError(f"Session {session_id} not found")
        return chat_session

    async def get_session_for_user(
        self, session_id: str, user_id: str
    ) -> ChatSessionDTO:
        """Return the session only if ``user_id`` owns it.

        Cross-user access raises ``SessionNotFoundError`` (not a 403) so the
        API cannot be used to enumerate which session IDs exist. Admins with
        the observability permission still hit the same not-found path here:
        admin observation is for traces, not for reading another user's chat
        session contents.
        """
        chat_session = await self._chat_repo.get_session(session_id)
        if not chat_session or str(chat_session.user_id) != str(user_id):
            raise SessionNotFoundError(f"Session {session_id} not found")
        return chat_session

    async def get_messages_for_user(
        self, session_id: str, user_id: str, limit: int = 50
    ) -> list[ChatMessageDTO]:
        """Return messages only after applying the session ownership boundary."""
        await self.get_session_for_user(session_id, user_id)
        return await self._chat_repo.get_messages(session_id, limit)

    async def delete_session_for_user(self, session_id: str, user_id: str) -> None:
        """Delete an owned conversation without revealing cross-user sessions."""
        await self.get_session_for_user(session_id, user_id)
        await self._chat_repo.delete_session(session_id)

    async def update_session_strategy(
        self, session_id: str, user_id: str, strategy: str | None,
    ) -> None:
        """Set/clear the per-session RAG retrieval strategy override.

        Reuses :meth:`get_session_for_user` for owner-only enforcement
        (cross-user access surfaces as ``SessionNotFoundError`` -> 404,
        never 403). ``strategy=None`` clears the override so the orchestrator
        auto-selects at the next RAG call. ``updated_at`` is intentionally
        NOT bumped: strategy changes do not affect session list ordering.
        """
        await self.get_session_for_user(session_id, user_id)
        await self._chat_repo.update_session_strategy(session_id, strategy)

    async def chat(
        self,
        session_id: str,
        message: str,
        user_id: str,
        *,
        security_context: SecurityContext | None = None,
        latency_budget: str = "normal",
    ) -> dict[str, Any]:
        # 1. Get prior conversation history (cache or DB) BEFORE persisting
        #    the new user message. Fetching first avoids double-caching the
        #    user message: ``_get_conversation_history`` seeds the cache from
        #    DB when the cache is cold, and ``_cache_message`` appends only
        #    the messages saved in this turn (user + assistant).
        history = await self._get_conversation_history(session_id)

        # 2. Save user message
        user_msg = await self._chat_repo.add_message(
            ChatMessageDTO(
                id=self._ids.new_id(),
                session_id=session_id,
                role="user",
                content=message,
                token_count=0,
                created_at=None,
            )
        )

        # 3. Check if summary compression is needed
        if len(history) > SUMMARY_THRESHOLD:
            await self._compress_history(session_id, history)

        # 4. Try RAG engine, fall back to direct LLM
        assistant_content = ""
        sources: list[dict[str, Any]] = []
        trace_id: str | None = None
        engine_name = "llm_fallback"
        faithfulness_score = 0.0
        approval_id: str | None = None

        try:
            from asyncio import wait_for

            # Per-session RAG retrieval strategy override (None = auto).
            session = await self._chat_repo.get_session(session_id)
            strategy_name = session.strategy if session else None

            engine = self._rag_engine_factory()
            security_kwargs: dict[str, Any] = {}
            if security_context is not None:
                security_kwargs = {
                    "tenant_id": security_context.tenant_id,
                    "acl_fingerprint": security_context.acl_fingerprint(),
                    "security_context_snapshot": {
                        "user_id": security_context.user_id,
                        "tenant_id": security_context.tenant_id,
                        "department_id": security_context.department_id,
                        "roles": list(security_context.roles),
                        "permissions": list(security_context.permissions),
                        "accessible_document_ids": list(security_context.accessible_document_ids),
                        "is_admin": security_context.is_admin,
                    },
                }
                corpus_version = await self._tenant_corpus_version(
                    security_context.tenant_id
                )
                if corpus_version is not None:
                    security_kwargs["corpus_version"] = corpus_version
            if latency_budget != "normal":
                security_kwargs["latency_budget"] = latency_budget
            rag_result = await wait_for(
                engine.query(
                    question=message,
                    user_id=user_id,
                    session_id=session_id,
                    strategy_name=strategy_name,
                    **security_kwargs,
                ),
                timeout=60.0,
            )
            assistant_content = getattr(rag_result, "answer", "") or ""
            sources = getattr(rag_result, "sources", []) or []
            trace_id = getattr(rag_result, "trace_id", None)
            engine_name = getattr(rag_result, "engine", "") or "rag"
            faithfulness_score = getattr(rag_result, "faithfulness_score", 0.0)
            pending_approval = (getattr(rag_result, "metadata", {}) or {}).get(
                "pending_approval"
            )
            if isinstance(pending_approval, dict):
                if self._approval_request_recorder is not None:
                    approval = await self._approval_request_recorder.create_pending(
                        session_id=session_id,
                        requester_id=user_id,
                        tenant_id=security_context.tenant_id if security_context else "default",
                        question=message,
                        payload=pending_approval,
                    )
                    approval_id = approval.id
                assistant_content = (
                    "⏸️ 该请求包含高风险操作，已暂停并等待管理员审批。审批完成后结果会自动回传。"
                )

            # Check if answer is usable
            if not assistant_content.strip() or assistant_content.strip().lower() in (
                "empty response",
                "none",
            ):
                assistant_content = ""
        except Exception:
            logger.warning(
                "RAG query failed, falling back to direct LLM",
                exc_info=True,
                extra={"session_id": session_id, "user_id": user_id},
            )
            assistant_content = ""

        # Fallback to direct LLM if RAG returned nothing or errored. This is a
        # degraded path: the answer has no knowledge-base grounding, so it is
        # flagged (``degraded=True``) for the UI to distinguish from a grounded
        # RAG answer, and faithfulness stays 0.0 (no source to score against).
        rag_failed = not assistant_content
        if rag_failed:
            logger.info(
                "RAG returned no usable answer, using direct LLM fallback",
                extra={"session_id": session_id, "user_id": user_id, "engine": engine_name},
            )
            try:
                llm = self._llm_factory()
                system_msg = (
                    "你是一个专业的企业知识助手。请用中文回答用户的问题。"
                    "如果没有相关知识，请礼貌地说明并给出一般性建议。"
                    "回答要简洁、专业，控制在 200 字以内。"
                )
                from langchain_core.messages import HumanMessage, SystemMessage

                response = await llm.ainvoke(
                    [SystemMessage(content=system_msg), HumanMessage(content=message)]
                )
                assistant_content = _extract_text(response)
                engine_name = "llm_fallback"
            except Exception as e:
                logger.warning("Direct LLM fallback also failed: %s", e, exc_info=True)
                assistant_content = f"抱歉，服务暂时不可用。错误：{str(e)[:80]}"

        # 5. Save assistant message
        assistant_msg = await self._chat_repo.add_message(
            ChatMessageDTO(
                id=self._ids.new_id(),
                session_id=session_id,
                role="assistant",
                content=assistant_content,
                token_count=0,
                created_at=None,
            )
        )

        # 6. Update cache with the two messages saved this turn.
        await self._cache_message(session_id, user_msg)
        await self._cache_message(session_id, assistant_msg)

        return {
            "message_id": str(assistant_msg.id),
            "content": assistant_content,
            "session_id": session_id,
            "sources": sources,
            "trace_id": trace_id,
            "engine": engine_name,
            # Surface degradation so the UI can mark ungrounded answers.
            "degraded": rag_failed,
            # Faithfulness from the RAG result; 0.0 on the fallback path.
            "faithfulness": faithfulness_score,
            "approval_id": approval_id,
        }

    async def stream_chat(
        self,
        session_id: str,
        message: str,
        user_id: str,
        *,
        security_context: SecurityContext | None = None,
        latency_budget: str = "normal",
    ) -> AsyncIterator[dict[str, Any]]:
        """SSE streaming output with structured RAG pipeline events.

        Attempts RAG retrieval first; if the RAG engine fails (e.g. embedding
        model unavailable), falls back to a direct LLM conversation so the
        chat always returns a useful response.

        The transaction commit is owned by the UOW: this generator calls
        ``self._uow.commit()`` once after the assistant message has been
        persisted, before yielding the final ``message_saved`` event. The
        router owns the UOW lifecycle (enter/exit) around this generator.
        """
        # Save user message
        user_msg = await self._chat_repo.add_message(
            ChatMessageDTO(
                id=self._ids.new_id(),
                session_id=session_id,
                role="user",
                content=message,
                token_count=0,
                created_at=None,
            )
        )
        await self._cache_message(session_id, user_msg)

        # Try RAG engine first
        answer_parts: list[str] = []
        final_trace_id: str | None = None
        rag_success = False
        approval_pending = False

        try:
            from asyncio import wait_for

            # Per-session RAG retrieval strategy override (None = auto).
            session = await self._chat_repo.get_session(session_id)
            strategy_name = session.strategy if session else None

            engine = self._rag_engine_factory()
            security_kwargs: dict[str, Any] = {}
            if security_context is not None:
                security_kwargs = {
                    "tenant_id": security_context.tenant_id,
                    "acl_fingerprint": security_context.acl_fingerprint(),
                    "security_context_snapshot": {
                        "user_id": security_context.user_id,
                        "tenant_id": security_context.tenant_id,
                        "department_id": security_context.department_id,
                        "roles": list(security_context.roles),
                        "permissions": list(security_context.permissions),
                        "accessible_document_ids": list(security_context.accessible_document_ids),
                        "is_admin": security_context.is_admin,
                    },
                }
                corpus_version = await self._tenant_corpus_version(
                    security_context.tenant_id
                )
                if corpus_version is not None:
                    security_kwargs["corpus_version"] = corpus_version
            if latency_budget != "normal":
                security_kwargs["latency_budget"] = latency_budget

            # Keep a direct reference to the concrete engine iterator. This is
            # important for cancellation: closing a wrapper generator does not
            # reliably close the iterator currently paused at its ``yield``.
            agen = engine.stream_query(
                question=message,
                user_id=user_id,
                session_id=session_id,
                strategy_name=strategy_name,
                **security_kwargs,
            )
            try:
                while True:
                    try:
                        event = await wait_for(agen.__anext__(), timeout=30.0)
                    except StopAsyncIteration:
                        break
                    event_type = getattr(event, "type", "")
                    event_data = getattr(event, "data", {}) or {}
                    if event_type == "token":
                        answer_parts.append(event_data.get("content") or event_data.get("text", ""))
                    elif event_type == "replace":
                        answer_parts = [str(event_data.get("content", ""))]
                    elif event_type == "approval_required":
                        approval_pending = True
                        if self._approval_request_recorder is not None:
                            approval = await self._approval_request_recorder.create_pending(
                                session_id=session_id,
                                requester_id=user_id,
                                tenant_id=security_context.tenant_id if security_context else "default",
                                question=message,
                                payload=dict(event_data),
                            )
                            event_data = {
                                **event_data,
                                "approval_id": approval.id,
                                "status": approval.status,
                            }
                        answer_parts = [
                            "⏸️ 该请求包含高风险操作，已暂停并等待管理员审批。审批完成后结果会自动回传。"
                        ]
                    if event_type == "done":
                        final_trace_id = event_data.get("trace_id")
                    yield {"event": event_type, "data": event_data}
            finally:
                # Closing the HTTP/SSE consumer must close the nested engine
                # generator immediately instead of leaving model work alive.
                with contextlib.suppress(Exception):
                    await agen.aclose()

            answer = "".join(answer_parts)
            rag_success = approval_pending or bool(
                answer.strip()
                and answer.strip().lower() not in ("empty response", "none", "")
            )
        except Exception as e:
            # RAG engine failed - fall back to direct LLM
            logger.warning(
                "RAG stream failed, falling back to direct LLM",
                exc_info=True,
                extra={"session_id": session_id, "user_id": user_id},
            )
            answer_parts = []
            rag_success = False
            yield {
                "event": "step",
                "data": {"name": "retrieval", "status": "error", "error": str(e)[:120]},
            }

        # Fallback: direct LLM if RAG returned nothing or errored. Emit a
        # ``rag_degraded`` event so the UI marks the answer as ungrounded, and
        # prefix it so the user sees it is a generic reply (no KB grounding).
        if not rag_success:
            yield {"event": "rag_degraded", "data": {"reason": "rag_unavailable"}}
            yield {"event": "step", "data": {"name": "generation", "status": "running"}}
            yield {
                "event": "token",
                "data": {"content": "⚠️ 知识库检索失败，以下为通用回复（未经知识库验证）：\n\n"},
            }
            try:
                llm = self._llm_factory()
                system_msg = (
                    "你是一个专业的企业知识助手。请用中文回答用户的问题。"
                    "如果没有相关知识，请礼貌地说明并给出一般性建议。"
                    "回答要简洁、专业，控制在 200 字以内。"
                )
                from langchain_core.messages import HumanMessage, SystemMessage

                prompt = [SystemMessage(content=system_msg), HumanMessage(content=message)]
                fallback_parts: list[str] = []
                if hasattr(llm, "astream"):
                    stream = llm.astream(prompt)
                    while True:
                        try:
                            chunk = await wait_for(stream.__anext__(), timeout=30.0)
                        except StopAsyncIteration:
                            break
                        text = _extract_text(chunk)
                        if text:
                            fallback_parts.append(text)
                            yield {"event": "token", "data": {"content": text}}
                    answer = "".join(fallback_parts)
                else:
                    response = await llm.ainvoke(prompt)
                    answer = _extract_text(response)
                    yield {"event": "token", "data": {"content": answer}}
            except Exception as llm_err:
                answer = f"抱歉，服务暂时不可用。错误：{str(llm_err)[:80]}"
                yield {"event": "token", "data": {"content": answer}}

            yield {"event": "step", "data": {"name": "generation", "status": "done"}}

            # No trace_id for fallback
            if not final_trace_id:
                final_trace_id = self._ids.new_id()

        # Save assistant message
        assistant_msg = await self._chat_repo.add_message(
            ChatMessageDTO(
                id=self._ids.new_id(),
                session_id=session_id,
                role="assistant",
                content=answer,
                token_count=0,
                created_at=None,
            )
        )
        await self._cache_message(session_id, assistant_msg)

        # Commit the unit of work once the assistant message is persisted.
        try:
            await self._uow.commit()
        except Exception:
            await self._uow.rollback()
            raise

        yield {
            "event": "message_saved",
            "data": {
                "message_id": str(assistant_msg.id),
                "trace_id": final_trace_id,
            },
        }

    async def submit_feedback(
        self,
        message_id: str,
        sentiment: str,
        *,
        user_id: str,
    ) -> FeedbackResult:
        """Look up a feedback target message and its preceding user question.

        Enforces ownership (the message's session must belong to ``user_id``)
        and resolves the user question immediately preceding the target
        assistant message. Returns a :class:`FeedbackResult`; the caller
        (router / dedicated use case) is responsible for audit logging,
        knowledge-gap creation and metric increments.
        """
        message = await self._chat_repo.get_message_by_id(message_id)
        if not message or message.role != "assistant":
            raise SessionNotFoundError(f"Message {message_id} not found")

        # Ownership check: confirm the message's session belongs to the caller.
        await self.get_session_for_user(str(message.session_id), str(user_id))

        preceding = await self._chat_repo.get_preceding_user_message(
            str(message.session_id), str(message.id)
        )
        question = preceding.content if preceding else "（未找到原始问题）"

        return FeedbackResult(
            message_id=str(message.id),
            session_id=str(message.session_id),
            question=question,
            sentiment=sentiment,
            answer=message.content,
        )

    async def record_feedback(
        self,
        message_id: str,
        sentiment: str,
        *,
        user_id: str,
        tenant_id: str | None = None,
        reason: str | None = None,
    ) -> FeedbackResult:
        """Execute the complete feedback use case in one transaction.

        Ownership lookup, audit logging and knowledge-gap creation are kept in
        the application layer; the HTTP router only wires adapters and maps the
        response. Audit failures deliberately surface so a feedback write is
        never reported successful without its compliance trail.
        """
        feedback = await self.submit_feedback(
            message_id,
            sentiment,
            user_id=user_id,
        )
        message, should_record_gap = await self._chat_repo.set_message_feedback(
            message_id, sentiment=sentiment, reason=reason
        )
        if self._audit_recorder is not None:
            await self._audit_recorder.record(
                action=f"feedback:{sentiment}",
                resource_type="message",
                user_id=user_id,
                resource_id=message_id,
            )
        if should_record_gap and self._gap_recorder is not None:
            gap_type = reason or "user_feedback"
            await self._gap_recorder.record_gap(
                question=feedback.question,
                gap_type=gap_type,
                tenant_id=tenant_id,
                source_type="chat_feedback",
                source_id=message_id,
                idempotency_key=f"chat-feedback:{message_id}",
                user_id=user_id,
                answer_snapshot=feedback.answer,
                reason=reason,
                details={"session_id": feedback.session_id},
            )
            if self._gap_counter is not None:
                self._gap_counter(gap_type)
        return FeedbackResult(
            message_id=message.id,
            session_id=feedback.session_id,
            question=feedback.question,
            sentiment=sentiment,
            answer=feedback.answer,
            reason=reason,
            gap_created=should_record_gap,
        )

    async def _get_conversation_history(self, session_id: str) -> list[dict[str, Any]]:
        """Get conversation history from cache, falling back to database.

        Durable context is injected as system prefixes (idempotent: injected
        prefixes are stripped before re-prepending so a round-trip never
        duplicates them):

        * ``[对话摘要]`` — the compressed summary (DB + cache);
        * ``[关键事实]`` — key facts extracted at compression time
          (``chat_sessions.facts`` DB fallback + ``chat:memory`` cache).
        """
        if self._cache is not None:
            try:
                cached = await self._cache.get_history(session_id)
                if cached:
                    summary = await self._cache.get_summary(session_id)
                    memory = await self._cache.get_conversation_memory(session_id)
                    body = _strip_injected_prefixes(cached)
                    prefix = _build_memory_prefix(summary, memory)
                    return prefix + body
            except Exception:
                pass

        messages = await self._chat_repo.get_messages(session_id)
        history = [{"role": m.role, "content": m.content} for m in messages]

        # Durable context (summary + facts) is injected from the DB regardless
        # of cache availability — the Redis write is best-effort, not a gate
        # on whether the LLM sees the long-term context.
        if self._cache is not None:
            with contextlib.suppress(Exception):
                await self._cache.set_history(session_id, history)
        chat_session = await self._chat_repo.get_session(session_id)
        summary = chat_session.summary if chat_session else None
        facts = (
            list(chat_session.facts)
            if chat_session is not None and chat_session.facts
            else None
        )
        prefix = _build_memory_prefix(summary, "\n".join(facts) if facts else None)
        return prefix + history

    async def _cache_message(self, session_id: str, message: ChatMessageDTO) -> None:
        """Append a new message to the history cache."""
        if self._cache is None:
            return
        try:
            history = (await self._cache.get_history(session_id)) or []
            history.append({"role": message.role, "content": message.content})
            await self._cache.set_history(session_id, history)
        except Exception:
            pass

    async def _compress_history(self, session_id: str, history: list[dict[str, Any]]) -> None:
        """Compress conversation history using an LLM summary.

        1. Generate a concise summary of the full conversation via LLM.
        2. Store summary in DB (chat_sessions.summary) + cache.
        3. Extract key facts as conversation memory and cache.
        4. Keep only the most recent 10 turns in the history cache.
        """
        # 1. Generate LLM summary
        messages_text = "\n".join(
            f"[{m['role']}] {m['content'][:200]}" for m in history[-20:]
        )
        try:
            llm = self._llm_factory()
            prompt = (
                "请用中文总结以下对话的关键事实，要求：\n"
                "1. 摘要不超过 200 字\n"
                "2. 保留用户提到的具体需求、偏好、关键数字\n"
                "3. 不要添加对话中没有的信息\n\n"
                f"对话内容：\n{messages_text}"
            )
            summary = _extract_text(await llm.ainvoke(prompt))
        except Exception:
            # Fallback to simple truncation if LLM unavailable
            summary = " ".join(m["content"][:50] for m in history[:5])

        # 2. Save summary to DB + cache
        await self._chat_repo.update_session_summary(session_id, summary)
        if self._cache is not None:
            with contextlib.suppress(Exception):
                await self._cache.set_summary(session_id, summary)

        # 3. Extract conversation memory (key facts) — persist to both the
        # Redis cache (fast path) and the session row (durable fallback so the
        # facts survive the cache TTL, mirroring the summary lifecycle).
        if self._cache is not None:
            with contextlib.suppress(Exception):
                memory_prompt = (
                    "从以下对话中提取关键事实（如用户偏好、重要数字、具体需求），"
                    "每条一行，不超过 5 条：\n\n"
                    f"{messages_text}"
                )
                memory = _extract_text(await llm.ainvoke(memory_prompt))
                facts = [line.strip() for line in memory.splitlines() if line.strip()]
                with contextlib.suppress(Exception):
                    await self._cache.set_conversation_memory(
                        session_id, memory, ttl=86400 * 7
                    )
                await self._chat_repo.update_session_facts(session_id, facts)

        # 4. Keep only the most recent 10 turns
        compressed = history[-10:]
        if self._cache is not None:
            with contextlib.suppress(Exception):
                await self._cache.set_history(session_id, compressed)
