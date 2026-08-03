"""Ask knowledge base tool - wraps ChatService for MCP access.

Thin MCP adapter: the authenticated :class:`SecurityContext` (``ctx``) is the
actor and the DB ``session`` is owned by the :class:`ToolExecutor`. No
``mcp-user`` / ``mcp-session`` literals are fabricated -- the question runs
under the real caller identity, and a fresh chat session is created for the
caller when none is supplied.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.agent.tools.registry import ToolRegistry
from copilot.application.chat.service import ChatService
from copilot.domain.auth.value_objects import SecurityContext
from copilot.infrastructure.database.session_unit_of_work import SessionUnitOfWork


class AskKnowledgeTool(BaseTool):
    spec = ToolSpec(
        name="ask_knowledge",
        description="Ask a question and get an answer from the knowledge base using RAG",
        parameters={
            "question": {"type": "string", "description": "The question to ask"},
            "session_id": {"type": "string", "description": "Chat session ID (optional)"},
        },
        risk_level=RiskLevel.LOW,
    )

    async def execute(
        self,
        question: str = "",
        session_id: str | None = None,
        *,
        ctx: SecurityContext | None = None,
        session: AsyncSession | None = None,
        **kwargs: Any,
    ) -> ToolResult:
        if ctx is None:
            return ToolResult(success=False, error="Security context is required")
        if session is None:
            return ToolResult(
                success=False, error="A DB session must be provided by the executor"
            )
        if not question:
            return ToolResult(success=False, error="question is required")

        service = ChatService(SessionUnitOfWork(session))
        # When no session id is supplied, create one owned by the real caller.
        effective_session_id = session_id
        if not effective_session_id:
            created = await service.create_session(ctx.user_id, title=question[:80])
            effective_session_id = str(created.id)

        # The actor is the authenticated ctx.user_id (the real principal, never
        # a hard-coded mcp-user). ChatService.chat currently takes the actor as
        # a positional user_id (its ctx-accepting migration is tracked by the
        # phase-2 actor-propagation contract); we pass ctx.user_id so the real
        # actor is used for session ownership and the audit trail.
        result = await service.chat(
            effective_session_id,
            question,
            ctx.user_id,
            security_context=ctx,
        )
        return ToolResult(
            success=True,
            data={
                "answer": result.get("content", ""),
                "sources": result.get("sources", []),
                "trace_id": result.get("trace_id"),
                "session_id": effective_session_id,
            },
        )


ToolRegistry.register(AskKnowledgeTool())
