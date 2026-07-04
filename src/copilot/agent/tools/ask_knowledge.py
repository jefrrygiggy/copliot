"""Ask knowledge base tool — wraps ChatService for MCP access."""

from __future__ import annotations

from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.agent.tools.registry import ToolRegistry
from copilot.infrastructure.database.connection import async_session_factory
from copilot.application.chat.service import ChatService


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
        **kwargs,
    ) -> ToolResult:
        if not question:
            return ToolResult(success=False, error="question is required")
        try:
            async with async_session_factory() as session:
                service = ChatService(session)
                result = await service.chat(
                    session_id=session_id or "mcp-session",
                    message=question,
                    user_id="mcp-user",
                )
                return ToolResult(
                    success=True,
                    data={
                        "answer": result.get("content", ""),
                        "sources": result.get("sources", []),
                        "trace_id": result.get("trace_id"),
                    },
                )
        except Exception as e:
            return ToolResult(success=False, error=str(e))


ToolRegistry.register(AskKnowledgeTool())
