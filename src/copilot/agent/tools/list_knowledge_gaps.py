"""List knowledge gaps tool - wraps KnowledgeGapService for MCP access.

Read-only MCP adapter. The DB ``session`` is owned by the
:class:`ToolExecutor` (the tool never opens its own); the authenticated
:class:`SecurityContext` (``ctx``) is accepted for consistency. Errors are
surfaced (the executor owns transaction rollback), not swallowed.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.agent.tools.registry import ToolRegistry
from copilot.application.knowledge_gap.service import KnowledgeGapService
from copilot.domain.auth.value_objects import SecurityContext


class ListKnowledgeGapsTool(BaseTool):
    spec = ToolSpec(
        name="list_knowledge_gaps",
        description="List knowledge gaps that need to be addressed",
        parameters={
            "status": {"type": "string", "description": "Filter by status (optional)"},
            "limit": {"type": "integer", "description": "Max results", "default": 20},
        },
        risk_level=RiskLevel.LOW,
    )

    async def execute(
        self,
        status: str | None = None,
        limit: int = 20,
        *,
        ctx: SecurityContext | None = None,
        session: AsyncSession | None = None,
        **kwargs: Any,
    ) -> ToolResult:
        if session is None:
            return ToolResult(
                success=False, error="A DB session must be provided by the executor"
            )
        service = KnowledgeGapService(session)
        gaps = await service.list_gaps(status=status, limit=limit)
        return ToolResult(
            success=True,
            data={
                "gaps": [
                    {
                        "id": str(g.id),
                        "question": g.question,
                        "gap_type": g.gap_type,
                        "status": g.status,
                        "created_at": str(g.created_at) if g.created_at else None,
                    }
                    for g in gaps
                ],
                "total": len(gaps),
            },
        )


ToolRegistry.register(ListKnowledgeGapsTool())
