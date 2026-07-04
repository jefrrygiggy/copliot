"""List knowledge gaps tool — wraps KnowledgeGapService for MCP access."""

from __future__ import annotations

from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.agent.tools.registry import ToolRegistry
from copilot.infrastructure.database.connection import async_session_factory
from copilot.application.knowledge_gap.service import KnowledgeGapService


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
        **kwargs,
    ) -> ToolResult:
        try:
            async with async_session_factory() as session:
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
        except Exception as e:
            return ToolResult(success=False, error=str(e))


ToolRegistry.register(ListKnowledgeGapsTool())
