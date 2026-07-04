"""Resolve knowledge gap tool — wraps KnowledgeGapService.resolve_gap."""

from __future__ import annotations

from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.agent.tools.registry import ToolRegistry
from copilot.infrastructure.database.connection import async_session_factory
from copilot.application.knowledge_gap.service import KnowledgeGapService


class ResolveKnowledgeGapTool(BaseTool):
    spec = ToolSpec(
        name="resolve_knowledge_gap",
        description="Mark a knowledge gap as resolved",
        parameters={
            "gap_id": {"type": "string", "description": "Knowledge gap UUID"},
        },
        risk_level=RiskLevel.MEDIUM,
    )

    async def execute(self, gap_id: str = "", **kwargs) -> ToolResult:
        if not gap_id:
            return ToolResult(success=False, error="gap_id is required")
        try:
            async with async_session_factory() as session:
                service = KnowledgeGapService(session)
                await service.resolve_gap(gap_id)
                return ToolResult(
                    success=True,
                    data={"status": "resolved", "gap_id": gap_id},
                )
        except Exception as e:
            return ToolResult(success=False, error=str(e))


ToolRegistry.register(ResolveKnowledgeGapTool())
