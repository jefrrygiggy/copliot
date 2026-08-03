"""Resolve knowledge gap tool - wraps KnowledgeGapService.resolve_gap.

Thin MCP adapter: the authenticated :class:`SecurityContext` (``ctx``) is the
actor and the DB ``session`` is owned by the :class:`ToolExecutor`, so the
gap resolution write and the audit row commit atomically. The tool never
opens its own session or commits internally.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.agent.tools.registry import ToolRegistry
from copilot.application.knowledge_gap.service import KnowledgeGapService
from copilot.domain.auth.value_objects import SecurityContext


class ResolveKnowledgeGapTool(BaseTool):
    spec = ToolSpec(
        name="resolve_knowledge_gap",
        description="Mark a knowledge gap as resolved",
        parameters={
            "gap_id": {"type": "string", "description": "Knowledge gap UUID"},
        },
        risk_level=RiskLevel.MEDIUM,
    )

    async def execute(
        self,
        gap_id: str = "",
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
        if not gap_id:
            return ToolResult(success=False, error="gap_id is required")

        service = KnowledgeGapService(session)
        await service.resolve_gap(ctx, gap_id)
        return ToolResult(
            success=True,
            data={"status": "resolved", "gap_id": gap_id},
        )


ToolRegistry.register(ResolveKnowledgeGapTool())
