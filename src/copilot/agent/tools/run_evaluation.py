"""Run evaluation tool - wraps EvaluationService for MCP access.

Thin MCP adapter: the authenticated :class:`SecurityContext` (``ctx``) is the
actor that the evaluation run is attributed to, and the DB ``session`` is
owned by the :class:`ToolExecutor` (no internal session, no commit). The
``mcp-user`` literal is removed -- the run records the real caller identity.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.agent.tools.registry import ToolRegistry
from copilot.application.evaluation.service import EvaluationService
from copilot.domain.auth.value_objects import SecurityContext


class RunEvaluationTool(BaseTool):
    spec = ToolSpec(
        name="run_evaluation",
        description="Run RAG quality evaluation against all test datasets",
        parameters={},
        risk_level=RiskLevel.LOW,
    )

    async def execute(
        self,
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

        service = EvaluationService(session)
        records = await service.run_evaluation(ctx)
        return ToolResult(
            success=True,
            data={
                "records": [
                    {
                        "id": str(r.id),
                        "question": r.question,
                        "recall_at_k": r.recall_at_k,
                        "mrr": r.mrr,
                        "faithfulness": r.faithfulness,
                        "answer_relevancy": r.answer_relevancy,
                    }
                    for r in records
                ],
                "total": len(records),
            },
        )


ToolRegistry.register(RunEvaluationTool())
