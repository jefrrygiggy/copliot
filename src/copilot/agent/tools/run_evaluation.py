"""Run evaluation tool — wraps EvaluationService for MCP access."""

from __future__ import annotations

from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.agent.tools.registry import ToolRegistry
from copilot.infrastructure.database.connection import async_session_factory
from copilot.application.evaluation.service import EvaluationService


class RunEvaluationTool(BaseTool):
    spec = ToolSpec(
        name="run_evaluation",
        description="Run RAG quality evaluation against all test datasets",
        parameters={},
        risk_level=RiskLevel.LOW,
    )

    async def execute(self, **kwargs) -> ToolResult:
        try:
            async with async_session_factory() as session:
                service = EvaluationService(session)
                records = await service.run_evaluation(user_id="mcp-user")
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
        except Exception as e:
            return ToolResult(success=False, error=str(e))


ToolRegistry.register(RunEvaluationTool())
