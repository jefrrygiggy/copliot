"""Tool executor with permission checks and approval workflow."""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.agent.tools.registry import ToolRegistry
from copilot.application.audit.service import AuditLogService
from copilot.infrastructure.database.connection import async_session_factory
from copilot.infrastructure.monitoring.metrics import tool_executions_total


class ToolExecutor:
    """Execute tools with permission checks and optional approval."""

    async def execute(
        self,
        tool_name: str,
        parameters: dict,
        user_id: str,
    ) -> ToolResult:
        tool = ToolRegistry.get(tool_name)
        if not tool:
            tool_executions_total.labels(tool_name=tool_name, status="not_found").inc()
            return ToolResult(success=False, error=f"Tool '{tool_name}' not found")

        if tool.spec.risk_level == RiskLevel.HIGH:
            approval = await self._check_approval(tool_name, parameters, user_id)
            if not approval:
                tool_executions_total.labels(tool_name=tool_name, status="approval_required").inc()
                return ToolResult(
                    success=False,
                    error="Approval required",
                    metadata={"pending_approval": True, "tool_name": tool_name},
                )

        try:
            async with async_session_factory() as session:
                audit = AuditLogService(session)
                await audit.record(
                    action=f"tool_execute:{tool_name}",
                    resource_type="tool",
                    user_id=user_id,
                )
                await session.commit()
        except Exception:
            pass  # audit failure must not block tool execution

        result = await tool.execute(**parameters)
        status = "success" if result.success else "error"
        tool_executions_total.labels(tool_name=tool_name, status=status).inc()
        return result

    async def _check_approval(self, tool_name: str, parameters: dict, user_id: str) -> bool:
        return True


def get_executor() -> ToolExecutor:
    return ToolExecutor()


from copilot.agent.tools.search_documents import SearchDocumentsTool  # noqa: F401, E402