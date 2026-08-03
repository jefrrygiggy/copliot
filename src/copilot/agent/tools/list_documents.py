"""List documents tool - wraps DocumentService.list for MCP access.

Read-only MCP adapter. The DB ``session`` is owned by the
:class:`ToolExecutor` (the tool never opens its own); the authenticated
:class:`SecurityContext` (``ctx``) is accepted for consistency even though
listing does not currently filter by principal on this path.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.agent.tools.registry import ToolRegistry
from copilot.application.document.service import DocumentService
from copilot.domain.auth.value_objects import SecurityContext
from copilot.infrastructure.database.session_unit_of_work import SessionUnitOfWork


class ListDocumentsTool(BaseTool):
    spec = ToolSpec(
        name="list_documents",
        description="List documents in the knowledge base",
        parameters={
            "limit": {"type": "integer", "description": "Max results", "default": 20},
            "offset": {"type": "integer", "description": "Offset", "default": 0},
        },
        risk_level=RiskLevel.LOW,
    )

    async def execute(
        self,
        limit: int = 20,
        offset: int = 0,
        *,
        ctx: SecurityContext | None = None,
        session: AsyncSession | None = None,
        **kwargs: Any,
    ) -> ToolResult:
        if session is None:
            return ToolResult(
                success=False, error="A DB session must be provided by the executor"
            )

        service = DocumentService(SessionUnitOfWork(session))
        docs, total = await service.list(offset=offset, limit=limit)
        return ToolResult(
            success=True,
            data={
                "documents": [
                    {
                        "id": str(d.id),
                        "title": d.title,
                        "filename": d.filename,
                        "file_type": d.file_type,
                        "status": d.status,
                        "file_size": d.file_size,
                    }
                    for d in docs
                ],
                "total": total,
            },
        )


ToolRegistry.register(ListDocumentsTool())
