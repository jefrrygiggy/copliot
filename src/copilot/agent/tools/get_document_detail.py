"""Get document detail tool - wraps DocumentService.get for MCP access.

Read-only MCP adapter. The DB ``session`` is owned by the
:class:`ToolExecutor` (the tool never opens its own). The authenticated
:class:`SecurityContext` (``ctx``) is accepted for consistency.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.agent.tools.registry import ToolRegistry
from copilot.application.document.service import DocumentService
from copilot.domain.auth.value_objects import SecurityContext
from copilot.infrastructure.database.session_unit_of_work import SessionUnitOfWork


class GetDocumentDetailTool(BaseTool):
    spec = ToolSpec(
        name="get_document_detail",
        description="Get detailed information about a specific document",
        parameters={
            "document_id": {"type": "string", "description": "Document UUID"},
        },
        risk_level=RiskLevel.LOW,
    )

    async def execute(
        self,
        document_id: str = "",
        *,
        ctx: SecurityContext | None = None,
        session: AsyncSession | None = None,
        **kwargs: Any,
    ) -> ToolResult:
        if session is None:
            return ToolResult(
                success=False, error="A DB session must be provided by the executor"
            )
        if not document_id:
            return ToolResult(success=False, error="document_id is required")

        service = DocumentService(SessionUnitOfWork(session))
        doc = await service.get(document_id)
        return ToolResult(
            success=True,
            data={
                "id": str(doc.id),
                "title": doc.title,
                "filename": doc.filename,
                "file_type": doc.file_type,
                "file_size": doc.file_size,
                "status": doc.status,
                "upload_user_id": doc.upload_user_id,
                "created_at": str(doc.created_at) if doc.created_at else None,
            },
        )


ToolRegistry.register(GetDocumentDetailTool())
