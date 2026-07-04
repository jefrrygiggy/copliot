"""Get document detail tool — wraps DocumentService.get for MCP access."""

from __future__ import annotations

from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.agent.tools.registry import ToolRegistry
from copilot.infrastructure.database.connection import async_session_factory
from copilot.application.document.service import DocumentService


class GetDocumentDetailTool(BaseTool):
    spec = ToolSpec(
        name="get_document_detail",
        description="Get detailed information about a specific document",
        parameters={
            "document_id": {"type": "string", "description": "Document UUID"},
        },
        risk_level=RiskLevel.LOW,
    )

    async def execute(self, document_id: str = "", **kwargs) -> ToolResult:
        if not document_id:
            return ToolResult(success=False, error="document_id is required")
        try:
            async with async_session_factory() as session:
                service = DocumentService(session)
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
        except Exception as e:
            return ToolResult(success=False, error=str(e))


ToolRegistry.register(GetDocumentDetailTool())
