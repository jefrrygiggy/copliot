"""List documents tool — wraps DocumentService.list for MCP access."""

from __future__ import annotations

from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.agent.tools.registry import ToolRegistry
from copilot.infrastructure.database.connection import async_session_factory
from copilot.application.document.service import DocumentService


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

    async def execute(self, limit: int = 20, offset: int = 0, **kwargs) -> ToolResult:
        try:
            async with async_session_factory() as session:
                service = DocumentService(session)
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
        except Exception as e:
            return ToolResult(success=False, error=str(e))


ToolRegistry.register(ListDocumentsTool())
