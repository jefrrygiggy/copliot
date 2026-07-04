"""Upload document tool — wraps DocumentService.upload for MCP access."""

from __future__ import annotations

from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.agent.tools.registry import ToolRegistry
from copilot.infrastructure.database.connection import async_session_factory
from copilot.application.document.service import DocumentService


class UploadDocumentTool(BaseTool):
    spec = ToolSpec(
        name="upload_document",
        description="Upload a document to the knowledge base (base64-encoded content)",
        parameters={
            "filename": {"type": "string", "description": "File name with extension"},
            "content_base64": {"type": "string", "description": "Base64-encoded file content"},
            "content_type": {"type": "string", "description": "MIME type (optional)"},
        },
        required_permission="document:write",
        risk_level=RiskLevel.MEDIUM,
    )

    async def execute(
        self,
        filename: str = "",
        content_base64: str = "",
        content_type: str = "",
        **kwargs,
    ) -> ToolResult:
        if not filename or not content_base64:
            return ToolResult(success=False, error="filename and content_base64 are required")
        try:
            import binascii
            try:
                data = binascii.a2b_base64(content_base64)
            except Exception:
                return ToolResult(success=False, error="invalid base64 content")

            async with async_session_factory() as session:
                service = DocumentService(session)
                doc = await service.upload(filename, data, "mcp-user", content_type)
                return ToolResult(
                    success=True,
                    data={
                        "document_id": str(doc.id),
                        "status": doc.status,
                        "title": doc.title,
                    },
                )
        except Exception as e:
            return ToolResult(success=False, error=str(e))


ToolRegistry.register(UploadDocumentTool())
