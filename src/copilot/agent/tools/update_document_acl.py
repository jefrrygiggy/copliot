"""Update document ACL tool — wraps DocumentService.update_acl for MCP access."""

from __future__ import annotations

from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.agent.tools.registry import ToolRegistry
from copilot.infrastructure.database.connection import async_session_factory
from copilot.application.document.service import DocumentService


class UpdateDocumentAclTool(BaseTool):
    spec = ToolSpec(
        name="update_document_acl",
        description="Update access control list for a document (requires ADMIN)",
        parameters={
            "document_id": {"type": "string", "description": "Document UUID"},
            "department_ids": {"type": "array", "description": "Department IDs to grant access"},
            "role_ids": {"type": "array", "description": "Role IDs to grant access"},
        },
        required_permission="document:admin",
        risk_level=RiskLevel.HIGH,
    )

    async def execute(
        self,
        document_id: str = "",
        department_ids: list[str] | None = None,
        role_ids: list[str] | None = None,
        **kwargs,
    ) -> ToolResult:
        if not document_id:
            return ToolResult(success=False, error="document_id is required")
        try:
            async with async_session_factory() as session:
                service = DocumentService(session)
                await service.update_acl(
                    document_id,
                    department_ids or [],
                    role_ids or [],
                )
                return ToolResult(
                    success=True,
                    data={"status": "ok", "document_id": document_id},
                )
        except Exception as e:
            return ToolResult(success=False, error=str(e))


ToolRegistry.register(UpdateDocumentAclTool())
