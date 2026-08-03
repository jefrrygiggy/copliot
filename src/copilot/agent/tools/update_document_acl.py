"""Update document ACL tool - wraps DocumentService.update_acl for MCP access.

Thin MCP adapter for a HIGH-risk write: the authenticated
:class:`SecurityContext` (``ctx``) is the actor and the DB ``session`` is
owned by the :class:`ToolExecutor`, so the ACL write and the audit row commit
atomically in the same transaction. The tool never opens its own session or
commits internally.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.agent.tools.registry import ToolRegistry
from copilot.application.document.service import DocumentService
from copilot.domain.auth.value_objects import SecurityContext
from copilot.infrastructure.database.session_unit_of_work import SessionUnitOfWork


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
        if not document_id:
            return ToolResult(success=False, error="document_id is required")

        service = DocumentService(SessionUnitOfWork(session))
        await service.update_acl(
            ctx, document_id, department_ids or [], role_ids or []
        )
        return ToolResult(
            success=True,
            data={"status": "ok", "document_id": document_id},
        )


ToolRegistry.register(UpdateDocumentAclTool())
