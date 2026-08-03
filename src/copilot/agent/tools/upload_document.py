"""Upload document tool - wraps DocumentService.upload for MCP access.

This tool is a thin MCP adapter: it decodes the base64 payload and delegates
to :meth:`DocumentService.upload`. It does NOT own a DB session and does NOT
commit -- the :class:`ToolExecutor` opens exactly one session per
invocation, forwards it here as ``session`` (along with the authenticated
:class:`SecurityContext` ``ctx``), and commits/rolls back. The actor identity
comes exclusively from ``ctx``; no ``mcp-user`` literal is fabricated.
"""

from __future__ import annotations

import binascii
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.agent.tools.registry import ToolRegistry
from copilot.application.document.service import DocumentService
from copilot.domain.auth.value_objects import SecurityContext
from copilot.infrastructure.database.session_unit_of_work import SessionUnitOfWork


class UploadDocumentTool(BaseTool):
    spec = ToolSpec(
        name="upload_document",
        description="Upload a document to the knowledge base (base64-encoded content)",
        parameters={
            "filename": {"type": "string", "description": "File name with extension"},
            "content_base64": {"type": "string", "description": "Base64-encoded file content"},
            "content_type": {"type": "string", "description": "MIME type (optional)"},
            "visibility": {
                "type": "string",
                "enum": ["public", "department", "role"],
                "description": "Required initial document visibility",
            },
            "department_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Department IDs for department visibility",
            },
            "role_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Role IDs for role visibility",
            },
        },
        required_permission="document:write",
        risk_level=RiskLevel.MEDIUM,
    )

    async def execute(
        self,
        filename: str = "",
        content_base64: str = "",
        content_type: str = "",
        visibility: str = "",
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
        if not filename or not content_base64:
            return ToolResult(
                success=False,
                error="filename and content_base64 are required",
            )

        try:
            data = binascii.a2b_base64(content_base64)
        except (ValueError, binascii.Error):
            return ToolResult(success=False, error="invalid base64 content")
        if not visibility:
            return ToolResult(success=False, error="visibility is required")

        # Forward the authenticated SecurityContext as the actor; the service
        # uses ctx.user_id / ctx.tenant_id as the owner of the new document
        # (object key path: <tenant>/<user>/<uuid>/<filename>). The executor's
        # session is wrapped in a SessionUnitOfWork so the upload write + audit
        # commit atomically and the service programs only against the UoW port.
        service = DocumentService(SessionUnitOfWork(session))
        doc = await service.upload(
            ctx,
            filename,
            data,
            content_type=content_type,
            visibility=visibility,
            department_ids=department_ids or [],
            role_ids=role_ids or [],
        )
        return ToolResult(
            success=True,
            data={
                "document_id": str(doc.id),
                "status": doc.status,
                "title": doc.title,
            },
        )


ToolRegistry.register(UploadDocumentTool())
