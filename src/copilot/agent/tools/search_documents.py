"""Document search tool for Agent.

Read-only MCP adapter. The DB ``session`` is owned by the
:class:`ToolExecutor` (the tool never opens its own); the authenticated
:class:`SecurityContext` (``ctx``) is accepted for consistency.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.agent.tools.registry import ToolRegistry
from copilot.domain.auth.value_objects import SecurityContext
from copilot.infrastructure.repositories.document import DocumentRepository


class SearchDocumentsTool(BaseTool):
    spec = ToolSpec(
        name="search_documents",
        description="Search for documents by title or filename",
        parameters={
            "query": {"type": "string", "description": "Search query"},
            "limit": {"type": "integer", "description": "Max results", "default": 10},
        },
        risk_level=RiskLevel.LOW,
    )

    async def execute(
        self,
        query: str = "",
        limit: int = 10,
        *,
        ctx: SecurityContext | None = None,
        session: AsyncSession | None = None,
        **kwargs: Any,
    ) -> ToolResult:
        if session is None:
            return ToolResult(
                success=False, error="A DB session must be provided by the executor"
            )

        repo = DocumentRepository(session)
        docs = await repo.list_documents(offset=0, limit=limit * 2)
        filtered = [d for d in docs if query.lower() in d.title.lower()][:limit]
        return ToolResult(
            success=True,
            data={
                "documents": [
                    {
                        "id": str(d.id),
                        "title": d.title,
                        "filename": d.filename,
                        "status": d.status,
                    }
                    for d in filtered
                ],
                "total": len(filtered),
            },
        )


ToolRegistry.register(SearchDocumentsTool())
