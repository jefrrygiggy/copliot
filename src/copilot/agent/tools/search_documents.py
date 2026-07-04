"""Document search tool for Agent."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.agent.tools.registry import ToolRegistry
from copilot.infrastructure.database.connection import async_session_factory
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

    async def execute(self, query: str = "", limit: int = 10, **kwargs) -> ToolResult:
        try:
            async with async_session_factory() as session:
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
        except Exception as e:
            return ToolResult(success=False, error=str(e))


ToolRegistry.register(SearchDocumentsTool())