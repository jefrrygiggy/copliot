"""MCP (Model Context Protocol) router — extensible tool interface."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from copilot.agent.tools.registry import ToolRegistry
from copilot.domain.auth.value_objects import SecurityContext
from copilot.interfaces.users.router import require_permission

router = APIRouter(prefix="/mcp", tags=["MCP"])


_TOOLS_LOADED = False

# The concrete tool classes whose module-level ``ToolRegistry.register(...)``
# populates the registry on first import. Re-importing a module is a no-op once
# it is in ``sys.modules``, so to self-heal a registry that a test (or any
# caller) has cleared we instantiate and register each tool explicitly.
_TOOL_CLASSES: tuple[Any, ...] = ()


def _load_tool_classes() -> tuple[Any, ...]:
    """Import and return the concrete tool classes (cached after first call)."""
    global _TOOL_CLASSES
    if _TOOL_CLASSES:
        return _TOOL_CLASSES
    import copilot.agent.tools.ask_knowledge  # noqa: F401
    import copilot.agent.tools.get_document_detail  # noqa: F401
    import copilot.agent.tools.list_documents  # noqa: F401
    import copilot.agent.tools.list_knowledge_gaps  # noqa: F401
    import copilot.agent.tools.resolve_knowledge_gap  # noqa: F401
    import copilot.agent.tools.run_evaluation  # noqa: F401
    import copilot.agent.tools.search_documents  # noqa: F401
    import copilot.agent.tools.update_document_acl  # noqa: F401
    import copilot.agent.tools.upload_document  # noqa: F401
    from copilot.agent.tools.ask_knowledge import AskKnowledgeTool
    from copilot.agent.tools.get_document_detail import GetDocumentDetailTool
    from copilot.agent.tools.list_documents import ListDocumentsTool
    from copilot.agent.tools.list_knowledge_gaps import ListKnowledgeGapsTool
    from copilot.agent.tools.resolve_knowledge_gap import ResolveKnowledgeGapTool
    from copilot.agent.tools.run_evaluation import RunEvaluationTool
    from copilot.agent.tools.search_documents import SearchDocumentsTool
    from copilot.agent.tools.update_document_acl import UpdateDocumentAclTool
    from copilot.agent.tools.upload_document import UploadDocumentTool

    _TOOL_CLASSES = (
        SearchDocumentsTool,
        AskKnowledgeTool,
        ListDocumentsTool,
        GetDocumentDetailTool,
        UploadDocumentTool,
        UpdateDocumentAclTool,
        ListKnowledgeGapsTool,
        ResolveKnowledgeGapTool,
        RunEvaluationTool,
    )
    return _TOOL_CLASSES


def _ensure_tools_registered() -> None:
    """Ensure all built-in tools are registered.

    Idempotent and self-healing: a module-level flag avoids repeated work on
    the hot path, but if the registry has been cleared (e.g. by a test that
    calls ``ToolRegistry.clear()``) we re-register each tool instance so the
    MCP endpoint never silently reports ``tool not found``.
    """
    global _TOOLS_LOADED
    classes = _load_tool_classes()
    if _TOOLS_LOADED and ToolRegistry.list_tools():
        return
    for cls in classes:
        ToolRegistry.register(cls())
    _TOOLS_LOADED = True


class MCPRequest(BaseModel):
    model_config = {"populate_by_name": True}
    tool_name: str = Field(..., validation_alias='tool')
    parameters: dict[str, Any] = {}


class MCPResponse(BaseModel):
    result: dict[str, Any]
    status: str = "ok"
    timestamp: str = ""


@router.post("/", response_model=MCPResponse)
async def mcp_endpoint(
    req: MCPRequest,
    ctx: Annotated[SecurityContext, Depends(require_permission("tool:execute"))],
) -> MCPResponse:
    _ensure_tools_registered()
    from copilot.agent.executor import get_executor

    executor = get_executor()
    # Propagate the authenticated SecurityContext (the real actor) into the
    # executor so writes are attributed to ctx.user_id and audit rows record
    # the real principal -- never a hard-coded ``mcp-user`` identity.
    result = await executor.execute(
        tool_name=req.tool_name,
        parameters=req.parameters,
        ctx=ctx,
    )
    return MCPResponse(
        result=result.data,
        status="ok" if result.success else "error",
        timestamp=datetime.now(UTC).isoformat(),
    )


@router.get("/status")
async def mcp_status(
    ctx: Annotated[SecurityContext, Depends(require_permission("tool:execute"))],
) -> dict[str, Any]:
    _ensure_tools_registered()

    tools = ToolRegistry.list_tools()
    return {
        "connected": True,
        "tools": tools,
        "last_ping": datetime.now(UTC).isoformat(),
    }


@router.get("/tools")
async def list_tools(
    ctx: Annotated[SecurityContext, Depends(require_permission("tool:execute"))],
) -> dict[str, list[dict[str, Any]]]:
    _ensure_tools_registered()

    return {"tools": ToolRegistry.list_tools()}
