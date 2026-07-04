"""MCP (Model Context Protocol) router — extensible tool interface."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from copilot.infrastructure.database.models.user import UserModel
from copilot.interfaces.users.router import get_current_user

router = APIRouter(prefix="/mcp", tags=["MCP"])


_TOOLS_LOADED = False


def _ensure_tools_registered() -> None:
    """Import tool modules to trigger registration. Idempotent via module-level flag."""
    global _TOOLS_LOADED
    if _TOOLS_LOADED:
        return
    import copilot.agent.tools.search_documents  # noqa: F401
    import copilot.agent.tools.ask_knowledge  # noqa: F401
    import copilot.agent.tools.list_documents  # noqa: F401
    import copilot.agent.tools.get_document_detail  # noqa: F401
    import copilot.agent.tools.upload_document  # noqa: F401
    import copilot.agent.tools.update_document_acl  # noqa: F401
    import copilot.agent.tools.list_knowledge_gaps  # noqa: F401
    import copilot.agent.tools.resolve_knowledge_gap  # noqa: F401
    import copilot.agent.tools.run_evaluation  # noqa: F401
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
    user: UserModel = Depends(get_current_user),
) -> MCPResponse:
    _ensure_tools_registered()
    from copilot.agent.executor import get_executor

    executor = get_executor()
    result = await executor.execute(
        tool_name=req.tool_name,
        parameters=req.parameters,
        user_id=str(user.id),
    )
    return MCPResponse(
        result=result.data,
        status="ok" if result.success else "error",
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@router.get("/status")
async def mcp_status(
    user: UserModel = Depends(get_current_user),
) -> dict:
    _ensure_tools_registered()
    from copilot.agent.tools.registry import ToolRegistry

    tools = ToolRegistry.list_tools()
    return {
        "connected": True,
        "tools": tools,
        "last_ping": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/tools")
async def list_tools(
    user: UserModel = Depends(get_current_user),
) -> dict[str, list[dict[str, Any]]]:
    _ensure_tools_registered()
    from copilot.agent.tools.registry import ToolRegistry

    return {"tools": ToolRegistry.list_tools()}