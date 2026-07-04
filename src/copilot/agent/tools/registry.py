"""Tool registry for Agent tools."""

from __future__ import annotations

from copilot.agent.tools.base import BaseTool


class ToolRegistry:
    """Simple in-memory registry of available tools."""

    _tools: dict[str, BaseTool] = {}

    @classmethod
    def register(cls, tool: BaseTool) -> None:
        cls._tools[tool.spec.name] = tool

    @classmethod
    def get(cls, name: str) -> BaseTool | None:
        return cls._tools.get(name)

    @classmethod
    def list_tools(cls) -> list[dict]:
        return [
            {
                "name": tool.spec.name,
                "description": tool.spec.description,
                "parameters": tool.spec.parameters,
                "risk_level": tool.spec.risk_level.value,
                "required_permission": tool.spec.required_permission,
            }
            for tool in cls._tools.values()
        ]

    @classmethod
    def clear(cls) -> None:
        cls._tools.clear()