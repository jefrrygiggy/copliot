"""Base abstractions for Agent tools."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)
    required_permission: str | None = None
    risk_level: RiskLevel = RiskLevel.LOW


@dataclass
class ToolResult:
    success: bool
    data: dict = field(default_factory=dict)
    error: str | None = None
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ApprovalDecision:
    """A persisted explicit allow/deny verdict for a HIGH-risk tool call.

    The default verdict when no record exists is ``"deny"`` (deny-by-default):
    a HIGH-risk tool is never auto-approved. ``is_admin`` does NOT bypass
    approval -- administrators are approvers, not auto-executors. A persisted
    ``ApprovalDecision`` is keyed by ``(tool_name, user_id, param_hash)`` so
    that an approval granted for one parameter set cannot be replayed against a
    different one.

    ``param_hash`` is ``sha256(json.dumps(parameters, sort_keys=True))[:16]``
    so that two calls with structurally identical parameters collide on the
    same decision row.
    """

    tool_name: str
    user_id: str
    param_hash: str
    verdict: Literal["allow", "deny"]
    approver_id: str
    created_at: datetime | None = None


class BaseTool(ABC):
    spec: ToolSpec

    @abstractmethod
    async def execute(self, **kwargs) -> ToolResult:
        """Execute the tool with given parameters."""
        ...
