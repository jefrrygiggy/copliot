"""Approval service for HIGH-risk tool invocations (requirement 6).

A HIGH-risk tool may only execute when a persisted, explicit ``allow`` verdict
exists for ``(tool_name, user_id, param_hash)``. When no record exists the
decision is ``deny`` (deny-by-default). ``is_admin`` does NOT bypass approval:
administrators are approvers, not auto-executors.

The service is backed by :class:`ToolApprovalModel` via a real async DB session
when one is available. When the DB cannot be reached (for example, in unit
tests that do not stand up MySQL) the executor injects an in-memory
fallback via :meth:`set_in_memory_store` so the deny-by-default contract and
explicit-approval contract can still be exercised without infrastructure.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.agent.tools.base import ApprovalDecision
from copilot.infrastructure.database.models.tool_approval import ToolApprovalModel


def compute_param_hash(parameters: dict[str, Any]) -> str:
    """Stable hash of a parameter dict.

    ``sha256(json.dumps(parameters, sort_keys=True))[:16]`` so two calls with
    structurally identical parameters collide on the same decision row, while
    any difference in values produces a different row.
    """
    payload = json.dumps(parameters, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class ApprovalService:
    """Persisted allow/deny verdicts for HIGH-risk tool invocations."""

    def __init__(self, session: AsyncSession | None = None) -> None:
        self._session = session
        # In-memory fallback used only when no DB session is wired (tests).
        # Keyed by (tool_name, user_id, param_hash) -> ApprovalDecision.
        self._in_memory: dict[tuple[str, str, str], ApprovalDecision] = {}

    def set_in_memory_store(self, store: dict[tuple[str, str, str], ApprovalDecision]) -> None:
        """Replace the in-memory fallback store (test seam)."""
        self._in_memory = dict(store)

    async def get_decision(
        self,
        tool_name: str,
        user_id: str,
        param_hash: str,
    ) -> ApprovalDecision | None:
        """Return the persisted verdict, or ``None`` when no record exists.

        ``None`` means "no explicit decision" which the executor MUST treat as
        deny-by-default. It never means allow.
        """
        if self._session is None:
            return self._in_memory.get((tool_name, user_id, param_hash))

        try:
            stmt = (
                select(ToolApprovalModel)
                .where(
                    ToolApprovalModel.tool_name == tool_name,
                    ToolApprovalModel.user_id == user_id,
                    ToolApprovalModel.param_hash == param_hash,
                )
                .order_by(desc(ToolApprovalModel.created_at))
                .limit(1)
            )
            result = await self._session.execute(stmt)
            row = result.scalar_one_or_none()
        except Exception:
            # DB failure must fail closed: no persisted allow -> deny.
            return None
        if row is None:
            return None
        return ApprovalDecision(
            tool_name=row.tool_name,
            user_id=row.user_id,
            param_hash=row.param_hash,
            verdict=row.verdict,  # type: ignore[arg-type]
            approver_id=row.approver_id,
            created_at=row.created_at,
        )

    async def record_decision(
        self,
        tool_name: str,
        user_id: str,
        param_hash: str,
        verdict: str,
        approver_id: str,
        reason: str | None = None,
    ) -> ApprovalDecision:
        """Persist (or in-memory-store) an explicit allow/deny verdict."""
        if verdict not in ("allow", "deny"):
            raise ValueError("verdict must be 'allow' or 'deny'")
        decision = ApprovalDecision(
            tool_name=tool_name,
            user_id=user_id,
            param_hash=param_hash,
            verdict=verdict,  # type: ignore[arg-type]
            approver_id=approver_id,
            created_at=datetime.now(UTC),
        )
        if self._session is None:
            self._in_memory[(tool_name, user_id, param_hash)] = decision
            return decision
        existing = (
            await self._session.execute(
                select(ToolApprovalModel).where(
                    ToolApprovalModel.tool_name == tool_name,
                    ToolApprovalModel.user_id == user_id,
                    ToolApprovalModel.param_hash == param_hash,
                )
            )
        ).scalar_one_or_none()
        if existing is None:
            model = ToolApprovalModel(
                id=str(uuid4()),
                tool_name=tool_name,
                user_id=user_id,
                param_hash=param_hash,
                verdict=verdict,
                approver_id=approver_id,
                reason=reason,
            )
            self._session.add(model)
        else:
            existing.verdict = verdict
            existing.approver_id = approver_id
            existing.reason = reason
        await self._session.flush()
        return decision
