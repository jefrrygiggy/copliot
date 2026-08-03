"""SQLAlchemy model for persisted HIGH-risk tool approval decisions.

A row here is an explicit, human-issued allow/deny verdict for executing a
HIGH-risk tool with a specific parameter set for a specific user. Absence of a
row means ``deny`` (deny-by-default): HIGH-risk tools are never auto-approved.
"""

from __future__ import annotations

from sqlalchemy import String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from copilot.infrastructure.database.models.base import Base, TimestampMixin, UUIDMixin


class ToolApprovalModel(Base, UUIDMixin, TimestampMixin):
    """Persisted approval decision for a HIGH-risk tool invocation.

    Uniqueness is enforced on ``(tool_name, user_id, param_hash)`` so that at
    most one verdict governs a given (user, tool, parameter-set) triple. The
    latest row wins on lookup; the unique constraint keeps the table from
    fragmenting into stale duplicates.
    """

    __tablename__ = "tool_approvals"
    __table_args__ = (
        UniqueConstraint(
            "tool_name",
            "user_id",
            "param_hash",
            name="uq_tool_approvals_tool_user_param",
        ),
    )

    tool_name: Mapped[str] = mapped_column(String(100))
    user_id: Mapped[str] = mapped_column(String(36))
    param_hash: Mapped[str] = mapped_column(String(64))
    verdict: Mapped[str] = mapped_column(String(10))  # 'allow' or 'deny'
    approver_id: Mapped[str] = mapped_column(String(36))
    reason: Mapped[str | None] = mapped_column(String(500), nullable=True)
