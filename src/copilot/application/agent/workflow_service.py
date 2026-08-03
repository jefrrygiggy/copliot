"""Application service for the persisted multi-agent human-approval workflow."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Protocol
from uuid import uuid4

ApprovalStatus = Literal[
    "pending", "approved", "rejected", "completed", "failed"
]


@dataclass(slots=True)
class AgentApprovalDTO:
    id: str
    session_id: str
    requester_id: str
    tenant_id: str
    question: str
    payload: dict[str, Any]
    status: ApprovalStatus
    approver_id: str | None = None
    reason: str | None = None
    result_answer: str | None = None
    result_message_id: str | None = None
    decided_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class ApprovalWorkflowRepositoryPort(Protocol):
    async def create(self, approval: AgentApprovalDTO) -> AgentApprovalDTO: ...
    async def find_pending(self, session_id: str, requester_id: str) -> AgentApprovalDTO | None: ...
    async def get(self, approval_id: str, *, for_update: bool = False) -> AgentApprovalDTO | None: ...
    async def list(self, *, tenant_id: str, status: str | None, limit: int) -> list[AgentApprovalDTO]: ...
    async def set_decision(
        self, approval_id: str, *, status: ApprovalStatus, approver_id: str, reason: str | None
    ) -> AgentApprovalDTO: ...
    async def set_result(
        self,
        approval_id: str,
        *,
        status: ApprovalStatus,
        result_answer: str,
        result_message_id: str | None,
    ) -> AgentApprovalDTO: ...


class ApprovalWorkflowError(ValueError):
    """Raised for a missing or invalid approval state transition."""


class ApprovalWorkflowService:
    def __init__(self, repository: ApprovalWorkflowRepositoryPort, id_factory: Any = None) -> None:
        self._repository = repository
        self._ids = id_factory or _UuidFactory()

    async def create_pending(
        self,
        *,
        session_id: str,
        requester_id: str,
        tenant_id: str,
        question: str,
        payload: dict[str, Any],
    ) -> AgentApprovalDTO:
        existing = await self._repository.find_pending(session_id, requester_id)
        if existing is not None:
            return existing
        return await self._repository.create(
            AgentApprovalDTO(
                id=self._ids.new_id(),
                session_id=session_id,
                requester_id=requester_id,
                tenant_id=tenant_id,
                question=question,
                payload=payload,
                status="pending",
            )
        )

    async def list_for_admin(
        self, *, tenant_id: str, status: str | None = None, limit: int = 100
    ) -> list[AgentApprovalDTO]:
        if status not in {None, "pending", "approved", "rejected", "completed", "failed"}:
            raise ApprovalWorkflowError("Invalid approval status")
        return await self._repository.list(
            tenant_id=tenant_id, status=status, limit=max(1, min(limit, 200))
        )

    async def get_visible(
        self, approval_id: str, *, actor_id: str, tenant_id: str, is_admin: bool
    ) -> AgentApprovalDTO:
        item = await self._repository.get(approval_id)
        if item is None or item.tenant_id != tenant_id:
            raise ApprovalWorkflowError("Approval request not found")
        if not is_admin and item.requester_id != actor_id:
            raise ApprovalWorkflowError("Approval request not found")
        return item

    async def decide(
        self,
        approval_id: str,
        *,
        approver_id: str,
        tenant_id: str,
        approved: bool,
        reason: str | None,
    ) -> AgentApprovalDTO:
        item = await self._repository.get(approval_id, for_update=True)
        if item is None or item.tenant_id != tenant_id:
            raise ApprovalWorkflowError("Approval request not found")
        if item.status != "pending":
            raise ApprovalWorkflowError("Approval request has already been decided")
        if item.requester_id == approver_id:
            raise ApprovalWorkflowError("Requester cannot approve their own operation")
        if not approved and not (reason or "").strip():
            raise ApprovalWorkflowError("A rejection reason is required")
        return await self._repository.set_decision(
            approval_id,
            status="approved" if approved else "rejected",
            approver_id=approver_id,
            reason=(reason or "").strip() or None,
        )

    async def finish(
        self,
        approval_id: str,
        *,
        answer: str,
        message_id: str | None,
        failed: bool = False,
    ) -> AgentApprovalDTO:
        return await self._repository.set_result(
            approval_id,
            status="failed" if failed else "completed",
            result_answer=answer,
            result_message_id=message_id,
        )


class _UuidFactory:
    def new_id(self) -> str:
        return str(uuid4())
