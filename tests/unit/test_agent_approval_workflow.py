from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from copilot.application.agent.workflow_service import (
    AgentApprovalDTO,
    ApprovalWorkflowError,
    ApprovalWorkflowService,
)

pytestmark = pytest.mark.asyncio


class _Ids:
    def new_id(self) -> str:
        return "approval-1"


class _Repo:
    def __init__(self) -> None:
        self.items: dict[str, AgentApprovalDTO] = {}

    async def create(self, item: AgentApprovalDTO) -> AgentApprovalDTO:
        self.items[item.id] = item
        return item

    async def find_pending(self, session_id: str, requester_id: str):
        return next(
            (
                item
                for item in self.items.values()
                if item.session_id == session_id
                and item.requester_id == requester_id
                and item.status == "pending"
            ),
            None,
        )

    async def get(self, approval_id: str, *, for_update: bool = False):
        del for_update
        return self.items.get(approval_id)

    async def list(self, *, tenant_id: str, status: str | None, limit: int):
        values = [x for x in self.items.values() if x.tenant_id == tenant_id and (not status or x.status == status)]
        return values[:limit]

    async def set_decision(self, approval_id: str, **changes: Any):
        item = replace(self.items[approval_id], **changes)
        self.items[approval_id] = item
        return item

    async def set_result(self, approval_id: str, **changes: Any):
        item = replace(self.items[approval_id], **changes)
        self.items[approval_id] = item
        return item


async def test_create_pending_is_idempotent_per_session_and_requester() -> None:
    repo = _Repo()
    service = ApprovalWorkflowService(repo, _Ids())
    first = await service.create_pending(
        session_id="s",
        requester_id="u",
        tenant_id="t",
        question="q",
        payload={"tool_name": "delete"},
    )
    second = await service.create_pending(
        session_id="s", requester_id="u", tenant_id="t", question="different", payload={}
    )
    assert first.id == second.id
    assert len(repo.items) == 1


async def test_separation_of_duties_and_rejection_reason() -> None:
    repo = _Repo()
    service = ApprovalWorkflowService(repo, _Ids())
    await service.create_pending(session_id="s", requester_id="requester", tenant_id="t", question="q", payload={})
    with pytest.raises(ApprovalWorkflowError, match="own operation"):
        await service.decide("approval-1", approver_id="requester", tenant_id="t", approved=True, reason=None)
    with pytest.raises(ApprovalWorkflowError, match="reason"):
        await service.decide("approval-1", approver_id="admin", tenant_id="t", approved=False, reason="")


async def test_decision_is_single_use_and_can_finish() -> None:
    repo = _Repo()
    service = ApprovalWorkflowService(repo, _Ids())
    await service.create_pending(session_id="s", requester_id="u", tenant_id="t", question="q", payload={})
    decided = await service.decide("approval-1", approver_id="admin", tenant_id="t", approved=True, reason="reviewed")
    assert decided.status == "approved"
    with pytest.raises(ApprovalWorkflowError, match="already"):
        await service.decide("approval-1", approver_id="admin-2", tenant_id="t", approved=True, reason=None)
    completed = await service.finish("approval-1", answer="done", message_id="m")
    assert completed.status == "completed"
    assert completed.result_message_id == "m"
