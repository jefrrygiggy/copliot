"""Authenticated Web workflow for paused HIGH-risk multi-agent operations."""

from __future__ import annotations

from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from copilot.application.agent.approval_service import ApprovalService, compute_param_hash
from copilot.application.agent.workflow_service import (
    AgentApprovalDTO,
    ApprovalWorkflowError,
    ApprovalWorkflowService,
)
from copilot.application.audit.service import AuditLogService
from copilot.application.chat.dto import ChatMessageDTO
from copilot.application.ports import UnitOfWork
from copilot.dependencies import get_uow
from copilot.domain.auth.value_objects import SecurityContext
from copilot.infrastructure.repositories.agent_approvals import AgentApprovalRepository
from copilot.interfaces.users.router import get_security_context
from copilot.multi_agent.engine import resume_after_approval

router = APIRouter(prefix="/agent-approvals", tags=["Agent approvals"])


class DecisionRequest(BaseModel):
    decision: Literal["approve", "reject"]
    reason: str | None = Field(default=None, max_length=500)


class ApprovalResponse(BaseModel):
    id: str
    session_id: str
    requester_id: str
    question: str
    payload: dict[str, Any]
    status: str
    approver_id: str | None
    reason: str | None
    result_answer: str | None
    result_message_id: str | None
    created_at: str | None
    updated_at: str | None


def _response(item: AgentApprovalDTO) -> ApprovalResponse:
    return ApprovalResponse(
        id=item.id,
        session_id=item.session_id,
        requester_id=item.requester_id,
        question=item.question,
        payload=item.payload,
        status=item.status,
        approver_id=item.approver_id,
        reason=item.reason,
        result_answer=item.result_answer,
        result_message_id=item.result_message_id,
        created_at=item.created_at.isoformat() if item.created_at else None,
        updated_at=item.updated_at.isoformat() if item.updated_at else None,
    )


def _require_admin(ctx: SecurityContext) -> None:
    if not ctx.is_admin and not ctx.has_role("ADMIN"):
        raise HTTPException(status_code=403, detail="Administrator approval required")


@router.get("", response_model=list[ApprovalResponse], summary="List approval requests")
async def list_approvals(
    ctx: Annotated[SecurityContext, Depends(get_security_context)],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
    status: str | None = "pending",
    limit: int = 100,
) -> list[ApprovalResponse]:
    _require_admin(ctx)
    service = ApprovalWorkflowService(AgentApprovalRepository(uow.session))
    try:
        items = await service.list_for_admin(
            tenant_id=ctx.tenant_id, status=status or None, limit=limit
        )
    except ApprovalWorkflowError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return [_response(item) for item in items]


@router.get("/{approval_id}", response_model=ApprovalResponse, summary="Get approval status")
async def get_approval(
    approval_id: str,
    ctx: Annotated[SecurityContext, Depends(get_security_context)],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> ApprovalResponse:
    service = ApprovalWorkflowService(AgentApprovalRepository(uow.session))
    try:
        item = await service.get_visible(
            approval_id,
            actor_id=ctx.user_id,
            tenant_id=ctx.tenant_id,
            is_admin=ctx.is_admin or ctx.has_role("ADMIN"),
        )
    except ApprovalWorkflowError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return _response(item)


@router.post(
    "/{approval_id}/decision",
    response_model=ApprovalResponse,
    summary="Approve or reject and resume the paused graph",
)
async def decide_approval(
    approval_id: str,
    request: DecisionRequest,
    ctx: Annotated[SecurityContext, Depends(get_security_context)],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> ApprovalResponse:
    _require_admin(ctx)
    workflow = ApprovalWorkflowService(AgentApprovalRepository(uow.session))
    approved = request.decision == "approve"
    try:
        item = await workflow.decide(
            approval_id,
            approver_id=ctx.user_id,
            tenant_id=ctx.tenant_id,
            approved=approved,
            reason=request.reason,
        )
    except ApprovalWorkflowError as exc:
        status_code = 404 if "not found" in str(exc).lower() else 409
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc

    payload = item.payload
    tool_name = str(payload.get("tool_name", ""))
    parameters = payload.get("parameters", {})
    if tool_name and isinstance(parameters, dict):
        expected_hash = str(payload.get("param_hash", ""))
        if expected_hash != compute_param_hash(parameters):
            await uow.rollback()
            raise HTTPException(status_code=409, detail="Approval payload integrity check failed")
        await ApprovalService(uow.session).record_decision(
            tool_name,
            item.requester_id,
            expected_hash,
            "allow" if approved else "deny",
            approver_id=ctx.user_id,
            reason=request.reason,
        )
    await AuditLogService(uow.session).record(
        action="agent.approval.approve" if approved else "agent.approval.reject",
        resource_type="agent_approval",
        resource_id=item.id,
        user_id=ctx.user_id,
    )
    # Persist the human verdict before resuming an external model/tool workflow.
    await uow.commit()

    try:
        result = await resume_after_approval(item.session_id, approved)
        answer = result.answer or (
            "高风险操作已获批准并执行完成。" if approved else "高风险操作已被拒绝，未执行任何变更。"
        )
        message_id = str(uuid4())
        await uow.chat_repo.add_message(
            ChatMessageDTO(
                id=message_id,
                session_id=item.session_id,
                role="assistant",
                content=answer,
                token_count=0,
            )
        )
        completed = await workflow.finish(
            item.id, answer=answer, message_id=message_id
        )
        await uow.commit()
        return _response(completed)
    except Exception:
        await uow.rollback()
        failed = await workflow.finish(
            item.id,
            answer="审批结果已记录，但恢复工作流失败，请查看系统日志后重试。",
            message_id=None,
            failed=True,
        )
        await uow.commit()
        return _response(failed)
