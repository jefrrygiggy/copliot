"""SQLAlchemy adapter for multi-agent approval requests."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.application.agent.workflow_service import AgentApprovalDTO, ApprovalStatus
from copilot.infrastructure.database.models.agent_approval import AgentApprovalRequestModel


class AgentApprovalRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    @staticmethod
    def _dto(row: AgentApprovalRequestModel) -> AgentApprovalDTO:
        return AgentApprovalDTO(
            id=str(row.id),
            session_id=row.session_id,
            requester_id=row.requester_id,
            tenant_id=row.tenant_id,
            question=row.question,
            payload=dict(row.payload or {}),
            status=row.status,  # type: ignore[arg-type]
            approver_id=row.approver_id,
            reason=row.reason,
            result_answer=row.result_answer,
            result_message_id=row.result_message_id,
            decided_at=row.decided_at,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    async def create(self, approval: AgentApprovalDTO) -> AgentApprovalDTO:
        row = AgentApprovalRequestModel(
            id=approval.id,
            session_id=approval.session_id,
            requester_id=approval.requester_id,
            tenant_id=approval.tenant_id,
            question=approval.question,
            payload=approval.payload,
            status=approval.status,
        )
        self._session.add(row)
        await self._session.flush()
        return self._dto(row)

    async def find_pending(self, session_id: str, requester_id: str) -> AgentApprovalDTO | None:
        result = await self._session.execute(
            select(AgentApprovalRequestModel)
            .where(
                AgentApprovalRequestModel.session_id == session_id,
                AgentApprovalRequestModel.requester_id == requester_id,
                AgentApprovalRequestModel.status == "pending",
            )
            .order_by(desc(AgentApprovalRequestModel.created_at))
            .limit(1)
        )
        row = result.scalar_one_or_none()
        return self._dto(row) if row else None

    async def get(self, approval_id: str, *, for_update: bool = False) -> AgentApprovalDTO | None:
        stmt = select(AgentApprovalRequestModel).where(AgentApprovalRequestModel.id == approval_id)
        if for_update:
            stmt = stmt.with_for_update()
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        return self._dto(row) if row else None

    async def list(self, *, tenant_id: str, status: str | None, limit: int) -> list[AgentApprovalDTO]:
        stmt = select(AgentApprovalRequestModel).where(
            AgentApprovalRequestModel.tenant_id == tenant_id
        )
        if status:
            stmt = stmt.where(AgentApprovalRequestModel.status == status)
        rows = (
            await self._session.execute(
                stmt.order_by(desc(AgentApprovalRequestModel.created_at)).limit(limit)
            )
        ).scalars().all()
        return [self._dto(row) for row in rows]

    async def set_decision(
        self,
        approval_id: str,
        *,
        status: ApprovalStatus,
        approver_id: str,
        reason: str | None,
    ) -> AgentApprovalDTO:
        row = await self._required_row(approval_id)
        row.status = status
        row.approver_id = approver_id
        row.reason = reason
        row.decided_at = datetime.now(UTC)
        await self._session.flush()
        await self._session.refresh(row)
        return self._dto(row)

    async def set_result(
        self,
        approval_id: str,
        *,
        status: ApprovalStatus,
        result_answer: str,
        result_message_id: str | None,
    ) -> AgentApprovalDTO:
        row = await self._required_row(approval_id)
        row.status = status
        row.result_answer = result_answer
        row.result_message_id = result_message_id
        await self._session.flush()
        await self._session.refresh(row)
        return self._dto(row)

    async def _required_row(self, approval_id: str) -> AgentApprovalRequestModel:
        row = (
            await self._session.execute(
                select(AgentApprovalRequestModel)
                .where(AgentApprovalRequestModel.id == approval_id)
                .with_for_update()
            )
        ).scalar_one_or_none()
        if row is None:
            raise ValueError("Approval request not found")
        return row
