"""Audit log service — record key actions for compliance."""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from copilot.infrastructure.database.models.audit_log import AuditLogModel


class AuditLogService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def record(
        self,
        action: str,
        resource_type: str,
        user_id: str | None = None,
        resource_id: str | None = None,
    ) -> AuditLogModel:
        log = AuditLogModel(
            id=str(uuid4()),
            user_id=user_id,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
        )
        self.session.add(log)
        await self.session.flush()
        return log
