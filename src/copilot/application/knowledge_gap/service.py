from __future__ import annotations

from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from copilot.domain.knowledge_gap.exceptions import GapNotFoundError
from copilot.infrastructure.database.models.knowledge_gap import KnowledgeGapModel
from copilot.infrastructure.repositories.knowledge_gap import KnowledgeGapRepository


class KnowledgeGapService:
    def __init__(self, session: AsyncSession) -> None:
        self.repo = KnowledgeGapRepository(session)

    async def record_gap(
        self, question: str, gap_type: str, tenant_id: str | None = None
    ) -> KnowledgeGapModel:
        return await self.repo.create(
            KnowledgeGapModel(
                id=str(uuid4()),
                tenant_id=tenant_id,
                question=question,
                gap_type=gap_type,
                frequency=1,
                status="OPEN",
            )
        )

    async def list_gaps(
        self, status: str | None = None, offset: int = 0, limit: int = 20
    ) -> list[KnowledgeGapModel]:
        return await self.repo.list_gaps(status, offset, limit)

    async def get_gap(self, gap_id: str) -> KnowledgeGapModel:
        gap = await self.repo.get_by_id(gap_id)
        if not gap:
            raise GapNotFoundError(f"Gap {gap_id} not found")
        return gap

    async def resolve_gap(self, gap_id: str) -> None:
        await self.get_gap(gap_id)
        await self.repo.resolve(gap_id)

    async def get_statistics(self) -> dict:
        return await self.repo.get_statistics()
