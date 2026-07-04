from __future__ import annotations

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.infrastructure.database.models.knowledge_gap import KnowledgeGapModel


class KnowledgeGapRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, gap: KnowledgeGapModel) -> KnowledgeGapModel:
        # If existing gap with same question + type, increment frequency instead
        existing = await self.session.execute(
            select(KnowledgeGapModel).where(
                KnowledgeGapModel.question == gap.question,
                KnowledgeGapModel.gap_type == gap.gap_type,
                KnowledgeGapModel.status == "OPEN",
            )
        )
        existing_gap = existing.scalar_one_or_none()
        if existing_gap:
            existing_gap.frequency += 1
            await self.session.flush()
            return existing_gap

        self.session.add(gap)
        await self.session.flush()
        return gap

    async def list_gaps(
        self, status: str | None = None, offset: int = 0, limit: int = 20
    ) -> list[KnowledgeGapModel]:
        query = select(KnowledgeGapModel)
        if status:
            query = query.where(KnowledgeGapModel.status == status)
        query = query.order_by(KnowledgeGapModel.frequency.desc()).offset(offset).limit(limit)
        result = await self.session.execute(query)
        return list(result.scalars().all())

    async def get_by_id(self, gap_id: str) -> KnowledgeGapModel | None:
        result = await self.session.execute(
            select(KnowledgeGapModel).where(KnowledgeGapModel.id == gap_id)
        )
        return result.scalar_one_or_none()

    async def resolve(self, gap_id: str) -> None:
        await self.session.execute(
            update(KnowledgeGapModel).where(KnowledgeGapModel.id == gap_id).values(status="RESOLVED")
        )

    async def get_statistics(self) -> dict:
        total_result = await self.session.execute(
            select(func.count()).select_from(KnowledgeGapModel)
        )
        open_result = await self.session.execute(
            select(func.count())
            .select_from(KnowledgeGapModel)
            .where(KnowledgeGapModel.status == "OPEN")
        )
        by_type_result = await self.session.execute(
            select(KnowledgeGapModel.gap_type, func.count()).group_by(
                KnowledgeGapModel.gap_type
            )
        )
        return {
            "total": total_result.scalar_one(),
            "open": open_result.scalar_one(),
            "by_type": {row[0]: row[1] for row in by_type_result.all()},
        }
