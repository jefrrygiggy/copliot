"""Knowledge Gap API router."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.application.knowledge_gap.service import KnowledgeGapService
from copilot.dependencies import get_db
from copilot.infrastructure.database.models.user import UserModel
from copilot.interfaces.users.router import get_current_user

router = APIRouter(prefix="/gaps", tags=["Knowledge Gap"])


@router.get("")
@router.get("/")
async def list_gaps(
    status: str | None = None,
    page: int = 1,
    size: int = 20,
    offset: int | None = None,
    limit: int | None = None,
    user: UserModel = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[dict]:
    if offset is None:
        offset = (page - 1) * size
    if limit is None:
        limit = size
    service = KnowledgeGapService(db)
    gaps = await service.list_gaps(status, offset, limit)
    return [
        {
            "id": str(g.id),
            "question": g.question,
            "gap_type": g.gap_type,
            "frequency": g.frequency,
            "status": g.status,
            "created_at": str(g.created_at) if g.created_at else None,
        }
        for g in gaps
    ]


@router.get("/statistics")
async def gap_statistics(
    user: UserModel = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    service = KnowledgeGapService(db)
    return await service.get_statistics()


@router.get("/{gap_id}")
async def get_gap(
    gap_id: str,
    user: UserModel = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    service = KnowledgeGapService(db)
    gap = await service.get_gap(gap_id)
    return {
        "id": str(gap.id),
        "question": gap.question,
        "gap_type": gap.gap_type,
        "frequency": gap.frequency,
        "status": gap.status,
    }


@router.post("/{gap_id}/resolve")
async def resolve_gap(
    gap_id: str,
    user: UserModel = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, str]:
    service = KnowledgeGapService(db)
    await service.resolve_gap(gap_id)
    await db.commit()
    return {"status": "resolved"}
