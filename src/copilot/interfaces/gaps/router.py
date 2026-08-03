"""Tenant-scoped Knowledge Gap governance API."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from copilot.application.knowledge_gap.service import KnowledgeGapService
from copilot.application.ports import SystemSettingsRepositoryPort, UnitOfWork
from copilot.application.system_settings.service import SystemSettingsService
from copilot.dependencies import get_system_settings_repository, get_uow
from copilot.domain.auth.value_objects import SecurityContext
from copilot.interfaces.users.router import require_permission

router = APIRouter(prefix="/gaps", tags=["Knowledge Gap"])


class GapTriageRequest(BaseModel):
    business_weight: float = Field(default=1.0, ge=0.1, le=10.0)
    category: str = Field(default="general", min_length=1, max_length=100)
    assigned_to: str | None = None
    target_score: float = Field(default=0.75, ge=0.0, le=1.0)
    min_improvement: float = Field(default=0.05, ge=0.0, le=1.0)


class GapVerifyRequest(BaseModel):
    document_id: str = Field(min_length=1, max_length=36)
    ground_truth: str = Field(min_length=1, max_length=10000)


class GapRemediationRequest(BaseModel):
    document_id: str = Field(min_length=1, max_length=36)
    ground_truth: str = Field(min_length=1, max_length=10000)


def _serialize_gap(gap: Any) -> dict[str, Any]:
    question_count = int(gap.question_count or gap.frequency or 1)
    failure_count = int(gap.failure_count or gap.frequency or 0)
    return {
        "id": str(gap.id),
        "question": gap.question,
        "gap_type": gap.gap_type,
        "frequency": gap.frequency,
        "question_count": question_count,
        "failure_count": failure_count,
        "failure_rate": round(failure_count / max(question_count, 1), 4),
        "business_weight": gap.business_weight,
        "priority_score": gap.priority_score,
        "category": gap.category,
        "assigned_to": gap.assigned_to,
        "remediation_document_id": gap.remediation_document_id,
        "remediation_document_version": gap.remediation_document_version,
        "remediation_ground_truth": gap.remediation_ground_truth,
        "verification_requested_by": gap.verification_requested_by,
        "verification_requested_at": (str(gap.verification_requested_at) if gap.verification_requested_at else None),
        "evaluation_dataset_id": gap.evaluation_dataset_id,
        "baseline_score": gap.baseline_score,
        "baseline_metrics": gap.baseline_metrics,
        "latest_score": gap.latest_score,
        "latest_metrics": gap.latest_metrics,
        "target_score": gap.target_score,
        "min_improvement": gap.min_improvement,
        "verification_attempts": gap.verification_attempts,
        "resolution_notes": gap.resolution_notes,
        "last_evaluation_error": gap.last_evaluation_error,
        "last_evaluated_at": (str(gap.last_evaluated_at) if gap.last_evaluated_at else None),
        "status": gap.status,
        "resolved_at": str(gap.resolved_at) if gap.resolved_at else None,
        "created_at": str(gap.created_at) if gap.created_at else None,
        "updated_at": str(gap.updated_at) if gap.updated_at else None,
    }


@router.get("")
@router.get("/")
async def list_gaps(
    ctx: Annotated[SecurityContext, Depends(require_permission("gap:read"))],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
    status: str | None = None,
    page: int = 1,
    size: int = 20,
    offset: int | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    resolved_offset = offset if offset is not None else (page - 1) * size
    resolved_limit = limit if limit is not None else size
    gaps = await KnowledgeGapService(uow.session).list_gaps(
        status,
        resolved_offset,
        resolved_limit,
        tenant_id=ctx.tenant_id,
    )
    return [_serialize_gap(gap) for gap in gaps]


@router.get("/statistics")
async def gap_statistics(
    ctx: Annotated[SecurityContext, Depends(require_permission("gap:read"))],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> dict[str, Any]:
    return await KnowledgeGapService(uow.session).get_statistics(ctx.tenant_id)


@router.get("/top")
async def top_knowledge_gaps(
    ctx: Annotated[SecurityContext, Depends(require_permission("gap:read"))],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
    settings_repository: Annotated[SystemSettingsRepositoryPort, Depends(get_system_settings_repository)],
    limit: Annotated[int | None, Query(ge=1, le=100)] = None,
) -> list[dict[str, Any]]:
    """Push the tenant's highest-scoring open items to knowledge operators."""

    effective_limit = limit
    if effective_limit is None:
        effective_limit = int(await SystemSettingsService(settings_repository).get_value("knowledge_gap_top_n"))
    gaps = await KnowledgeGapService(uow.session).get_top_priorities(ctx.tenant_id, effective_limit)
    return [_serialize_gap(gap) for gap in gaps]


@router.get("/{gap_id}")
async def get_gap(
    gap_id: str,
    ctx: Annotated[SecurityContext, Depends(require_permission("gap:read"))],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> dict[str, Any]:
    gap = await KnowledgeGapService(uow.session).get_gap(gap_id, ctx.tenant_id)
    return _serialize_gap(gap)


@router.get("/{gap_id}/detail")
async def get_gap_detail(
    gap_id: str,
    ctx: Annotated[SecurityContext, Depends(require_permission("gap:read"))],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> dict[str, Any]:
    service = KnowledgeGapService(uow.session)
    gap = await service.get_gap(gap_id, ctx.tenant_id)
    occurrences = await service.get_occurrences(gap_id, ctx.tenant_id)
    records = await service.get_evaluation_records(gap_id, ctx.tenant_id)
    return {
        "gap": _serialize_gap(gap),
        "occurrences": [
            {
                "id": str(item.id),
                "source_type": item.source_type,
                "source_id": item.source_id,
                "user_id": item.user_id,
                "question": item.question,
                "answer_snapshot": item.answer_snapshot,
                "reason": item.reason,
                "details": item.details,
                "created_at": str(item.created_at) if item.created_at else None,
            }
            for item in occurrences
        ],
        "evaluation_records": [
            {
                "id": str(record.id),
                "run_phase": record.run_phase,
                "recall_at_k": record.recall_at_k,
                "mrr": record.mrr,
                "faithfulness": record.faithfulness,
                "context_precision": record.context_precision,
                "answer_relevancy": record.answer_relevancy,
                "completeness": record.completeness,
                "judge_reasoning": record.judge_reasoning,
                "created_at": (str(record.created_at) if record.created_at else None),
            }
            for record in records
        ],
    }


@router.post("/{gap_id}/triage")
async def triage_gap(
    gap_id: str,
    req: GapTriageRequest,
    ctx: Annotated[SecurityContext, Depends(require_permission("gap:write"))],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> dict[str, Any]:
    service = KnowledgeGapService(uow.session)
    gap = await service.triage_gap(
        ctx,
        gap_id,
        business_weight=req.business_weight,
        category=req.category,
        assigned_to=req.assigned_to,
        target_score=req.target_score,
        min_improvement=req.min_improvement,
    )
    response = _serialize_gap(gap)
    await uow.commit()
    return response


@router.post("/{gap_id}/remediation")
async def prepare_gap_remediation(
    gap_id: str,
    req: GapRemediationRequest,
    ctx: Annotated[SecurityContext, Depends(require_permission("gap:write"))],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> dict[str, Any]:
    """Bind repaired content and automatically regress it after indexing."""

    result = await KnowledgeGapService(uow.session).prepare_remediation(
        ctx,
        gap_id,
        document_id=req.document_id,
        ground_truth=req.ground_truth,
    )
    await uow.commit()
    return {
        "gap_id": result.gap_id,
        "document_id": result.document_id,
        "document_version": result.document_version,
        "baseline_score": result.baseline_score,
        "baseline_metrics": result.baseline_metrics,
        "status": result.status,
        "queued": result.queued,
    }


@router.post("/{gap_id}/verify")
async def verify_gap_remediation(
    gap_id: str,
    req: GapVerifyRequest,
    ctx: Annotated[SecurityContext, Depends(require_permission("gap:write"))],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> dict[str, Any]:
    """Rerun the gap category and automatically archive recovered quality."""

    result = await KnowledgeGapService(uow.session).verify_remediation(
        ctx,
        gap_id,
        document_id=req.document_id,
        ground_truth=req.ground_truth,
    )
    await uow.commit()
    return {
        "gap_id": result.gap_id,
        "category": result.category,
        "evaluated_count": result.evaluated_count,
        "baseline_score": result.baseline_score,
        "latest_score": result.latest_score,
        "improvement": result.improvement,
        "target_score": result.target_score,
        "archived": result.archived,
        "status": result.status,
    }


@router.post("/{gap_id}/resolve")
async def resolve_gap(
    gap_id: str,
    ctx: Annotated[SecurityContext, Depends(require_permission("gap:write"))],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> dict[str, str]:
    """Legacy manual closure; verified remediation uses automatic archiving."""

    service = KnowledgeGapService(uow.session)
    await service.resolve_gap(ctx, gap_id)
    await uow.commit()
    return {"status": "resolved"}
