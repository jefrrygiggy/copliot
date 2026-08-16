"""Evaluation API router -- datasets, run, history, dashboard."""

from __future__ import annotations

from contextlib import suppress
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.application.audit.service import AuditLogService
from copilot.application.evaluation.dto import (
    DashboardResponse,
    DatasetBulkCreateRequest,
    DatasetCreateRequest,
)
from copilot.application.evaluation.experiment import run_experiment
from copilot.application.evaluation.service import EvaluationService
from copilot.dependencies import get_db
from copilot.domain.auth.value_objects import SecurityContext
from copilot.interfaces.users.router import get_current_user, require_permission

router = APIRouter(prefix="/evaluation", tags=["Evaluation"])


@router.post("/datasets")
async def create_dataset(
    req: DatasetCreateRequest,
    ctx: Annotated[SecurityContext, Depends(require_permission("evaluation:run"))],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    service = EvaluationService(db)
    dataset = await service.add_dataset(
        question=req.question,
        ground_truth=req.ground_truth,
        expected_documents=req.expected_documents,
        expected_evidence=req.expected_evidence,
        tenant_id=ctx.tenant_id,
        category=req.category,
    )
    await db.commit()
    return {
        "id": str(dataset.id),
        "question": dataset.question,
        "ground_truth": dataset.ground_truth,
        "expected_documents": dataset.expected_documents,
        "expected_evidence": dataset.expected_evidence,
        "category": dataset.category,
    }


@router.post("/datasets/bulk")
async def create_datasets_bulk(
    req: DatasetBulkCreateRequest,
    ctx: Annotated[SecurityContext, Depends(require_permission("evaluation:run"))],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    """Create multiple evaluation dataset items in a single request."""
    service = EvaluationService(db)
    created = []
    for item in req.items:
        dataset = await service.add_dataset(
            question=item.question,
            ground_truth=item.ground_truth,
            expected_documents=item.expected_documents,
            expected_evidence=item.expected_evidence,
            tenant_id=ctx.tenant_id,
            category=item.category,
        )
        created.append(str(dataset.id))
    await db.commit()
    return {
        "name": req.name,
        "total": len(created),
        "dataset_ids": created,
    }


@router.get("/metrics")
async def evaluation_metrics(
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    """Return aggregate RAG quality metrics for the dashboard."""
    service = EvaluationService(db)
    dashboard = await service.get_dashboard()
    return {
        "avg_faithfulness": dashboard["faithfulness"],
        "avg_relevance": dashboard["answer_relevancy"],
        "avg_context_precision": dashboard["context_precision"],
        "avg_context_recall": dashboard["recall_at_5"],
        "total_records": dashboard["total_evaluations"],
    }


@router.get("/datasets")
async def list_datasets(
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[dict[str, Any]]:
    service = EvaluationService(db)
    datasets = await service.repo.list_datasets(limit=100)
    return [
        {
            "id": str(d.id),
            "question": d.question,
            "ground_truth": d.ground_truth,
            "expected_documents": d.expected_documents,
            "expected_evidence": d.expected_evidence,
        }
        for d in datasets
    ]


@router.post("/run")
async def run_evaluation(
    ctx: Annotated[SecurityContext, Depends(require_permission("evaluation:run"))],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    service = EvaluationService(db)
    records = await service.run_evaluation(
        ctx.user_id,
        tenant_id=ctx.tenant_id,
        acl_fingerprint=ctx.acl_fingerprint(),
    )
    with suppress(Exception):
        await AuditLogService(db).record(
            "evaluation_run", "evaluation", user_id=ctx.user_id
        )
    await db.commit()
    return {
        "total": len(records),
        "records": [
            {
                "id": str(r.id),
                "dataset_id": str(r.dataset_id),
                "recall_at_k": r.recall_at_k,
                "mrr": r.mrr,
                "faithfulness": r.faithfulness,
                "context_precision": r.context_precision,
                "answer_relevancy": r.answer_relevancy,
                "completeness": r.completeness,
                "evidence_recall_at_k": r.evidence_recall_at_k,
                "evidence_precision_at_k": r.evidence_precision_at_k,
                "evidence_mrr": r.evidence_mrr,
                "evidence_text_coverage": r.evidence_text_coverage,
                "judge_reasoning": r.judge_reasoning,
                "llm_judge_scores": r.llm_judge_scores,
            }
            for r in records
        ],
    }


@router.get("/history")
async def evaluation_history(
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    limit: int = 20,
) -> list[dict[str, Any]]:
    service = EvaluationService(db)
    records = await service.get_history(limit)
    return [
        {
            "id": str(r.id),
            "dataset_id": str(r.dataset_id),
            "recall_at_k": r.recall_at_k,
            "mrr": r.mrr,
            "faithfulness": r.faithfulness,
            "context_precision": r.context_precision,
            "answer_relevancy": r.answer_relevancy,
            "completeness": r.completeness,
            "evidence_recall_at_k": r.evidence_recall_at_k,
            "evidence_precision_at_k": r.evidence_precision_at_k,
            "evidence_mrr": r.evidence_mrr,
            "evidence_text_coverage": r.evidence_text_coverage,
            "judge_reasoning": r.judge_reasoning,
            "llm_judge_scores": r.llm_judge_scores,
        }
        for r in records
    ]


@router.get("/dashboard", response_model=DashboardResponse)
async def dashboard(
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    service = EvaluationService(db)
    return await service.get_dashboard()


class ExperimentRequest(BaseModel):
    question: str
    top_k: int = 20


@router.post("/experiment")
async def run_rag_experiment(
    req: ExperimentRequest,
    ctx: Annotated[SecurityContext, Depends(require_permission("evaluation:run"))],
) -> dict[str, Any]:
    """Run 4 retrieval strategies on the same question for comparison."""
    from copilot.application.document.acl_service import ACLService
    from copilot.infrastructure.database.connection import async_session_factory

    accessible_doc_ids = None
    async with async_session_factory() as session:
        acl = await ACLService(session).build_filter(ctx.user_id)
        if not acl.is_admin:
            accessible_doc_ids = acl.accessible_document_ids

    result = await run_experiment(
        question=req.question,
        user_id=ctx.user_id,
        top_k=req.top_k,
        accessible_doc_ids=accessible_doc_ids,
    )
    return result
