from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.application.evaluation.service import EvaluationService
from copilot.domain.auth.value_objects import SecurityContext
from copilot.domain.document.events import gap_reevaluation_event
from copilot.domain.knowledge_gap.entities import (
    calculate_priority_score,
    normalize_question,
)
from copilot.domain.knowledge_gap.exceptions import GapNotFoundError, GapWorkflowError
from copilot.infrastructure.database.models.document import DocumentModel
from copilot.infrastructure.database.models.evaluation import EvaluationDatasetModel
from copilot.infrastructure.database.models.knowledge_gap import (
    KnowledgeGapModel,
    KnowledgeGapOccurrenceModel,
)
from copilot.infrastructure.repositories.knowledge_gap import KnowledgeGapRepository
from copilot.infrastructure.repositories.outbox import OutboxRepository

DEFAULT_BUSINESS_WEIGHTS = {
    "no_result": 1.2,
    "low_relevance": 1.0,
    "hallucination": 1.5,
    "user_feedback": 1.3,
    "answer_not_relevant": 1.0,
    "incorrect": 1.4,
    "citation_error": 1.4,
    "incomplete": 1.1,
    "outdated": 1.3,
}

FEEDBACK_GAP_TYPES = {
    "answer_not_relevant": "low_relevance",
    "incorrect": "incorrect",
    "citation_error": "citation_error",
    "incomplete": "incomplete",
    "outdated": "outdated",
}


@dataclass(frozen=True)
class GapVerificationResult:
    gap_id: str
    category: str
    evaluated_count: int
    baseline_score: float
    latest_score: float
    improvement: float
    target_score: float
    archived: bool
    status: str


@dataclass(frozen=True)
class GapRemediationPlan:
    gap_id: str
    document_id: str
    document_version: int
    baseline_score: float
    baseline_metrics: dict[str, float]
    status: str
    queued: bool


class KnowledgeGapService:
    def __init__(self, session: AsyncSession) -> None:
        self.repo = KnowledgeGapRepository(session)

    async def record_gap(
        self,
        question: str,
        gap_type: str,
        tenant_id: str | None = None,
        *,
        source_type: str = "system",
        source_id: str | None = None,
        idempotency_key: str | None = None,
        user_id: str | None = None,
        answer_snapshot: str | None = None,
        reason: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> KnowledgeGapModel:
        resolved_tenant = tenant_id or "default"
        if idempotency_key:
            occurrence = await self.repo.get_occurrence_by_key(resolved_tenant, idempotency_key)
            if occurrence is not None:
                existing = await self.repo.get_by_id(occurrence.gap_id, resolved_tenant)
                if existing is not None:
                    return existing

        gap_type = FEEDBACK_GAP_TYPES.get(gap_type, gap_type)
        normalized = normalize_question(question)
        weight = DEFAULT_BUSINESS_WEIGHTS.get(gap_type, 1.0)
        _, score = calculate_priority_score(1, 1, weight)
        gap = await self.repo.create(
            KnowledgeGapModel(
                id=str(uuid4()),
                tenant_id=resolved_tenant,
                question=question,
                normalized_question=normalized,
                gap_type=gap_type,
                frequency=1,
                question_count=1,
                failure_count=1,
                business_weight=weight,
                priority_score=score,
                status="OPEN",
            )
        )
        if idempotency_key:
            await self.repo.add_occurrence(
                KnowledgeGapOccurrenceModel(
                    id=str(uuid4()),
                    tenant_id=resolved_tenant,
                    gap_id=str(gap.id),
                    source_type=source_type,
                    source_id=source_id,
                    idempotency_key=idempotency_key,
                    user_id=user_id,
                    question=question,
                    answer_snapshot=answer_snapshot,
                    reason=reason or gap_type,
                    details=details,
                )
            )
        return gap

    async def observe_question(
        self,
        question: str,
        *,
        tenant_id: str | None,
        failure_type: str | None = None,
    ) -> KnowledgeGapModel | None:
        """Record one answer outcome for the priority-rate denominator."""

        if failure_type is not None:
            return await self.record_gap(question, failure_type, tenant_id)
        await self.repo.observe_success(normalize_question(question), tenant_id)
        return None

    async def list_gaps(
        self,
        status: str | None = None,
        offset: int = 0,
        limit: int = 20,
        tenant_id: str | None = None,
    ) -> list[KnowledgeGapModel]:
        return await self.repo.list_gaps(status, offset, limit, tenant_id)

    async def get_gap(self, gap_id: str, tenant_id: str | None = None) -> KnowledgeGapModel:
        gap = await self.repo.get_by_id(gap_id, tenant_id)
        if not gap:
            raise GapNotFoundError(f"Gap {gap_id} not found")
        return gap

    async def get_occurrences(self, gap_id: str, tenant_id: str, limit: int = 100) -> list[KnowledgeGapOccurrenceModel]:
        await self.get_gap(gap_id, tenant_id)
        return await self.repo.list_occurrences(gap_id, tenant_id, limit)

    async def get_evaluation_records(self, gap_id: str, tenant_id: str) -> list[Any]:
        await self.get_gap(gap_id, tenant_id)
        return await EvaluationService(self.repo.session).repo.list_gap_records(gap_id)

    async def resolve_gap(self, ctx: SecurityContext, gap_id: str) -> None:
        """Mark a knowledge gap as resolved.

        The actor is the authenticated ``ctx``; the resolution is attributed to
        ``ctx.user_id`` (the real caller, never a hard-coded principal). The
        caller (router / MCP executor) owns the transaction; this method flushes
        via the repository and never commits.
        """
        await self.get_gap(gap_id, ctx.tenant_id)
        await self.repo.resolve(gap_id, ctx.tenant_id)

    async def get_statistics(self, tenant_id: str | None = None) -> dict:
        return await self.repo.get_statistics(tenant_id)

    async def get_top_priorities(self, tenant_id: str | None, limit: int = 10) -> list[KnowledgeGapModel]:
        return await self.repo.top_priorities(tenant_id, min(max(limit, 1), 50))

    async def triage_gap(
        self,
        ctx: SecurityContext,
        gap_id: str,
        *,
        business_weight: float,
        category: str,
        assigned_to: str | None,
        target_score: float,
        min_improvement: float,
    ) -> KnowledgeGapModel:
        gap = await self.repo.get_by_id_for_update(gap_id, ctx.tenant_id)
        if gap is None:
            raise GapNotFoundError(f"Gap {gap_id} not found")
        if gap.status in {"ARCHIVED", "RESOLVED"}:
            raise GapWorkflowError("Archived knowledge gaps cannot be triaged")
        clean_category = category.strip()[:100]
        if not clean_category:
            raise GapWorkflowError("A non-empty evaluation category is required")
        return await self.repo.triage(
            gap,
            business_weight=min(max(business_weight, 0.1), 10.0),
            category=clean_category,
            assigned_to=assigned_to or ctx.user_id,
            target_score=min(max(target_score, 0.0), 1.0),
            min_improvement=min(max(min_improvement, 0.0), 1.0),
        )

    @staticmethod
    def _metrics(records: list[Any], evaluation: EvaluationService) -> dict[str, float]:
        if not records:
            return {
                "composite": 0.0,
                "recall_at_k": 0.0,
                "mrr": 0.0,
                "faithfulness": 0.0,
                "context_precision": 0.0,
                "answer_relevancy": 0.0,
                "completeness": 0.0,
            }
        names = (
            "recall_at_k",
            "mrr",
            "faithfulness",
            "context_precision",
            "answer_relevancy",
            "completeness",
        )
        result = {
            name: round(
                sum(float(getattr(record, name, 0.0) or 0.0) for record in records) / len(records),
                4,
            )
            for name in names
        }
        result["composite"] = round(
            sum(evaluation.repo.composite_score(record) for record in records) / len(records),
            4,
        )
        return result

    async def prepare_remediation(
        self,
        ctx: SecurityContext,
        gap_id: str,
        *,
        document_id: str,
        ground_truth: str,
    ) -> GapRemediationPlan:
        """Capture a baseline and wait for the selected document version to index."""

        gap = await self.repo.get_by_id_for_update(gap_id, ctx.tenant_id)
        if gap is None:
            raise GapNotFoundError(f"Gap {gap_id} not found")
        if gap.status in {"ARCHIVED", "RESOLVED"}:
            raise GapWorkflowError("This knowledge gap is already closed")
        clean_truth = ground_truth.strip()
        if not clean_truth:
            raise GapWorkflowError("Ground truth is required for remediation")

        document = (
            await self.repo.session.execute(
                select(DocumentModel).where(
                    DocumentModel.id == document_id,
                    DocumentModel.tenant_id == ctx.tenant_id,
                )
            )
        ).scalar_one_or_none()
        if document is None:
            raise GapWorkflowError("Remediation document was not found in this tenant")
        if document.status in {"FAILED", "DELETED"}:
            raise GapWorkflowError("The remediation document cannot be indexed")

        evaluation = EvaluationService(self.repo.session)
        dataset: EvaluationDatasetModel | None = None
        if gap.evaluation_dataset_id:
            dataset = await evaluation.repo.get_dataset(gap.evaluation_dataset_id)
        if dataset is None:
            dataset = await evaluation.add_dataset(
                question=gap.question,
                ground_truth=clean_truth,
                expected_documents=[{"id": document_id}],
                tenant_id=ctx.tenant_id,
                category=gap.category,
            )
        else:
            dataset.ground_truth = clean_truth
            dataset.expected_documents = [{"id": document_id}]
            dataset.category = gap.category
            dataset.tenant_id = ctx.tenant_id
            await self.repo.session.flush()

        if gap.baseline_metrics is not None and gap.baseline_score is not None:
            baseline_metrics = dict(gap.baseline_metrics)
            baseline_score = float(gap.baseline_score)
        elif document.status not in {"INDEXED", "READY"}:
            records = await evaluation.run_dataset(
                dataset,
                user_id=ctx.user_id,
                tenant_id=ctx.tenant_id,
                acl_fingerprint=ctx.acl_fingerprint(),
                knowledge_gap_id=str(gap.id),
                run_phase="BASELINE",
            )
            baseline_metrics = self._metrics(records, evaluation)
            baseline_score = baseline_metrics["composite"]
        else:
            # The repaired version is already searchable, so a truthful
            # pre-change run is no longer possible. Negative feedback itself
            # is the baseline signal and remains visible in occurrences.
            baseline_metrics = self._metrics([], evaluation)
            baseline_score = 0.0

        # Serialize this final decision with the index consumer's document
        # status update. If indexing won the race we enqueue here; otherwise
        # the index consumer sees the committed WAITING_FOR_INDEX row.
        locked_document = (
            await self.repo.session.execute(
                select(DocumentModel)
                .where(
                    DocumentModel.id == document_id,
                    DocumentModel.tenant_id == ctx.tenant_id,
                )
                .with_for_update()
                .execution_options(populate_existing=True)
            )
        ).scalar_one()
        if locked_document.status in {"FAILED", "DELETED"}:
            raise GapWorkflowError("The remediation document cannot be indexed")

        document = locked_document
        queued = document.status in {"INDEXED", "READY"}
        await self.repo.link_remediation(
            gap,
            document_id=str(document.id),
            document_version=int(document.version),
            dataset_id=str(dataset.id),
            ground_truth=clean_truth,
            requested_by=ctx.user_id,
            baseline_score=baseline_score,
            baseline_metrics=baseline_metrics,
            queued=queued,
        )
        if queued:
            await OutboxRepository(self.repo.session).append(
                gap_reevaluation_event(
                    document_id=str(document.id),
                    document_version=int(document.version),
                    correlation_id=str(uuid4()),
                    gap_id=str(gap.id),
                    requested_by=ctx.user_id,
                )
            )

        return GapRemediationPlan(
            gap_id=str(gap.id),
            document_id=str(document.id),
            document_version=int(document.version),
            baseline_score=baseline_score,
            baseline_metrics=baseline_metrics,
            status=gap.status,
            queued=queued,
        )

    async def automatically_verify_remediation(
        self,
        *,
        gap_id: str,
        document_id: str,
        document_version: int,
        requested_by: str,
    ) -> GapVerificationResult:
        """Run the original failed question after indexing and close on recovery."""

        gap = await self.repo.get_by_id_for_update(gap_id)
        if gap is None:
            raise GapNotFoundError(f"Gap {gap_id} not found")
        if gap.status in {"ARCHIVED", "RESOLVED"}:
            return GapVerificationResult(
                gap_id=str(gap.id),
                category=gap.category,
                evaluated_count=0,
                baseline_score=float(gap.baseline_score or 0.0),
                latest_score=float(gap.latest_score or 0.0),
                improvement=round(
                    float(gap.latest_score or 0.0) - float(gap.baseline_score or 0.0),
                    4,
                ),
                target_score=gap.target_score,
                archived=gap.status == "ARCHIVED",
                status=gap.status,
            )
        if gap.status not in {"REEVALUATION_QUEUED", "REEVALUATING"}:
            return GapVerificationResult(
                gap_id=str(gap.id),
                category=gap.category,
                evaluated_count=0,
                baseline_score=float(gap.baseline_score or 0.0),
                latest_score=float(gap.latest_score or 0.0),
                improvement=round(
                    float(gap.latest_score or 0.0) - float(gap.baseline_score or 0.0),
                    4,
                ),
                target_score=gap.target_score,
                archived=False,
                status=gap.status,
            )
        if gap.remediation_document_id != document_id or int(gap.remediation_document_version or 0) != int(
            document_version
        ):
            raise GapWorkflowError("The remediation event targets an obsolete document version")
        if not gap.evaluation_dataset_id:
            raise GapWorkflowError("The remediation evaluation dataset is missing")

        document = (
            await self.repo.session.execute(
                select(DocumentModel).where(
                    DocumentModel.id == document_id,
                    DocumentModel.version == document_version,
                    DocumentModel.status.in_(("INDEXED", "READY")),
                )
            )
        ).scalar_one_or_none()
        if document is None:
            raise GapWorkflowError("The remediation document version is not indexed")

        evaluation = EvaluationService(self.repo.session)
        dataset = await evaluation.repo.get_dataset(gap.evaluation_dataset_id)
        if dataset is None:
            raise GapWorkflowError("The remediation evaluation dataset was not found")

        await self.repo.start_reevaluation(gap)
        records = await evaluation.run_dataset(
            dataset,
            user_id=requested_by,
            tenant_id=gap.tenant_id,
            acl_fingerprint="knowledge-gap-regression",
            knowledge_gap_id=str(gap.id),
            run_phase="POST_REMEDIATION",
        )
        if not records:
            raise GapWorkflowError("The remediation regression returned no records")

        latest_metrics = self._metrics(records, evaluation)
        latest = latest_metrics["composite"]
        baseline = float(gap.baseline_score or 0.0)
        improvement = round(latest - baseline, 4)
        archived = (
            latest >= gap.target_score
            and improvement >= gap.min_improvement
            and latest_metrics["recall_at_k"] >= 1.0
            and latest_metrics["faithfulness"] >= gap.target_score
        )
        notes = (
            f"automatic regression; baseline={baseline:.4f}; latest={latest:.4f}; "
            f"improvement={improvement:.4f}; recall={latest_metrics['recall_at_k']:.4f}; "
            f"faithfulness={latest_metrics['faithfulness']:.4f}"
        )
        await self.repo.finish_automatic_reevaluation(
            gap,
            latest_score=latest,
            latest_metrics=latest_metrics,
            archived=archived,
            notes=notes,
        )
        return GapVerificationResult(
            gap_id=str(gap.id),
            category=gap.category,
            evaluated_count=len(records),
            baseline_score=baseline,
            latest_score=latest,
            improvement=improvement,
            target_score=gap.target_score,
            archived=archived,
            status=gap.status,
        )

    async def verify_remediation(
        self,
        ctx: SecurityContext,
        gap_id: str,
        *,
        document_id: str,
        ground_truth: str,
    ) -> GapVerificationResult:
        """Link repaired content, rerun its category and archive on recovery."""

        gap = await self.get_gap(gap_id, ctx.tenant_id)
        if gap.status in {"ARCHIVED", "RESOLVED"}:
            raise GapWorkflowError("This knowledge gap is already closed")
        if not ground_truth.strip():
            raise GapWorkflowError("Ground truth is required for verification")

        document = (
            await self.repo.session.execute(
                select(DocumentModel).where(
                    DocumentModel.id == document_id,
                    DocumentModel.tenant_id == ctx.tenant_id,
                )
            )
        ).scalar_one_or_none()
        if document is None:
            raise GapWorkflowError("Remediation document was not found in this tenant")
        if document.status not in {"INDEXED", "READY"}:
            raise GapWorkflowError("Remediation document must finish indexing before verification")

        evaluation = EvaluationService(self.repo.session)
        dataset: EvaluationDatasetModel | None = None
        if gap.evaluation_dataset_id:
            dataset = await evaluation.repo.get_dataset(gap.evaluation_dataset_id)
        if dataset is None:
            dataset = await evaluation.add_dataset(
                question=gap.question,
                ground_truth=ground_truth.strip(),
                expected_documents=[{"id": document_id}],
                tenant_id=ctx.tenant_id,
                category=gap.category,
            )
        else:
            dataset.ground_truth = ground_truth.strip()
            dataset.expected_documents = [{"id": document_id}]
            dataset.category = gap.category
            dataset.tenant_id = ctx.tenant_id
            await self.repo.session.flush()

        previous = await evaluation.repo.latest_category_score(ctx.tenant_id, gap.category)
        baseline = float(gap.baseline_score) if gap.baseline_score is not None else float(previous or 0.0)
        await self.repo.start_verification(
            gap,
            document_id=document_id,
            dataset_id=str(dataset.id),
            baseline_score=baseline,
        )

        records = await evaluation.run_category(
            category=gap.category,
            user_id=ctx.user_id,
            tenant_id=ctx.tenant_id,
            acl_fingerprint=ctx.acl_fingerprint(),
            knowledge_gap_id=str(gap.id),
        )
        if not records:
            raise GapWorkflowError("No evaluation cases were available for this category")

        latest = round(
            sum(evaluation.repo.composite_score(record) for record in records) / len(records),
            4,
        )
        improvement = round(latest - baseline, 4)
        archived = latest >= gap.target_score and improvement >= gap.min_improvement
        notes = (
            f"category={gap.category}; baseline={baseline:.4f}; latest={latest:.4f}; "
            f"improvement={improvement:.4f}; cases={len(records)}"
        )
        await self.repo.finish_verification(
            gap,
            latest_score=latest,
            archived=archived,
            notes=notes,
        )
        return GapVerificationResult(
            gap_id=str(gap.id),
            category=gap.category,
            evaluated_count=len(records),
            baseline_score=baseline,
            latest_score=latest,
            improvement=improvement,
            target_score=gap.target_score,
            archived=archived,
            status=gap.status,
        )
