from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.domain.knowledge_gap.entities import (
    calculate_priority_score,
    question_similarity,
)
from copilot.infrastructure.database.models.knowledge_gap import (
    KnowledgeGapModel,
    KnowledgeGapOccurrenceModel,
)

ACTIVE_STATUSES = (
    "OPEN",
    "IN_PROGRESS",
    "WAITING_FOR_INDEX",
    "REEVALUATION_QUEUED",
    "REEVALUATING",
    "REEVALUATION_FAILED",
    "VERIFYING",  # legacy synchronous verification
)
SIMILARITY_THRESHOLD = 0.86


class KnowledgeGapRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, gap: KnowledgeGapModel) -> KnowledgeGapModel:
        """Insert a new active gap or atomically aggregate another failure.

        ``FOR UPDATE`` serializes competing feedback writes on MySQL, so
        frequency/failure counters cannot lose increments under concurrency.
        """
        existing = await self.session.execute(
            select(KnowledgeGapModel)
            .where(
                KnowledgeGapModel.normalized_question == gap.normalized_question,
                KnowledgeGapModel.status.in_(ACTIVE_STATUSES),
                KnowledgeGapModel.tenant_id == gap.tenant_id,
            )
            .with_for_update()
        )
        existing_gap = existing.scalar_one_or_none()
        if existing_gap is None:
            candidates = await self.session.execute(
                select(KnowledgeGapModel)
                .where(
                    KnowledgeGapModel.status.in_(ACTIVE_STATUSES),
                    KnowledgeGapModel.tenant_id == gap.tenant_id,
                )
                .order_by(KnowledgeGapModel.updated_at.desc())
                .limit(200)
                .with_for_update()
            )
            existing_gap = next(
                (
                    candidate
                    for candidate in candidates.scalars().all()
                    if question_similarity(
                        candidate.normalized_question,
                        gap.normalized_question,
                    )
                    >= SIMILARITY_THRESHOLD
                ),
                None,
            )
        if existing_gap:
            existing_gap.frequency += 1
            existing_gap.question_count += 1
            existing_gap.failure_count += 1
            if gap.business_weight > existing_gap.business_weight:
                existing_gap.business_weight = gap.business_weight
                existing_gap.gap_type = gap.gap_type
            _, existing_gap.priority_score = calculate_priority_score(
                existing_gap.question_count,
                existing_gap.failure_count,
                existing_gap.business_weight,
            )
            await self.session.flush()
            return existing_gap

        self.session.add(gap)
        await self.session.flush()
        return gap

    async def get_occurrence_by_key(self, tenant_id: str, idempotency_key: str) -> KnowledgeGapOccurrenceModel | None:
        result = await self.session.execute(
            select(KnowledgeGapOccurrenceModel).where(
                KnowledgeGapOccurrenceModel.tenant_id == tenant_id,
                KnowledgeGapOccurrenceModel.idempotency_key == idempotency_key,
            )
        )
        return result.scalar_one_or_none()

    async def add_occurrence(self, occurrence: KnowledgeGapOccurrenceModel) -> KnowledgeGapOccurrenceModel:
        self.session.add(occurrence)
        await self.session.flush()
        return occurrence

    async def list_occurrences(
        self, gap_id: str, tenant_id: str, limit: int = 100
    ) -> list[KnowledgeGapOccurrenceModel]:
        result = await self.session.execute(
            select(KnowledgeGapOccurrenceModel)
            .where(
                KnowledgeGapOccurrenceModel.gap_id == gap_id,
                KnowledgeGapOccurrenceModel.tenant_id == tenant_id,
            )
            .order_by(KnowledgeGapOccurrenceModel.created_at.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def observe_success(self, normalized_question: str, tenant_id: str | None) -> list[KnowledgeGapModel]:
        """Add a successful observation to existing active gaps only.

        A successful question must not create work for knowledge operators, but
        it should reduce the observed failure rate of a previously open gap.
        """

        result = await self.session.execute(
            select(KnowledgeGapModel)
            .where(
                KnowledgeGapModel.normalized_question == normalized_question,
                KnowledgeGapModel.tenant_id == tenant_id,
                KnowledgeGapModel.status.in_(ACTIVE_STATUSES),
            )
            .with_for_update()
        )
        gaps = list(result.scalars().all())
        for gap in gaps:
            gap.question_count += 1
            _, gap.priority_score = calculate_priority_score(gap.question_count, gap.failure_count, gap.business_weight)
        if gaps:
            await self.session.flush()
        return gaps

    async def list_gaps(
        self,
        status: str | None = None,
        offset: int = 0,
        limit: int = 20,
        tenant_id: str | None = None,
    ) -> list[KnowledgeGapModel]:
        query = select(KnowledgeGapModel)
        if tenant_id is not None:
            query = query.where(KnowledgeGapModel.tenant_id == tenant_id)
        if status:
            query = query.where(KnowledgeGapModel.status == status)
        query = (
            query.order_by(
                KnowledgeGapModel.priority_score.desc(),
                KnowledgeGapModel.updated_at.desc(),
            )
            .offset(offset)
            .limit(limit)
        )
        result = await self.session.execute(query)
        return list(result.scalars().all())

    async def top_priorities(self, tenant_id: str | None, limit: int = 10) -> list[KnowledgeGapModel]:
        result = await self.session.execute(
            select(KnowledgeGapModel)
            .where(
                KnowledgeGapModel.tenant_id == tenant_id,
                KnowledgeGapModel.status.in_(("OPEN", "IN_PROGRESS", "REEVALUATION_FAILED")),
            )
            .order_by(
                KnowledgeGapModel.priority_score.desc(),
                KnowledgeGapModel.failure_count.desc(),
                KnowledgeGapModel.created_at.asc(),
            )
            .limit(limit)
        )
        return list(result.scalars().all())

    async def get_by_id(self, gap_id: str, tenant_id: str | None = None) -> KnowledgeGapModel | None:
        predicates = [KnowledgeGapModel.id == gap_id]
        if tenant_id is not None:
            predicates.append(KnowledgeGapModel.tenant_id == tenant_id)
        result = await self.session.execute(select(KnowledgeGapModel).where(*predicates))
        return result.scalar_one_or_none()

    async def get_by_id_for_update(self, gap_id: str, tenant_id: str | None = None) -> KnowledgeGapModel | None:
        predicates = [KnowledgeGapModel.id == gap_id]
        if tenant_id is not None:
            predicates.append(KnowledgeGapModel.tenant_id == tenant_id)
        result = await self.session.execute(
            select(KnowledgeGapModel).where(*predicates).with_for_update().execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def resolve(self, gap_id: str, tenant_id: str | None = None) -> None:
        predicates = [KnowledgeGapModel.id == gap_id]
        if tenant_id is not None:
            predicates.append(KnowledgeGapModel.tenant_id == tenant_id)
        await self.session.execute(
            update(KnowledgeGapModel).where(*predicates).values(status="RESOLVED", resolved_at=datetime.now(UTC))
        )

    async def triage(
        self,
        gap: KnowledgeGapModel,
        *,
        business_weight: float,
        category: str,
        assigned_to: str | None,
        target_score: float,
        min_improvement: float,
    ) -> KnowledgeGapModel:
        gap.business_weight = business_weight
        gap.category = category
        gap.assigned_to = assigned_to
        gap.target_score = target_score
        gap.min_improvement = min_improvement
        gap.status = "IN_PROGRESS"
        _, gap.priority_score = calculate_priority_score(gap.question_count, gap.failure_count, gap.business_weight)
        await self.session.flush()
        # ``updated_at`` is server-generated and expires after UPDATE. Refresh
        # inside the async boundary so HTTP serialization never triggers lazy IO.
        await self.session.refresh(gap)
        return gap

    async def start_verification(
        self,
        gap: KnowledgeGapModel,
        *,
        document_id: str,
        dataset_id: str,
        baseline_score: float,
    ) -> None:
        gap.remediation_document_id = document_id
        gap.evaluation_dataset_id = dataset_id
        if gap.baseline_score is None:
            gap.baseline_score = baseline_score
        gap.status = "VERIFYING"
        await self.session.flush()

    async def link_remediation(
        self,
        gap: KnowledgeGapModel,
        *,
        document_id: str,
        document_version: int,
        dataset_id: str,
        ground_truth: str,
        requested_by: str,
        baseline_score: float,
        baseline_metrics: dict,
        queued: bool,
    ) -> None:
        gap.remediation_document_id = document_id
        gap.remediation_document_version = document_version
        gap.remediation_ground_truth = ground_truth
        gap.evaluation_dataset_id = dataset_id
        gap.verification_requested_by = requested_by
        gap.verification_requested_at = datetime.now(UTC)
        if gap.baseline_score is None:
            gap.baseline_score = baseline_score
            gap.baseline_metrics = baseline_metrics
        gap.latest_score = None
        gap.latest_metrics = None
        gap.last_evaluation_error = None
        gap.status = "REEVALUATION_QUEUED" if queued else "WAITING_FOR_INDEX"
        await self.session.flush()

    async def mark_reevaluation_queued(self, gap: KnowledgeGapModel, document_version: int | None = None) -> None:
        if document_version is not None:
            gap.remediation_document_version = document_version
        gap.status = "REEVALUATION_QUEUED"
        gap.last_evaluation_error = None
        await self.session.flush()

    async def start_reevaluation(self, gap: KnowledgeGapModel) -> None:
        gap.status = "REEVALUATING"
        gap.last_evaluation_error = None
        await self.session.flush()

    async def fail_reevaluation(self, gap: KnowledgeGapModel, error: str) -> None:
        gap.status = "REEVALUATION_FAILED"
        gap.last_evaluation_error = error[:4000]
        gap.verification_attempts += 1
        gap.last_evaluated_at = datetime.now(UTC)
        await self.session.flush()

    async def finish_automatic_reevaluation(
        self,
        gap: KnowledgeGapModel,
        *,
        latest_score: float,
        latest_metrics: dict,
        archived: bool,
        notes: str,
    ) -> None:
        gap.latest_score = latest_score
        gap.latest_metrics = latest_metrics
        gap.verification_attempts += 1
        gap.resolution_notes = notes
        gap.status = "ARCHIVED" if archived else "IN_PROGRESS"
        gap.last_evaluated_at = datetime.now(UTC)
        gap.resolved_at = datetime.now(UTC) if archived else None
        gap.last_evaluation_error = None
        await self.session.flush()

    async def waiting_for_document(self, document_id: str, document_version: int) -> list[KnowledgeGapModel]:
        result = await self.session.execute(
            select(KnowledgeGapModel)
            .where(
                KnowledgeGapModel.remediation_document_id == document_id,
                KnowledgeGapModel.remediation_document_version <= document_version,
                KnowledgeGapModel.status == "WAITING_FOR_INDEX",
            )
            .with_for_update()
        )
        return list(result.scalars().all())

    async def finish_verification(
        self,
        gap: KnowledgeGapModel,
        *,
        latest_score: float,
        archived: bool,
        notes: str,
    ) -> None:
        gap.latest_score = latest_score
        gap.verification_attempts += 1
        gap.resolution_notes = notes
        gap.status = "ARCHIVED" if archived else "IN_PROGRESS"
        gap.resolved_at = datetime.now(UTC) if archived else None
        await self.session.flush()

    async def get_statistics(self, tenant_id: str | None = None) -> dict:
        tenant_filter = (KnowledgeGapModel.tenant_id == tenant_id,) if tenant_id is not None else ()
        total_result = await self.session.execute(
            select(func.count()).select_from(KnowledgeGapModel).where(*tenant_filter)
        )
        open_result = await self.session.execute(
            select(func.count())
            .select_from(KnowledgeGapModel)
            .where(KnowledgeGapModel.status.in_(ACTIVE_STATUSES), *tenant_filter)
        )
        archived_result = await self.session.execute(
            select(func.count())
            .select_from(KnowledgeGapModel)
            .where(KnowledgeGapModel.status == "ARCHIVED", *tenant_filter)
        )
        avg_score_result = await self.session.execute(
            select(func.avg(KnowledgeGapModel.priority_score)).where(*tenant_filter)
        )
        by_type_result = await self.session.execute(
            select(KnowledgeGapModel.gap_type, func.count()).where(*tenant_filter).group_by(KnowledgeGapModel.gap_type)
        )
        return {
            "total": total_result.scalar_one(),
            "open": open_result.scalar_one(),
            "archived": archived_result.scalar_one(),
            "avg_priority_score": round(float(avg_score_result.scalar_one() or 0), 3),
            "by_type": {row[0]: row[1] for row in by_type_result.all()},
        }
