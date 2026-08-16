from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.infrastructure.database.models.evaluation import (
    EvaluationDatasetModel,
    EvaluationRecordModel,
)


class EvaluationRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_dataset(self, dataset: EvaluationDatasetModel) -> EvaluationDatasetModel:
        self.session.add(dataset)
        await self.session.flush()
        return dataset

    async def list_datasets(
        self,
        offset: int = 0,
        limit: int = 100,
        *,
        tenant_id: str | None = None,
        category: str | None = None,
    ) -> list[EvaluationDatasetModel]:
        query = select(EvaluationDatasetModel)
        if tenant_id is not None:
            query = query.where(EvaluationDatasetModel.tenant_id == tenant_id)
        if category is not None:
            query = query.where(EvaluationDatasetModel.category == category)
        result = await self.session.execute(query.offset(offset).limit(limit))
        return list(result.scalars().all())

    async def get_dataset(self, dataset_id: str) -> EvaluationDatasetModel | None:
        result = await self.session.execute(
            select(EvaluationDatasetModel).where(EvaluationDatasetModel.id == dataset_id)
        )
        return result.scalar_one_or_none()

    async def create_record(self, record: EvaluationRecordModel) -> EvaluationRecordModel:
        self.session.add(record)
        await self.session.flush()
        return record

    async def latest_category_score(
        self, tenant_id: str | None, category: str
    ) -> float | None:
        """Return the mean composite score of the latest record per dataset."""

        datasets = await self.list_datasets(
            limit=1000, tenant_id=tenant_id, category=category
        )
        scores: list[float] = []
        for dataset in datasets:
            result = await self.session.execute(
                select(EvaluationRecordModel)
                .where(EvaluationRecordModel.dataset_id == dataset.id)
                .order_by(EvaluationRecordModel.created_at.desc())
                .limit(1)
            )
            record = result.scalar_one_or_none()
            if record is not None:
                scores.append(self.composite_score(record))
        return round(sum(scores) / len(scores), 4) if scores else None

    @staticmethod
    def composite_score(record: EvaluationRecordModel) -> float:
        values = (
            record.recall_at_k,
            record.mrr,
            record.faithfulness,
            record.context_precision,
            record.answer_relevancy,
            record.completeness,
        )
        return round(sum(float(value or 0) for value in values) / len(values), 4)

    async def get_history(self, limit: int = 20) -> list[EvaluationRecordModel]:
        result = await self.session.execute(
            select(EvaluationRecordModel)
            .order_by(EvaluationRecordModel.created_at.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def list_gap_records(
        self, knowledge_gap_id: str, limit: int = 50
    ) -> list[EvaluationRecordModel]:
        result = await self.session.execute(
            select(EvaluationRecordModel)
            .where(EvaluationRecordModel.knowledge_gap_id == knowledge_gap_id)
            .order_by(EvaluationRecordModel.created_at.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def get_dashboard_metrics(self) -> dict:
        result = await self.session.execute(
            select(
                func.avg(EvaluationRecordModel.recall_at_k).label("avg_recall"),
                func.avg(EvaluationRecordModel.mrr).label("avg_mrr"),
                func.avg(EvaluationRecordModel.faithfulness).label("avg_faithfulness"),
                func.avg(EvaluationRecordModel.context_precision).label("avg_context_precision"),
                func.avg(EvaluationRecordModel.answer_relevancy).label("avg_answer_relevancy"),
                func.avg(EvaluationRecordModel.completeness).label("avg_completeness"),
                func.avg(EvaluationRecordModel.evidence_recall_at_k).label("avg_evidence_recall"),
                func.avg(EvaluationRecordModel.evidence_precision_at_k).label("avg_evidence_precision"),
                func.avg(EvaluationRecordModel.evidence_mrr).label("avg_evidence_mrr"),
                func.avg(EvaluationRecordModel.evidence_text_coverage).label("avg_evidence_coverage"),
                func.count(EvaluationRecordModel.id).label("total_evaluations"),
            )
        )
        row = result.one()
        return {
            "recall_at_5": round(float(row.avg_recall or 0), 3),
            "mrr": round(float(row.avg_mrr or 0), 3),
            "faithfulness": round(float(row.avg_faithfulness or 0), 3),
            "context_precision": round(float(row.avg_context_precision or 0), 3),
            "answer_relevancy": round(float(row.avg_answer_relevancy or 0), 3),
            "completeness": round(float(row.avg_completeness or 0), 3),
            "evidence_recall_at_5": round(float(row.avg_evidence_recall or 0), 3),
            "evidence_precision_at_5": round(float(row.avg_evidence_precision or 0), 3),
            "evidence_mrr": round(float(row.avg_evidence_mrr or 0), 3),
            "evidence_text_coverage": round(float(row.avg_evidence_coverage or 0), 3),
            "total_evaluations": int(row.total_evaluations or 0),
        }
