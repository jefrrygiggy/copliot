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

    async def list_datasets(self, offset: int = 0, limit: int = 100) -> list[EvaluationDatasetModel]:
        result = await self.session.execute(
            select(EvaluationDatasetModel).offset(offset).limit(limit)
        )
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

    async def get_history(self, limit: int = 20) -> list[EvaluationRecordModel]:
        result = await self.session.execute(
            select(EvaluationRecordModel)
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
            "total_evaluations": int(row.total_evaluations or 0),
        }
