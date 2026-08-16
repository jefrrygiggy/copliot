from typing import Any

from sqlalchemy import JSON, Float, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from copilot.infrastructure.database.models.base import Base, TimestampMixin, UUIDMixin


class EvaluationDatasetModel(Base, UUIDMixin):
    __tablename__ = "evaluation_datasets"

    question: Mapped[str] = mapped_column(Text)
    ground_truth: Mapped[str] = mapped_column(Text)
    expected_documents: Mapped[list[Any]] = mapped_column(JSON, default=list)
    expected_evidence: Mapped[list[Any]] = mapped_column(JSON, default=list)
    tenant_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    category: Mapped[str] = mapped_column(String(100), default="general")

    records: Mapped[list["EvaluationRecordModel"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )


class EvaluationRecordModel(Base, UUIDMixin, TimestampMixin):
    __tablename__ = "evaluation_records"

    dataset_id: Mapped[str] = mapped_column(String(36), ForeignKey("evaluation_datasets.id"))
    recall_at_k: Mapped[float] = mapped_column(Float, default=0.0)
    mrr: Mapped[float] = mapped_column(Float, default=0.0)
    faithfulness: Mapped[float] = mapped_column(Float, default=0.0)
    context_precision: Mapped[float] = mapped_column(Float, default=0.0)
    answer_relevancy: Mapped[float] = mapped_column(Float, default=0.0)
    completeness: Mapped[float] = mapped_column(Float, default=0.0)
    evidence_recall_at_k: Mapped[float] = mapped_column(Float, default=0.0)
    evidence_precision_at_k: Mapped[float] = mapped_column(Float, default=0.0)
    evidence_mrr: Mapped[float] = mapped_column(Float, default=0.0)
    evidence_text_coverage: Mapped[float] = mapped_column(Float, default=0.0)
    judge_reasoning: Mapped[str | None] = mapped_column(Text, nullable=True)
    llm_judge_scores: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    knowledge_gap_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("knowledge_gaps.id"), nullable=True)
    run_phase: Mapped[str] = mapped_column(String(30), default="GENERAL")

    dataset: Mapped["EvaluationDatasetModel"] = relationship(back_populates="records")
