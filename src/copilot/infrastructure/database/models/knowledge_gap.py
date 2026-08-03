from datetime import datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from copilot.infrastructure.database.models.base import Base, TimestampMixin, UUIDMixin


class KnowledgeGapModel(Base, UUIDMixin, TimestampMixin):
    __tablename__ = "knowledge_gaps"
    __table_args__ = (
        Index(
            "ix_knowledge_gaps_tenant_status_priority",
            "tenant_id",
            "status",
            "priority_score",
        ),
        Index(
            "ix_knowledge_gaps_tenant_normalized",
            "tenant_id",
            "normalized_question",
        ),
    )

    tenant_id: Mapped[str | None] = mapped_column(String(36))
    question: Mapped[str] = mapped_column(Text)
    gap_type: Mapped[str] = mapped_column(String(50))  # no_result, low_relevance, hallucination
    frequency: Mapped[int] = mapped_column(Integer, default=1)
    normalized_question: Mapped[str] = mapped_column(String(500), default="")
    category: Mapped[str] = mapped_column(String(100), default="general")
    question_count: Mapped[int] = mapped_column(Integer, default=1)
    failure_count: Mapped[int] = mapped_column(Integer, default=1)
    business_weight: Mapped[float] = mapped_column(Float, default=1.0)
    priority_score: Mapped[float] = mapped_column(Float, default=1.0)
    assigned_to: Mapped[str | None] = mapped_column(String(36), nullable=True)
    remediation_document_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("documents.id"), nullable=True)
    remediation_document_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    remediation_ground_truth: Mapped[str | None] = mapped_column(Text, nullable=True)
    verification_requested_by: Mapped[str | None] = mapped_column(String(36), ForeignKey("users.id"), nullable=True)
    verification_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    evaluation_dataset_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("evaluation_datasets.id"), nullable=True
    )
    baseline_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    latest_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    target_score: Mapped[float] = mapped_column(Float, default=0.75)
    min_improvement: Mapped[float] = mapped_column(Float, default=0.05)
    verification_attempts: Mapped[int] = mapped_column(Integer, default=0)
    resolution_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    baseline_metrics: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    latest_metrics: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    last_evaluation_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    last_evaluated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(50), default="OPEN")

    occurrences: Mapped[list["KnowledgeGapOccurrenceModel"]] = relationship(
        back_populates="gap", cascade="all, delete-orphan"
    )


class KnowledgeGapOccurrenceModel(Base, UUIDMixin, TimestampMixin):
    """One idempotent observation that contributed to a merged gap."""

    __tablename__ = "knowledge_gap_occurrences"
    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "idempotency_key",
            name="uq_gap_occurrence_tenant_idempotency",
        ),
        Index("ix_gap_occurrences_gap_created", "gap_id", "created_at"),
    )

    tenant_id: Mapped[str] = mapped_column(String(36), nullable=False)
    gap_id: Mapped[str] = mapped_column(String(36), ForeignKey("knowledge_gaps.id", ondelete="CASCADE"), nullable=False)
    source_type: Mapped[str] = mapped_column(String(50), default="chat_feedback")
    source_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    idempotency_key: Mapped[str] = mapped_column(String(160), nullable=False)
    user_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    question: Mapped[str] = mapped_column(Text)
    answer_snapshot: Mapped[str | None] = mapped_column(Text, nullable=True)
    reason: Mapped[str | None] = mapped_column(String(100), nullable=True)
    details: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    gap: Mapped[KnowledgeGapModel] = relationship(back_populates="occurrences")
