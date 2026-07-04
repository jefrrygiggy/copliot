from sqlalchemy import Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from copilot.infrastructure.database.models.base import Base, TimestampMixin, UUIDMixin


class KnowledgeGapModel(Base, UUIDMixin, TimestampMixin):
    __tablename__ = "knowledge_gaps"

    tenant_id: Mapped[str | None] = mapped_column(String(36))
    question: Mapped[str] = mapped_column(Text)
    gap_type: Mapped[str] = mapped_column(String(50))  # no_result, low_relevance, hallucination
    frequency: Mapped[int] = mapped_column(Integer, default=1)
    status: Mapped[str] = mapped_column(String(50), default="OPEN")  # OPEN, PROCESSING, RESOLVED
