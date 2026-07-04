from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID


@dataclass
class KnowledgeGap:
    id: UUID
    tenant_id: UUID | None = None
    question: str = ""
    gap_type: str = ""  # no_result, low_relevance, hallucination
    frequency: int = 1
    status: str = "OPEN"  # OPEN, PROCESSING, RESOLVED
    created_at: datetime | None = None
    updated_at: datetime | None = None
