from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID


@dataclass
class EvaluationDataset:
    id: UUID
    question: str
    ground_truth: str
    expected_documents: list[dict]


@dataclass
class EvaluationRecord:
    id: UUID
    dataset_id: UUID
    recall_at_k: float = 0.0
    mrr: float = 0.0
    faithfulness: float = 0.0
    context_precision: float = 0.0
    answer_relevancy: float = 0.0
    created_at: datetime | None = None
