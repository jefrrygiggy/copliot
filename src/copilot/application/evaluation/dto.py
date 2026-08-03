from __future__ import annotations

from pydantic import BaseModel


class DatasetCreateRequest(BaseModel):
    question: str
    ground_truth: str
    expected_documents: list[dict] = []
    category: str = "general"


class EvaluationRunResponse(BaseModel):
    total: int
    records: list[dict]


class DashboardResponse(BaseModel):
    recall_at_5: float
    mrr: float
    faithfulness: float
    context_precision: float
    answer_relevancy: float
    completeness: float
    total_evaluations: int


class DatasetItemDTO(BaseModel):
    question: str
    ground_truth: str
    expected_documents: list[dict] = []
    category: str = "general"


class DatasetBulkCreateRequest(BaseModel):
    name: str
    items: list[DatasetItemDTO]
