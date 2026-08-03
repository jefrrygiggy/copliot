from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from uuid import UUID


@dataclass
class KnowledgeGap:
    id: UUID
    tenant_id: UUID | None = None
    question: str = ""
    gap_type: str = ""  # no_result, low_relevance, hallucination
    frequency: int = 1
    normalized_question: str = ""
    category: str = "general"
    question_count: int = 1
    failure_count: int = 1
    business_weight: float = 1.0
    priority_score: float = 1.0
    assigned_to: str | None = None
    remediation_document_id: str | None = None
    remediation_document_version: int | None = None
    remediation_ground_truth: str | None = None
    evaluation_dataset_id: str | None = None
    baseline_score: float | None = None
    latest_score: float | None = None
    target_score: float = 0.75
    min_improvement: float = 0.05
    verification_attempts: int = 0
    resolution_notes: str | None = None
    status: str = "OPEN"  # OPEN -> IN_PROGRESS -> WAITING_FOR_INDEX -> REEVALUATING
    resolved_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


_WHITESPACE_RE = re.compile(r"\s+")


def normalize_question(question: str) -> str:
    """Return a stable key used to aggregate semantically identical input text.

    This intentionally performs conservative textual normalization only.  It
    avoids an embedding/LLM call on every feedback write and keeps aggregation
    deterministic and explainable to operators.
    """

    normalized = unicodedata.normalize("NFKC", question).strip().casefold()
    return _WHITESPACE_RE.sub(" ", normalized)[:500]


def question_similarity(left: str, right: str) -> float:
    """Conservative deterministic similarity for feedback-time aggregation.

    It deliberately avoids an embedding/LLM call on the user feedback path.
    Sequence similarity handles small rewrites, while character bigrams work
    for Chinese text where whitespace tokenization is not useful.
    """

    a = normalize_question(left)
    b = normalize_question(right)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0

    def bigrams(value: str) -> set[str]:
        compact = value.replace(" ", "")
        if len(compact) < 2:
            return {compact}
        return {compact[index : index + 2] for index in range(len(compact) - 1)}

    a_grams = bigrams(a)
    b_grams = bigrams(b)
    union = a_grams | b_grams
    jaccard = len(a_grams & b_grams) / len(union) if union else 0.0
    sequence = SequenceMatcher(None, a, b).ratio()
    return round(max(jaccard, sequence), 4)


def calculate_priority_score(
    question_count: int,
    failure_count: int,
    business_weight: float,
) -> tuple[float, float]:
    """Calculate ``question_count × failure_rate × business_weight``.

    Returns both the bounded failure rate and the rounded priority score so all
    write paths use exactly the same formula.
    """

    safe_questions = max(1, question_count)
    safe_failures = min(max(0, failure_count), safe_questions)
    failure_rate = safe_failures / safe_questions
    score = safe_questions * failure_rate * max(0.1, business_weight)
    return round(failure_rate, 4), round(score, 4)
