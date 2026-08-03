from __future__ import annotations

from copilot.domain.knowledge_gap.entities import (
    calculate_priority_score,
    normalize_question,
    question_similarity,
)


def test_normalize_question_is_stable_and_conservative() -> None:
    assert normalize_question("  2026年  云资源预算？ ") == "2026年 云资源预算?"
    assert normalize_question("ＡＢＣ\n  Policy") == "abc policy"


def test_priority_score_uses_frequency_rate_and_business_weight() -> None:
    failure_rate, score = calculate_priority_score(
        question_count=10,
        failure_count=4,
        business_weight=1.5,
    )
    assert failure_rate == 0.4
    assert score == 6.0


def test_priority_score_bounds_invalid_counts() -> None:
    failure_rate, score = calculate_priority_score(2, 99, 0)
    assert failure_rate == 1.0
    assert score == 0.2


def test_question_similarity_merges_wording_variants_but_not_unrelated_topics() -> None:
    assert question_similarity("差旅住宿报销标准是什么", "差旅的住宿报销标准是什么") >= 0.86
    assert question_similarity("差旅住宿报销标准是什么", "如何修改生产环境权限") < 0.86
