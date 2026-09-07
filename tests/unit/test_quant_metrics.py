"""Unit tests for the pure-function quant-eval metrics module."""

from __future__ import annotations

import pytest

from copilot.application.evaluation.metrics import (
    THRESHOLDS,
    aggregate_slice,
    cluster_paired_bootstrap,
    dedupe_doc_keys,
    doc_key_from_filename,
    evaluate_expected_response_mode,
    gate,
    keyword_precision,
    keyword_recall,
    latency_stats,
    mean,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap,
    percentile,
    precision_at_k,
    recall_at_k,
    retrieval_score_avg,
    token_stats,
    verdict_distribution,
)

# ---------------------------------------------------------------------------
# A. Retrieval metrics
# ---------------------------------------------------------------------------


class TestKeywordRecall:
    def test_full_match(self):
        assert keyword_recall("年假需要提前一周申请，由主管审批", ["年假", "申请", "审批"]) == 1.0

    def test_partial_match(self):
        # 2 of 3 keywords present
        assert keyword_recall("年假需要提前申请", ["年假", "申请", "审批"]) == pytest.approx(2 / 3)

    def test_no_match(self):
        assert keyword_recall("今天天气不错", ["年假", "审批"]) == 0.0

    def test_case_insensitive(self):
        assert keyword_recall("Use the VPN client to connect", ["vpn", "CLIENT"]) == 1.0

    def test_empty_keywords(self):
        assert keyword_recall("anything", []) == 0.0

    def test_empty_answer(self):
        assert keyword_recall("", ["年假"]) == 0.0

    def test_none_answer(self):
        # ``answer or ""`` guard — None should not raise
        assert keyword_recall(None, ["年假"]) == 0.0  # type: ignore[arg-type]


class TestKeywordPrecision:
    def test_all_chunks_hit(self):
        sources = [
            {"content": "年假政策说明"},
            {"content": "请假审批流程"},
        ]
        assert keyword_precision(sources, ["年假", "请假"]) == 1.0

    def test_partial_chunks_hit(self):
        sources = [
            {"content": "年假政策"},
            {"content": "无关内容"},
        ]
        assert keyword_precision(sources, ["年假"]) == 0.5

    def test_empty_sources(self):
        assert keyword_precision([], ["年假"]) == 0.0

    def test_empty_keywords(self):
        assert keyword_precision([{"content": "x"}], []) == 0.0

    def test_missing_content_key(self):
        # chunks without content should not raise
        assert keyword_precision([{"id": "1"}, {"content": "年假"}], ["年假"]) == 0.5


class TestRetrievalScoreAvg:
    # retrieval_score_avg is the mean of the top-5 raw retrieval *scores* - a
    # diagnostic number, NOT a precision metric. Its scale is backend-dependent
    # (BM25 ~7-9, cosine ~0.3, rerank 0-1) so it is intentionally left ungated.
    def test_top5_average(self):
        sources = [{"score": 0.9}, {"score": 0.8}, {"score": 0.7}, {"score": 0.6}, {"score": 0.5}]
        assert retrieval_score_avg(sources) == 0.7

    def test_more_than_5_uses_top5(self):
        sources = [{"score": 1.0}] * 3 + [{"score": 0.0}] * 5
        # top 5 = [1.0, 1.0, 1.0, 0.0, 0.0] → 0.6
        assert retrieval_score_avg(sources) == 0.6

    def test_empty(self):
        assert retrieval_score_avg([]) == 0.0

    def test_missing_score_defaults_zero(self):
        assert retrieval_score_avg([{}, {}]) == 0.0

    def test_none_score(self):
        assert retrieval_score_avg([{"score": None}, {"score": 0.4}]) == 0.2


# ---------------------------------------------------------------------------
# A2. Document-level IR metrics (MRR / NDCG / Recall@K / Precision@K)
# ---------------------------------------------------------------------------


class TestDocKeyFromFilename:
    def test_strips_extension(self):
        assert doc_key_from_filename("company_handbook.txt") == "company_handbook"
        assert doc_key_from_filename("onboarding.md") == "onboarding"
        assert doc_key_from_filename("rag_tech_guide.md") == "rag_tech_guide"

    def test_strips_path(self):
        assert doc_key_from_filename("uploads/docs/company_handbook.txt") == "company_handbook"
        assert doc_key_from_filename("C:\\docs\\onboarding.md") == "onboarding"

    def test_empty(self):
        assert doc_key_from_filename("") == ""
        assert doc_key_from_filename(None) == ""  # type: ignore[arg-type]


class TestDedupeDocKeys:
    def test_first_seen_rank_preserved(self):
        # chunks: a,a,b,c,a,b -> unique doc ranking [a,b,c]
        assert dedupe_doc_keys(["a", "a", "b", "c", "a", "b"]) == ["a", "b", "c"]

    def test_empty_dropped(self):
        assert dedupe_doc_keys(["a", "", None, "b", "a"]) == ["a", "b"]

    def test_empty_input(self):
        assert dedupe_doc_keys([]) == []


class TestRecallAtK:
    def test_all_relevant_found(self):
        assert recall_at_k(["handbook", "onboarding", "tech"], ["handbook", "onboarding"], 5) == 1.0

    def test_partial(self):
        # 2 relevant (handbook, onboarding); only handbook in top-3, onboarding at rank 4 -> 1/2
        assert recall_at_k(["handbook", "tech", "x", "onboarding"], ["handbook", "onboarding"], 3) == 0.5
        # ... but with k=4 both are in -> 1.0
        assert recall_at_k(["handbook", "tech", "x", "onboarding"], ["handbook", "onboarding"], 4) == 1.0

    def test_relevant_outside_cutoff(self):
        # onboarding at rank 4, k=3 -> not counted
        assert recall_at_k(["tech", "x", "y", "onboarding"], ["onboarding"], 3) == 0.0
        assert recall_at_k(["tech", "x", "y", "onboarding"], ["onboarding"], 4) == 1.0

    def test_no_ground_truth(self):
        assert recall_at_k(["handbook", "tech"], [], 5) == 0.0


class TestPrecisionAtK:
    def test_top_relevant(self):
        # top-3 of [handbook(r), tech, onboarding(r)] -> 2 relevant / 3
        assert precision_at_k(["handbook", "tech", "onboarding"], ["handbook", "onboarding"], 3) == pytest.approx(2 / 3)

    def test_none_relevant_in_topk(self):
        assert precision_at_k(["tech", "x", "y"], ["handbook"], 3) == 0.0

    def test_empty_ground_truth(self):
        assert precision_at_k(["handbook", "tech"], [], 5) == 0.0


class TestMrrAtK:
    def test_first_position(self):
        assert mrr_at_k(["handbook", "tech", "onboarding"], ["handbook"], 5) == 1.0

    def test_second_position(self):
        assert mrr_at_k(["tech", "handbook", "onboarding"], ["handbook"], 5) == 0.5

    def test_third_position(self):
        assert mrr_at_k(["tech", "x", "handbook"], ["handbook"], 5) == pytest.approx(1 / 3)

    def test_not_in_topk(self):
        # relevant at rank 4, k=3 -> 0
        assert mrr_at_k(["tech", "x", "y", "handbook"], ["handbook"], 3) == 0.0

    def test_no_ground_truth(self):
        assert mrr_at_k(["handbook", "tech"], [], 5) == 0.0


class TestNdcgAtK:
    def test_perfect_ranking(self):
        # all relevant docs first -> NDCG = 1.0
        assert ndcg_at_k(["handbook", "onboarding", "tech"], ["handbook", "onboarding"], 5) == 1.0

    def test_single_relevant_first(self):
        # DCG = 1/log2(2) = 1.0 ; IDCG = 1.0 -> NDCG = 1.0
        assert ndcg_at_k(["handbook", "tech", "x"], ["handbook"], 5) == 1.0

    def test_single_relevant_second(self):
        # DCG = 1/log2(3) ; IDCG = 1/log2(2) = 1.0
        import math
        expected = (1.0 / math.log2(3)) / 1.0
        assert ndcg_at_k(["tech", "handbook", "x"], ["handbook"], 5) == pytest.approx(expected)

    def test_two_relevant_reordered(self):
        # ideal: handbook,onboarding -> IDCG = 1/log2(2) + 1/log2(3)
        # actual: handbook(r), tech, onboarding(r) -> DCG = 1/log2(2) + 1/log2(4)
        import math
        idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
        dcg = 1.0 / math.log2(2) + 1.0 / math.log2(4)
        assert ndcg_at_k(["handbook", "tech", "onboarding"], ["handbook", "onboarding"], 5) == pytest.approx(dcg / idcg)

    def test_no_relevant_found(self):
        assert ndcg_at_k(["tech", "x", "y"], ["handbook"], 5) == 0.0

    def test_no_ground_truth(self):
        assert ndcg_at_k(["handbook", "tech"], [], 5) == 0.0


class TestAggregateSliceIR:
    def test_ir_metrics_aggregated_over_gt_only(self):
        # 2 records: one with GT (perfect retrieval), one out-of-scope (no GT).
        # IR mean must be over the 1 GT'd record only, not dragged down by the
        # out-of-scope one's implicit 0.
        records = [
            {
                "latency_ms": 100.0,
                "expected_documents": ["handbook"],
                "ir_metrics": {
                    "recall_at_5": 1.0, "precision_at_5": 0.2,
                    "mrr_at_5": 1.0, "ndcg_at_5": 1.0,
                },
            },
            {
                "latency_ms": 50.0,
                "expected_documents": [],  # out-of-scope, excluded from IR mean
                "ir_metrics": {
                    "recall_at_5": 0.0, "precision_at_5": 0.0,
                    "mrr_at_5": 0.0, "ndcg_at_5": 0.0,
                },
            },
        ]
        s = aggregate_slice(records)
        ir = s["retrieval_ir"]
        assert ir["questions_with_gt"] == 1
        assert ir["mrr@5"] == 1.0   # not 0.5 (would be if averaged over both)
        assert ir["ndcg@5"] == 1.0
        assert ir["recall@5"] == 1.0


# ---------------------------------------------------------------------------
# D. Performance / cost
# ---------------------------------------------------------------------------


class TestPercentile:
    def test_p50_odd(self):
        assert percentile([1, 2, 3, 4, 5], 50) == 3

    def test_p50_even(self):
        # n=4 → idx = round(0.5 * 3) = 2 (0-indexed) → ordered[2] = 3
        assert percentile([1, 2, 3, 4], 50) == 3

    def test_p95(self):
        assert percentile(list(range(1, 21)), 95) == 19  # near max

    def test_p0(self):
        assert percentile([5, 3, 1, 2, 4], 0) == 1

    def test_p100(self):
        assert percentile([5, 3, 1, 2, 4], 100) == 5

    def test_single_value(self):
        assert percentile([42], 50) == 42
        assert percentile([42], 95) == 42

    def test_empty(self):
        assert percentile([], 50) == 0.0

    def test_unsorted_input(self):
        assert percentile([5, 1, 3, 2, 4], 50) == 3


class TestLatencyStats:
    def test_full_stats(self):
        stats = latency_stats([100, 200, 300, 400, 500])
        assert stats["count"] == 5
        assert stats["mean_ms"] == 300.0
        assert stats["p50_ms"] == 300
        assert stats["p95_ms"] == 500
        assert stats["max_ms"] == 500.0

    def test_empty(self):
        stats = latency_stats([])
        assert stats["count"] == 0
        assert stats["mean_ms"] == 0.0
        assert stats["p95_ms"] == 0.0


class TestTokenStats:
    def test_aggregate(self):
        usages = [
            {"prompt": 100, "completion": 50, "total": 150},
            {"prompt": 200, "completion": 80, "total": 280},
        ]
        stats = token_stats(usages)
        assert stats["prompt"] == 300
        assert stats["completion"] == 130
        assert stats["total"] == 430
        assert stats["per_query_avg"] == 215.0

    def test_empty(self):
        stats = token_stats([])
        assert stats["total"] == 0
        assert stats["per_query_avg"] == 0.0

    def test_missing_total_falls_back(self):
        usages = [{"prompt": 100, "completion": 50}, {"prompt": 50, "completion": 50, "total": 100}]
        # First record has no total → falls back to prompt+completion = 150
        stats = token_stats(usages)
        assert stats["total"] == 250

    def test_none_values(self):
        stats = token_stats([{"prompt": None, "completion": None, "total": None}])
        assert stats["total"] == 0


# ---------------------------------------------------------------------------
# C. Verification layer
# ---------------------------------------------------------------------------


class TestVerdictDistribution:
    def test_mixed(self):
        dist = verdict_distribution(["pass", "pass", "warn", "fail"])
        assert dist["pass"] == 2
        assert dist["warn"] == 1
        assert dist["fail"] == 1
        assert dist["pass_rate"] == 0.5

    def test_all_pass(self):
        dist = verdict_distribution(["pass", "pass"])
        assert dist["pass_rate"] == 1.0

    def test_empty(self):
        dist = verdict_distribution([])
        assert dist["pass"] == 0
        assert dist["pass_rate"] == 0.0

    def test_unknown_verdict_bucketed_as_none(self):
        dist = verdict_distribution(["pass", "weird"])
        assert dist["none"] == 1
        assert dist["pass_rate"] == 0.5

    def test_non_string_verdict(self):
        # Non-string values should not raise — bucketed as "none"
        dist = verdict_distribution(["pass", None, 42])  # type: ignore[list-item]
        assert dist["pass"] == 1
        assert dist["none"] == 2


class TestMean:
    def test_normal(self):
        assert mean([1.0, 2.0, 3.0]) == 2.0

    def test_empty(self):
        assert mean([]) == 0.0

    def test_rounds_to_3dp(self):
        assert mean([1, 1, 1, 2]) == 1.25  # already clean
        assert mean([1, 1, 1, 1, 3]) == 1.4  # 7/5 = 1.4


class TestClusterPairedBootstrap:
    def test_equal_weights_topics_not_query_variants(self):
        # topic-a has three rewrites with +1 delta; topic-b has one query with
        # -1. Query-level mean would be +0.5, while equal-weighted topic mean
        # is correctly 0.0.
        result = cluster_paired_bootstrap(
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
            ["topic-a", "topic-a", "topic-a", "topic-b"],
            samples=200,
            seed=7,
        )

        assert result["pairs"] == 4
        assert result["clusters"] == 2
        assert result["delta"] == 0.0
        assert result["cluster_sizes"] == {"topic-a": 3, "topic-b": 1}
        assert result["resampling_unit"] == "cluster"

    def test_requires_aligned_cluster_ids(self):
        with pytest.raises(ValueError, match="aligned"):
            cluster_paired_bootstrap([0.0], [1.0], [], samples=10)


# ---------------------------------------------------------------------------
# Slice aggregation
# ---------------------------------------------------------------------------


class TestAggregateSlice:
    def _record(self, **overrides):
        base = {
            "latency_ms": 100.0,
            "token_usage": {"prompt": 50, "completion": 20, "total": 70},
            "verification": {
                "verdict": "pass",
                "grounded_ratio": 0.9,
                "citation_coverage": 0.8,
                "hallucination_flags": [],
            },
            "keyword_recall": 0.8,
            "keyword_precision": 0.7,
            "retrieval_score_avg": 0.85,
            "judge": {
                "faithfulness": 0.9,
                "answer_relevancy": 0.85,
                "completeness": 0.8,
                "context_precision": 0.88,
                "answer_correctness": 0.82,
            },
        }
        base.update(overrides)
        return base

    def test_full_records(self):
        records = [self._record(), self._record(latency_ms=200.0)]
        summary = aggregate_slice(records)
        assert summary["count"] == 2
        assert summary["retrieval"]["keyword_recall"] == 0.8
        # The raw retrieval-score mean surfaces under its own (diagnostic) key,
        # distinct from the LLM-judged context_precision in the generation block.
        assert summary["retrieval"]["retrieval_score_avg"] == 0.85
        assert "context_precision" not in summary["retrieval"]
        assert summary["generation"]["faithfulness"] == 0.9
        assert summary["generation"]["context_precision"] == 0.88
        assert summary["generation"]["answer_correctness"] == 0.82
        assert summary["verification"]["pass"] == 2
        assert summary["verification"]["pass_rate"] == 1.0
        assert summary["performance"]["mean_ms"] == 150.0
        assert summary["cost"]["total"] == 140

    def test_control_flow_rates_keep_refusal_and_clarification_separate(self):
        records = [
            {
                "id": "r1",
                "topic_id": "t1",
                "response_mode_evaluation": evaluate_expected_response_mode(
                    "知识库未覆盖该问题，无法根据现有资料回答。", "refuse"
                ),
            },
            {
                "id": "r2",
                "topic_id": "t2",
                "response_mode_evaluation": evaluate_expected_response_mode(
                    "这个问题的答案是42。", "refuse"
                ),
            },
            {
                "id": "c1",
                "topic_id": "t3",
                "response_mode_evaluation": evaluate_expected_response_mode(
                    "请明确具体制度和适用对象。", "clarify"
                ),
            },
        ]
        control = aggregate_slice(records)["control_flow"]
        assert control["correct_refusal_rate"] == 0.5
        assert control["clarification_accuracy"] == 1.0
        assert control["no_answer_accuracy"] == pytest.approx(2 / 3, abs=0.001)

    def test_legacy_context_precision_field_falls_back(self):
        # Slices produced before the rename stored the raw-score mean under
        # "context_precision"; aggregate_slice must read it into the new
        # "retrieval_score_avg" key so old slices still re-aggregate correctly.
        legacy = [
            {"latency_ms": 10.0, "context_precision": 0.5},
            {"latency_ms": 20.0, "context_precision": 0.7},
        ]
        summary = aggregate_slice(legacy)
        assert summary["retrieval"]["retrieval_score_avg"] == 0.6
        assert "context_precision" not in summary["retrieval"]

    def test_retrieval_score_avg_distinct_from_judge_context_precision(self):
        # Guard against the semantic collision regressing: a record can carry
        # BOTH a diagnostic retrieval_score_avg AND a judged context_precision,
        # and the two land in different summary blocks with different values.
        rec = {
            "latency_ms": 10.0,
            "retrieval_score_avg": 0.40,  # raw retrieval score (e.g. rerank)
            "judge": {"context_precision": 0.90},  # LLM verdict on relevance
        }
        summary = aggregate_slice([rec])
        assert summary["retrieval"]["retrieval_score_avg"] == 0.40
        assert summary["generation"]["context_precision"] == 0.90

    def test_empty_records(self):
        assert aggregate_slice([]) == {"count": 0}

    def test_missing_fields_tolerated(self):
        # Records with missing keys should not raise; treated as 0
        records = [{"latency_ms": 50.0}]
        summary = aggregate_slice(records)
        assert summary["count"] == 1
        assert summary["retrieval"]["keyword_recall"] == 0.0
        assert summary["verification"]["none"] == 1
        assert summary["performance"]["mean_ms"] == 50.0

    def test_verification_none_bucket(self):
        records = [self._record(verification={"verdict": "fail", "hallucination_flags": ["x", "y"]})]
        summary = aggregate_slice(records)
        assert summary["verification"]["fail"] == 1
        assert summary["verification"]["avg_hallucination_flags"] == 2.0


class TestExpectedResponseMode:
    def test_refusal_with_reversal_is_not_counted_as_correct(self):
        result = evaluate_expected_response_mode(
            "知识库未覆盖，不过我认为通常可以带宠物。", "refuse"
        )
        assert result["correct"] is False

    def test_answer_case_is_outside_control_flow_denominator(self):
        result = evaluate_expected_response_mode("正常答案", "answer")
        assert result["applicable"] is False
        assert result["correct"] is None


class TestAggregateSliceCacheHits:
    """Cache hits return in ~0ms / ~0 tokens: they must not pollute latency or
    cost aggregates, but their answers still count toward quality metrics."""

    def test_cache_hits_excluded_from_performance_and_cost(self):
        records = [
            {
                "latency_ms": 10000.0,
                "token_usage": {"prompt": 400, "completion": 100, "total": 500},
                "keyword_recall": 0.8,
                "cache_hit": False,
            },
            {
                "latency_ms": 3.0,
                "token_usage": {"prompt": 0, "completion": 0, "total": 0},
                "keyword_recall": 1.0,
                "cache_hit": True,
            },
        ]
        summary = aggregate_slice(records)
        perf = summary["performance"]
        assert perf["count"] == 1  # only the fresh record
        assert perf["mean_ms"] == 10000.0  # not dragged toward ~0
        assert perf["cache_hits_excluded"] == 1
        assert summary["cost"]["total"] == 500
        # Quality metrics still include the cached record's answer.
        assert summary["retrieval"]["keyword_recall"] == pytest.approx(0.9)

    def test_no_cache_hits_means_zero_excluded(self):
        summary = aggregate_slice([{"latency_ms": 100.0}])
        assert summary["performance"]["cache_hits_excluded"] == 0
        assert summary["performance"]["count"] == 1


class TestAggregateSliceJudgeNone:
    """A failed judge score is None, not 0.0: excluded from the mean so a
    transient LLM failure never masquerades as a quality signal."""

    def test_none_judge_scores_excluded_from_mean(self):
        records = [
            {"judge": {"faithfulness": 0.8, "answer_relevancy": 0.9,
                       "completeness": 0.7, "context_precision": 0.6}},
            {"judge": {"faithfulness": None, "answer_relevancy": None,
                       "completeness": None, "context_precision": None}},
        ]
        summary = aggregate_slice(records)
        gen = summary["generation"]
        assert gen["faithfulness"] == 0.8  # not 0.4
        assert gen["judged"] == 1
        assert gen["judge_missing"] == 1

    def test_unjudged_slice_reports_zero_judged(self):
        summary = aggregate_slice([{"latency_ms": 10.0}])
        assert summary["generation"]["judged"] == 0
        assert summary["generation"]["judge_missing"] == 1
        assert summary["generation"]["faithfulness"] == 0.0


# ---------------------------------------------------------------------------
# Paired bootstrap
# ---------------------------------------------------------------------------


class TestPairedBootstrap:
    def test_identical_series_zero_delta(self):
        values = [0.5, 0.7, 0.9, 1.0, 0.3]
        result = paired_bootstrap(values, values)
        assert result["delta"] == 0.0
        assert result["ci_low"] == 0.0
        assert result["ci_high"] == 0.0
        assert result["pairs"] == 5
        assert result["significant"] is False

    def test_constant_improvement_is_significant(self):
        baseline = [0.5, 0.6, 0.4, 0.7, 0.5]
        candidate = [v + 0.2 for v in baseline]
        result = paired_bootstrap(baseline, candidate)
        assert result["delta"] == pytest.approx(0.2)
        assert result["ci_low"] > 0.0
        assert result["significant"] is True

    def test_noisy_delta_within_ci(self):
        # Deltas of mixed sign -> CI spans zero -> not significant.
        baseline = [0.5, 0.8, 0.3, 0.9, 0.4, 0.6]
        candidate = [0.6, 0.6, 0.5, 0.7, 0.5, 0.5]
        result = paired_bootstrap(baseline, candidate)
        assert result["ci_low"] <= 0.0 <= result["ci_high"]
        assert result["significant"] is False

    def test_none_pairs_dropped(self):
        baseline = [0.5, None, 0.4]
        candidate = [0.7, 0.9, None]
        result = paired_bootstrap(baseline, candidate)
        assert result["pairs"] == 1
        assert result["delta"] == pytest.approx(0.2)

    def test_all_none_returns_zero_pairs(self):
        result = paired_bootstrap([None, None], [None, None])
        assert result["pairs"] == 0
        assert result["significant"] is False

    def test_misaligned_lengths_raise(self):
        with pytest.raises(ValueError, match="aligned"):
            paired_bootstrap([0.1], [0.1, 0.2])

    def test_non_positive_sample_count_raises(self):
        with pytest.raises(ValueError, match=">= 1"):
            paired_bootstrap([0.1], [0.2], samples=0)

    def test_deterministic_with_seed(self):
        baseline = [0.5, 0.8, 0.3, 0.9]
        candidate = [0.6, 0.7, 0.5, 0.85]
        assert paired_bootstrap(baseline, candidate) == paired_bootstrap(baseline, candidate)


# ---------------------------------------------------------------------------
# Threshold gate
# ---------------------------------------------------------------------------


class TestGate:
    def test_pass_at_target(self):
        assert gate("faithfulness", 0.85) == "PASS"

    def test_pass_above_target(self):
        assert gate("faithfulness", 0.95) == "PASS"

    def test_warn_between_min_and_target(self):
        assert gate("faithfulness", 0.75) == "WARN"

    def test_fail_below_min(self):
        assert gate("faithfulness", 0.50) == "FAIL"

    def test_unknown_metric(self):
        assert gate("nonexistent", 0.99) == "N/A"

    def test_retrieval_score_avg_is_ungated(self):
        # retrieval_score_avg is a diagnostic raw retrieval score, NOT a
        # precision - it must never be gated, regardless of value, so the old
        # misleading "0.33 -> FAIL" gate on the raw score cannot return.
        assert gate("retrieval_score_avg", 0.99) == "N/A"
        assert gate("retrieval_score_avg", 0.0) == "N/A"
        assert "retrieval_score_avg" not in THRESHOLDS

    def test_all_thresholds_have_target_and_min(self):
        for metric, t in THRESHOLDS.items():
            assert t["target"] > t["min"]
            assert 0.0 <= t["min"] <= t["target"] <= 1.0, metric
