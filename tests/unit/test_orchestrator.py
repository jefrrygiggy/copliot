"""Unit tests for RAG Orchestrator strategy selection."""

from __future__ import annotations

import pytest

from copilot.rag.orchestrator import (
    DEEP_RESEARCH,
    FAST_FAQ,
    HIGH_ACCURACY,
    LOW_LATENCY,
    PROCEDURAL,
    STANDARD,
    RAGOrchestrator,
    RAGStrategy,
    classify_complexity_by_rule,
    orchestrator,
)


class TestStrategySelection:
    def setup_method(self) -> None:
        self.orch = RAGOrchestrator()

    def test_faq_query_selects_fast_faq(self) -> None:
        s = self.orch.select_strategy("什么是RAG")
        assert s.name == "fast_faq"
        assert s.retrieval_mode == "hybrid"
        assert s.use_rerank is True

    def test_english_what_is_selects_standard_or_faq(self) -> None:
        s = self.orch.select_strategy("what is retrieval augmented generation")
        assert s.name in ("fast_faq", "standard")

    def test_how_to_selects_procedural(self) -> None:
        s = self.orch.select_strategy("如何配置 PostgreSQL 数据库")
        assert s.name == "procedural"
        assert s.use_rerank is True

    def test_step_by_step_selects_procedural(self) -> None:
        s = self.orch.select_strategy("请列出部署步骤")
        assert s.name == "procedural"

    def test_comparison_selects_deep_research(self) -> None:
        s = self.orch.select_strategy("对比 Milvus 和 Elasticsearch 的优缺点")
        assert s.name == "deep_research"
        assert s.use_cache is False

    def test_definition_selects_standard(self) -> None:
        s = self.orch.select_strategy("RAG 的定义是什么")
        assert s.name == "standard"
        assert s.retrieval_mode == "hybrid"
        assert s.use_rerank is True

    def test_low_latency_budget_forces_low_latency(self) -> None:
        s = self.orch.select_strategy("something", latency_budget="low")
        assert s.name == "low_latency"
        assert s.retrieval_mode == "hybrid"

    def test_complexity_classifier_is_deterministic(self) -> None:
        assert classify_complexity_by_rule("什么是差旅标准") == "simple"
        assert (
            classify_complexity_by_rule(
                "请综合分析新旧差旅制度的区别、潜在风险以及对不同部门的影响"
            )
            == "complex"
        )

    def test_unlimited_budget_with_complex_selects_high_accuracy(self) -> None:
        s = self.orch.select_strategy("something", complexity="complex", latency_budget="unlimited")
        assert s.name == "high_accuracy"
        assert s.retrieval_mode == "hybrid"

    def test_simple_complexity_short_circuits(self) -> None:
        s = self.orch.select_strategy("anything", complexity="simple")
        assert s.name in ("fast_faq", "standard")

    def test_chat_intent_returns_fast_faq(self) -> None:
        s = self.orch.select_strategy("你好", intent="chat")
        assert s.name == "fast_faq"

    def test_ambiguous_intent_returns_fast_faq(self) -> None:
        s = self.orch.select_strategy("something", intent="ambiguous")
        assert s.name == "fast_faq"


class TestStrategyOverride:
    def setup_method(self) -> None:
        self.orch = RAGOrchestrator()

    def test_explicit_override_wins(self) -> None:
        s = self.orch.select_strategy("什么是RAG", strategy_name="high_accuracy")
        assert s.name == "high_accuracy"

    def test_unknown_override_falls_back_to_auto(self) -> None:
        s = self.orch.select_strategy("什么是RAG", strategy_name="nonexistent")
        assert s.name == "fast_faq"

    def test_override_ignores_complexity(self) -> None:
        s = self.orch.select_strategy("anything", complexity="simple", strategy_name="low_latency")
        assert s.name == "low_latency"


class TestToMetadata:
    def test_flattens_required_keys(self) -> None:
        md = orchestrator.to_metadata(STANDARD)
        assert md["rag_strategy"] == "standard"
        assert md["retrieval_mode"] == "hybrid"
        assert md["top_k"] == 20
        assert md["top_k_rerank"] == 8
        assert md["verification_level"] == "basic"
        assert md["max_chunks_per_document"] == 2

    def test_contains_all_strategy_keys(self) -> None:
        md = orchestrator.to_metadata(FAST_FAQ)
        expected_keys = {
            "rag_strategy",
            "retrieval_mode",
            "use_rerank",
            "top_k",
            "top_k_rerank",
            "use_cache",
            "verification_level",
            "context_max_tokens",
            "max_chunks_per_document",
        }
        assert expected_keys.issubset(md.keys())


class TestStrategyCatalogue:
    @pytest.mark.parametrize("strategy", [FAST_FAQ, STANDARD, PROCEDURAL, DEEP_RESEARCH, LOW_LATENCY, HIGH_ACCURACY])
    def test_strategy_name_nonempty(self, strategy: RAGStrategy) -> None:
        assert strategy.name
        assert strategy.retrieval_mode == "hybrid"
        assert strategy.use_rerank is True
        assert strategy.top_k_retrieval > 0
        assert strategy.top_k_rerank > 0
        assert strategy.max_chunks_per_document in (1, 2)
        assert strategy.verification_level in ("none", "basic", "full")
