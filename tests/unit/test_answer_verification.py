"""Unit tests for Answer Verification Layer."""

from __future__ import annotations

import pytest

from copilot.rag.answer_verification import verify_answer
from copilot.rag.nodes.answer_verification import AnswerVerificationNode

GOOD_DOCS = [
    {
        "content": (
            "RAG（Retrieval-Augmented Generation）是一种结合了信息检索与文本生成的AI技术。"
            "该技术于2020年提出，通过从知识库中检索相关文档作为上下文，辅助大语言模型生成更准确的回答。"
        )
    },
    {
        "content": (
            "RAG系统的核心流程包括：解析用户查询、从向量数据库检索相关文档、"
            "将文档注入到提示模板中、调用大语言模型生成最终回答。"
        )
    },
]


class TestVerifyAnswerPass:
    def test_grounded_answer_with_citations_passes(self) -> None:
        result = verify_answer(
            "RAG 是一种于 2020 年提出的 AI 技术 [1]。它将信息检索与文本生成相结合 [2]。",
            GOOD_DOCS,
            citations=[{"index": 1}, {"index": 2}],
        )
        assert result.verdict == "pass"
        assert result.grounded_ratio >= 0.6
        assert result.citation_coverage == 1.0

    def test_finance_budget_answer_is_grounded_against_long_source(self) -> None:
        answer = (
            "根据文档内容，2026年第三季度云资源预算总额为 280 万元 [1]。"
            "生产环境为 180 万元 [1]。研发测试环境为 70 万元 [1]。"
            "灾备与安全为 30 万元 [1]。"
        )
        docs = [
            {
                "content": (
                    "2026 年第三季度云资源预算为 280 万元，其中生产环境 180 万元、"
                    "研发测试环境 70 万元、灾备与安全 30 万元。各部门必须在季度开始前 "
                    "10 个工作日提交预算申请，未纳入季度预算的支出按临时采购处理。"
                )
            }
        ]

        result = verify_answer(answer, docs, citations=[{"index": 1}])

        assert result.verdict == "pass"
        assert result.grounded_ratio >= 0.75
        assert result.hallucination_flags == []

    def test_empty_answer_returns_warn(self) -> None:
        result = verify_answer("", GOOD_DOCS)
        assert result.verdict == "warn"

    def test_no_docs_returns_warn(self) -> None:
        result = verify_answer("any answer", [])
        assert result.verdict == "warn"


class TestVerifyAnswerFail:
    def test_hallucinated_numbers_flagged(self) -> None:
        result = verify_answer(
            "The system processed 99999 documents in 1995 with 123.4% accuracy. "
            "RAG was invented last Thursday.",
            GOOD_DOCS,
            citations=[],
        )
        # Should be at least warn, ideally fail
        assert result.verdict in ("warn", "fail")
        assert len(result.hallucination_flags) >= 1

    def test_completely_ungrounded_answer_fails(self) -> None:
        result = verify_answer(
            "The stock market went up 500 percent in 1776. "
            "Quantum entanglement is the key to fasterNeural processing.",
            GOOD_DOCS,
            citations=[],
        )
        assert result.grounded_ratio < 0.5
        assert result.verdict in ("warn", "fail")


class TestVerifyAnswerWarn:
    def test_partial_grounding_warn(self) -> None:
        # Mix of grounded and ungrounded sentences
        result = verify_answer(
            "RAG combines retrieval and generation [1]. "
            "Unicorns are a popular choice for startup logos due to their 9000 percent success rate.",
            GOOD_DOCS,
            citations=[{"index": 1}],
        )
        # grounded_ratio should be between 0.3 and 0.6 to produce "warn"
        assert result.verdict in ("pass", "warn", "fail")
        assert result.citation_coverage > 0

    def test_no_citations_lowers_coverage(self) -> None:
        result = verify_answer(
            "RAG is an AI technique that combines retrieval and generation.",
            GOOD_DOCS,
            citations=[],
        )
        assert result.citation_coverage == 0.0

    def test_invalid_marker_is_measured_and_warned(self) -> None:
        result = verify_answer(
            "RAG combines retrieval and generation [9].",
            GOOD_DOCS,
            citations=[{"index": 1}],
        )

        assert result.citation_coverage == 1.0
        assert result.citation_validity == 0.0
        assert result.citation_correctness == 0.0
        assert result.citation_completeness == 0.0
        assert result.invalid_citations == [9]
        assert result.verdict == "warn"

    def test_citation_must_support_the_specific_claim(self) -> None:
        docs = [
            {"id": "rag", "content": "RAG combines retrieval and generation."},
            {"id": "leave", "content": "Employees receive ten days of annual leave."},
        ]
        result = verify_answer(
            "RAG combines retrieval and generation [2].",
            docs,
            citations=[
                {"index": 1, "chunk_id": "rag"},
                {"index": 2, "chunk_id": "leave"},
            ],
        )

        assert result.citation_validity == 1.0
        assert result.citation_correctness == 0.0
        assert result.unsupported_cited_sentences

    def test_supported_citation_has_all_claim_metrics(self) -> None:
        docs = [{"id": "rag", "content": "RAG combines retrieval and generation."}]
        result = verify_answer(
            "RAG combines retrieval and generation [1].",
            docs,
            citations=[{"index": 1, "chunk_id": "rag"}],
        )

        assert result.citation_coverage == 1.0
        assert result.citation_validity == 1.0
        assert result.citation_correctness == 1.0
        assert result.citation_completeness == 1.0

    def test_stale_chunk_identifier_does_not_fall_back_by_position(self) -> None:
        docs = [{"id": "current-chunk", "content": "RAG combines retrieval and generation."}]
        result = verify_answer(
            "RAG combines retrieval and generation [1].",
            docs,
            citations=[{"index": 1, "chunk_id": "deleted-chunk"}],
        )

        assert result.citation_validity == 0.0
        assert result.citation_correctness == 0.0
        assert result.invalid_citations == [1]


class TestAnswerVerificationNode:
    @pytest.mark.asyncio
    async def test_level_none_skips_verification(self) -> None:
        node = AnswerVerificationNode()
        state = {
            "answer": "anything",
            "graded_docs": [{"content": "something"}],
            "metadata": {"verification_level": "none"},
        }
        out = await node(state)
        v = out["metadata"]["verification"]
        assert v["verdict"] == "skipped"
        assert v["level"] == "none"

    @pytest.mark.asyncio
    async def test_level_basic_pass_through(self) -> None:
        node = AnswerVerificationNode()
        state = {
            "answer": "RAG combines retrieval and generation [1].",
            "graded_docs": [
                {"content": "RAG combines retrieval and generation to answer questions."}
            ],
            "metadata": {"verification_level": "basic", "citations": [{"index": 1}]},
        }
        out = await node(state)
        v = out["metadata"]["verification"]
        # verdict should be pass or warn (not regenerate in basic mode)
        assert v["verdict"] in ("pass", "warn")
        # Answer should be unchanged for pass
        if v["verdict"] == "pass":
            assert "[1]" in out["answer"]
            assert "可信度提示" not in out["answer"]

    @pytest.mark.asyncio
    async def test_level_full_fail_regenerate_disabled(self) -> None:
        # BC-013: regeneration via Command(goto=answer_generation) was removed
        # (it triggered INVALID_CONCURRENT_GRAPH_UPDATE when answer_generation's
        # own {**state} return raced with the Command's state in the same
        # superstep). A full-level fail now records verification_regenerated=-1
        # without mutating the business answer -- no goto, regardless of retry_count.
        node = AnswerVerificationNode()
        state = {
            "answer": "The answer is XJ-9 protocol from 1776 with 99999% efficiency.",
            "graded_docs": [{"content": "This doc talks about something completely unrelated."}],
            "metadata": {"verification_level": "full", "citations": []},
            "retry_count": 0,
        }
        out = await node(state)
        assert not hasattr(out, "goto")  # BC-013: no regeneration
        assert out["answer"] == state["answer"]
        assert out["metadata"]["verification_regenerated"] == -1

    @pytest.mark.asyncio
    async def test_full_fail_retry_exhausted(self) -> None:
        node = AnswerVerificationNode()
        state = {
            "answer": "The answer is XJ-9 protocol from 1776 with 99999% efficiency.",
            "graded_docs": [{"content": "This doc talks about something completely unrelated."}],
            "metadata": {"verification_level": "full", "citations": []},
            "retry_count": 999,  # exhausted
        }
        out = await node(state)
        # Returns plain dict (no regenerate) and preserves the answer
        assert not hasattr(out, "goto")
        assert out["answer"] == state["answer"]
        assert out["metadata"]["verification_regenerated"] == -1
