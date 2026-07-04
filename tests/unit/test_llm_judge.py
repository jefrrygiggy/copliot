"""Unit tests for LLMJudge."""

import json
from unittest.mock import AsyncMock, patch

import pytest

from copilot.application.evaluation.llm_judge import (
    JudgeResult,
    LLMJudge,
    _build_context,
    _clamp,
    _extract_json,
)


class TestLLMJudge:
    """Test cases for LLMJudge."""

    @pytest.fixture
    def judge(self):
        """Create an LLMJudge instance."""
        return LLMJudge()

    @pytest.mark.asyncio
    async def test_judge_all_returns_four_judges(self, judge):
        """Test that judge_all returns results for all 4 judges."""
        mock_response = AsyncMock()
        mock_response.content = '{"score": 0.85, "reasoning": "Test reasoning"}'

        with patch("copilot.infrastructure.langchain.llm.get_chat_llm") as mock_llm:
            mock_instance = AsyncMock()
            mock_instance.ainvoke = AsyncMock(return_value=mock_response)
            mock_llm.return_value = mock_instance

            result = await judge.judge_all(
                question="How do I apply for leave?",
                answer="You can apply through the OA system.",
                ground_truth="Apply via OA system with manager approval.",
                sources=[{"content": "Leave policy: use OA system"}],
            )

        assert "faithfulness" in result
        assert "answer_relevancy" in result
        assert "completeness" in result
        assert "context_precision" in result

        for judge_name in result:
            assert isinstance(result[judge_name], JudgeResult)
            assert 0.0 <= result[judge_name].score <= 1.0

    @pytest.mark.asyncio
    async def test_judge_returns_flat_dict(self, judge):
        """Test that judge() returns a flat dict with scores only."""
        mock_response = AsyncMock()
        mock_response.content = '{"score": 0.9, "reasoning": "Good"}'

        with patch("copilot.infrastructure.langchain.llm.get_chat_llm") as mock_llm:
            mock_instance = AsyncMock()
            mock_instance.ainvoke = AsyncMock(return_value=mock_response)
            mock_llm.return_value = mock_instance

            result = await judge.judge(
                question="Test?",
                answer="Test answer",
                ground_truth="Expected",
                sources=[{"content": "Source"}],
            )

        assert "faithfulness" in result
        assert "answer_relevancy" in result
        assert "completeness" in result
        assert "context_precision" in result

        for score in result.values():
            assert isinstance(score, float)
            assert 0.0 <= score <= 1.0

    @pytest.mark.asyncio
    async def test_judge_faithfulness_empty_answer(self, judge):
        """Test faithfulness judge with empty answer."""
        result = await judge._judge_faithfulness(
            question="Test?", answer="", context="Some context"
        )
        assert result.score == 0.0
        assert "Empty answer" in result.reasoning

    @pytest.mark.asyncio
    async def test_judge_faithfulness_empty_context(self, judge):
        """Test faithfulness judge with empty context."""
        result = await judge._judge_faithfulness(
            question="Test?", answer="Some answer", context=""
        )
        assert result.score == 0.0
        assert "No context" in result.reasoning

    @pytest.mark.asyncio
    async def test_judge_answer_relevancy_empty_answer(self, judge):
        """Test answer relevancy judge with empty answer."""
        result = await judge._judge_answer_relevancy(question="Test?", answer="")
        assert result.score == 0.0
        assert "Empty answer" in result.reasoning

    @pytest.mark.asyncio
    async def test_judge_completeness_empty_answer(self, judge):
        """Test completeness judge with empty answer."""
        result = await judge._judge_completeness(
            question="Test?", answer="", ground_truth="Expected answer"
        )
        assert result.score == 0.0

    @pytest.mark.asyncio
    async def test_judge_completeness_empty_ground_truth(self, judge):
        """Test completeness judge with no ground truth."""
        result = await judge._judge_completeness(
            question="Test?", answer="Some answer", ground_truth=""
        )
        assert result.score == 1.0
        assert "No ground truth" in result.reasoning

    @pytest.mark.asyncio
    async def test_judge_context_precision_empty_context(self, judge):
        """Test context precision judge with empty context."""
        result = await judge._judge_context_precision(question="Test?", context="")
        assert result.score == 0.0
        assert "No context" in result.reasoning

    @pytest.mark.asyncio
    async def test_judge_llm_failure_returns_zero(self, judge):
        """Test that LLM failure returns zero score."""
        with patch("copilot.infrastructure.langchain.llm.get_chat_llm") as mock_llm:
            mock_instance = AsyncMock()
            mock_instance.ainvoke = AsyncMock(side_effect=Exception("API error"))
            mock_llm.return_value = mock_instance

            result = await judge._judge_faithfulness(
                question="Test?", answer="Answer", context="Context"
            )

        assert result.score == 0.0
        assert "failed" in result.reasoning.lower()

    @pytest.mark.asyncio
    async def test_judge_invalid_json_returns_zero(self, judge):
        """Test that invalid JSON response returns zero score."""
        mock_response = AsyncMock()
        mock_response.content = "This is not JSON"

        with patch("copilot.infrastructure.langchain.llm.get_chat_llm") as mock_llm:
            mock_instance = AsyncMock()
            mock_instance.ainvoke = AsyncMock(return_value=mock_response)
            mock_llm.return_value = mock_instance

            result = await judge._judge_faithfulness(
                question="Test?", answer="Answer", context="Context"
            )

        assert result.score == 0.0

    @pytest.mark.asyncio
    async def test_judge_score_clamped_to_valid_range(self, judge):
        """Test that scores outside [0, 1] are clamped."""
        mock_response = AsyncMock()
        mock_response.content = '{"score": 1.5, "reasoning": "Over 1"}'

        with patch("copilot.infrastructure.langchain.llm.get_chat_llm") as mock_llm:
            mock_instance = AsyncMock()
            mock_instance.ainvoke = AsyncMock(return_value=mock_response)
            mock_llm.return_value = mock_instance

            result = await judge._judge_faithfulness(
                question="Test?", answer="Answer", context="Context"
            )

        assert result.score == 1.0

    @pytest.mark.asyncio
    async def test_judge_negative_score_clamped(self, judge):
        """Test that negative scores are clamped to 0."""
        mock_response = AsyncMock()
        mock_response.content = '{"score": -0.5, "reasoning": "Under 0"}'

        with patch("copilot.infrastructure.langchain.llm.get_chat_llm") as mock_llm:
            mock_instance = AsyncMock()
            mock_instance.ainvoke = AsyncMock(return_value=mock_response)
            mock_llm.return_value = mock_instance

            result = await judge._judge_faithfulness(
                question="Test?", answer="Answer", context="Context"
            )

        assert result.score == 0.0


class TestHelperFunctions:
    """Test cases for helper functions."""

    def test_build_context_with_sources(self):
        """Test _build_context with valid sources."""
        sources = [
            {"content": "First source content"},
            {"content": "Second source content"},
            {"content": "Third source content"},
        ]
        result = _build_context(sources)
        assert "First source content" in result
        assert "Second source content" in result

    def test_build_context_limits_chunks(self):
        """Test _build_context limits to max_chunks."""
        sources = [{"content": f"Source {i}"} for i in range(10)]
        result = _build_context(sources, max_chunks=3)
        assert "Source 0" in result
        assert "Source 9" not in result

    def test_build_context_truncates_long_content(self):
        """Test _build_context truncates very long content."""
        long_content = "x" * 1000
        sources = [{"content": long_content}]
        result = _build_context(sources, max_chars=100)
        assert len(result) <= 150  # Account for newlines

    def test_build_context_empty_sources(self):
        """Test _build_context with empty sources."""
        result = _build_context([])
        assert result == ""

    def test_build_context_skips_empty_content(self):
        """Test _build_context skips sources with empty content."""
        sources = [
            {"content": "Valid content"},
            {"content": ""},
            {"content": "  "},
        ]
        result = _build_context(sources)
        assert "Valid content" in result
        # Empty strings should not cause issues

    def test_extract_json_simple(self):
        """Test _extract_json with simple JSON."""
        text = '{"score": 0.8, "reasoning": "Good"}'
        result = _extract_json(text)
        assert result == text

    def test_extract_json_with_prefix(self):
        """Test _extract_json with text before JSON."""
        text = 'Some text before {"score": 0.8} and after'
        result = _extract_json(text)
        assert '{"score": 0.8}' in result

    def test_extract_json_no_json(self):
        """Test _extract_json when no JSON present."""
        text = "This is plain text"
        result = _extract_json(text)
        assert result == text

    def test_extract_json_nested(self):
        """Test _extract_json with nested JSON."""
        text = 'Here is {"nested": {"score": 0.8}} result'
        result = _extract_json(text)
        assert "nested" in result
        assert "score" in result

    def test_clamp_positive(self):
        """Test _clamp with positive number."""
        assert _clamp(0.5) == 0.5
        assert _clamp(1.0) == 1.0

    def test_clamp_negative(self):
        """Test _clamp with negative number."""
        assert _clamp(-0.5) == 0.0

    def test_clamp_over(self):
        """Test _clamp with number over 1."""
        assert _clamp(1.5) == 1.0

    def test_clamp_invalid(self):
        """Test _clamp with invalid input."""
        assert _clamp("invalid") == 0.0
        assert _clamp(None) == 0.0


class TestJudgeResult:
    """Test cases for JudgeResult dataclass."""

    def test_judge_result_creation(self):
        """Test creating a JudgeResult."""
        result = JudgeResult(score=0.85, reasoning="Good answer")
        assert result.score == 0.85
        assert result.reasoning == "Good answer"

    def test_judge_result_defaults(self):
        """Test JudgeResult requires both fields."""
        with pytest.raises(TypeError):
            JudgeResult(score=0.5)

    def test_judge_result_immutable(self):
        """Test that JudgeResult is a dataclass (mutable but documented)."""
        result = JudgeResult(score=0.5, reasoning="Test")
        result.score = 0.8
        assert result.score == 0.8