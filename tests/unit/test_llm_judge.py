"""Unit tests for LLMJudge."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from copilot.application.evaluation.llm_judge import (
    JUDGE_PROMPT_VERSION,
    JudgeResult,
    LLMJudge,
    _build_context,
    _clamp,
    _extract_json,
    judge_metadata,
)


class TestLLMJudge:
    """Test cases for LLMJudge."""

    @pytest.fixture
    def judge(self):
        """Create an LLMJudge instance."""
        return LLMJudge()

    @pytest.mark.asyncio
    async def test_judge_all_returns_five_judges(self, judge):
        """Test that judge_all returns results for all five judges."""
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
        assert "answer_correctness" in result

        for judge_name in result:
            assert isinstance(result[judge_name], JudgeResult)
            assert 0.0 <= result[judge_name].score <= 1.0

    @pytest.mark.asyncio
    async def test_judge_all_runs_independent_dimensions_concurrently(self, judge):
        active = 0
        max_active = 0

        async def dimension(*args, **kwargs):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0)
            active -= 1
            return JudgeResult(0.8, "ok")

        with (
            patch.object(judge, "_judge_faithfulness", dimension),
            patch.object(judge, "_judge_answer_relevancy", dimension),
            patch.object(judge, "_judge_completeness", dimension),
            patch.object(judge, "_judge_context_precision", dimension),
            patch.object(judge, "_judge_answer_correctness", dimension),
        ):
            result = await judge.judge_all("question", "answer", "truth", [])

        assert max_active == 5
        assert len(result) == 5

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
        assert "answer_correctness" in result

    @pytest.mark.asyncio
    async def test_answer_correctness_requires_ground_truth(self, judge):
        result = await judge._judge_answer_correctness("Test?", "Answer", "")
        assert result.score == 0.0
        assert "undefined" in result.reasoning

    @pytest.mark.asyncio
    async def test_judge_faithfulness_empty_answer(self, judge):
        """Test faithfulness judge with empty answer."""
        result = await judge._judge_faithfulness(question="Test?", answer="", context="Some context")
        assert result.score == 0.0
        assert "Empty answer" in result.reasoning

    @pytest.mark.asyncio
    async def test_judge_faithfulness_empty_context(self, judge):
        """No-context control-flow answers are judged instead of forced to zero."""
        mock_response = AsyncMock()
        mock_response.content = '{"score": 1.0, "reasoning": "Appropriate clarification"}'

        with patch("copilot.infrastructure.langchain.llm.get_chat_llm") as mock_llm:
            mock_instance = AsyncMock()
            mock_instance.ainvoke = AsyncMock(return_value=mock_response)
            mock_llm.return_value = mock_instance

            result = await judge._judge_faithfulness(
                question="Which policy?",
                answer="Please clarify which policy you mean.",
                context="",
                ground_truth="Ask the user to clarify.",
            )

        assert result.score == 1.0
        prompt = mock_instance.ainvoke.await_args.args[0]
        assert "[No context retrieved]" in prompt
        assert "Ask the user to clarify" in prompt

    @pytest.mark.asyncio
    async def test_judge_answer_relevancy_empty_answer(self, judge):
        """Test answer relevancy judge with empty answer."""
        result = await judge._judge_answer_relevancy(question="Test?", answer="")
        assert result.score == 0.0
        assert "Empty answer" in result.reasoning

    @pytest.mark.asyncio
    async def test_judge_completeness_empty_answer(self, judge):
        """Test completeness judge with empty answer."""
        result = await judge._judge_completeness(question="Test?", answer="", ground_truth="Expected answer")
        assert result.score == 0.0

    @pytest.mark.asyncio
    async def test_judge_completeness_empty_ground_truth(self, judge):
        """Test completeness judge with no ground truth."""
        result = await judge._judge_completeness(question="Test?", answer="Some answer", ground_truth="")
        assert result.score == 1.0
        assert "No ground truth" in result.reasoning

    @pytest.mark.asyncio
    async def test_judge_context_precision_empty_context(self, judge):
        """Empty context is judged against expected control-flow behavior."""
        mock_response = AsyncMock()
        mock_response.content = '{"score": 1.0, "reasoning": "No retrieval was needed"}'

        with patch("copilot.infrastructure.langchain.llm.get_chat_llm") as mock_llm:
            mock_instance = AsyncMock()
            mock_instance.ainvoke = AsyncMock(return_value=mock_response)
            mock_llm.return_value = mock_instance

            result = await judge._judge_context_precision(
                question="Which policy?",
                context="",
                ground_truth="Ask the user to clarify.",
            )

        assert result.score == 1.0

    @pytest.mark.asyncio
    async def test_answer_relevancy_prompt_includes_expected_abstention(self, judge):
        mock_response = AsyncMock()
        mock_response.content = '{"score": 1.0, "reasoning": "Correct refusal"}'

        with patch("copilot.infrastructure.langchain.llm.get_chat_llm") as mock_llm:
            mock_instance = AsyncMock()
            mock_instance.ainvoke = AsyncMock(return_value=mock_response)
            mock_llm.return_value = mock_instance

            result = await judge._judge_answer_relevancy(
                question="Tell me about an external topic",
                answer="This is outside the internal knowledge base.",
                ground_truth="Decline and explain the enterprise scope.",
            )

        assert result.score == 1.0
        assert "Decline and explain" in mock_instance.ainvoke.await_args.args[0]

    @pytest.mark.asyncio
    async def test_judge_llm_failure_returns_not_ok_after_retries(self, judge):
        """Persistent LLM failure: retried, then ok=False (never a fake 0)."""
        with (
            patch("copilot.infrastructure.langchain.llm.get_chat_llm") as mock_llm,
            patch("copilot.application.evaluation.llm_judge._JUDGE_RETRY_BACKOFF_S", 0),
        ):
            mock_instance = AsyncMock()
            mock_instance.ainvoke = AsyncMock(side_effect=Exception("API error"))
            mock_llm.return_value = mock_instance

            result = await judge._judge_faithfulness(question="Test?", answer="Answer", context="Context")

        assert result.score == 0.0
        assert result.ok is False
        assert "failed" in result.reasoning.lower()
        assert mock_instance.ainvoke.await_count == 3

    @pytest.mark.asyncio
    async def test_judge_transient_failure_recovers_on_retry(self, judge):
        """A single transient failure is retried and the real score returned."""
        ok_response = AsyncMock()
        ok_response.content = '{"score": 0.7, "reasoning": "fine"}'

        with (
            patch("copilot.infrastructure.langchain.llm.get_chat_llm") as mock_llm,
            patch("copilot.application.evaluation.llm_judge._JUDGE_RETRY_BACKOFF_S", 0),
        ):
            mock_instance = AsyncMock()
            mock_instance.ainvoke = AsyncMock(side_effect=[Exception("429 rate limit"), ok_response])
            mock_llm.return_value = mock_instance

            result = await judge._judge_faithfulness(question="Test?", answer="Answer", context="Context")

        assert result.score == 0.7
        assert result.ok is True
        assert mock_instance.ainvoke.await_count == 2

    @pytest.mark.asyncio
    async def test_judge_invalid_json_returns_not_ok(self, judge):
        """Unparseable judge output: retried, then ok=False."""
        mock_response = AsyncMock()
        mock_response.content = "This is not JSON"

        with (
            patch("copilot.infrastructure.langchain.llm.get_chat_llm") as mock_llm,
            patch("copilot.application.evaluation.llm_judge._JUDGE_RETRY_BACKOFF_S", 0),
        ):
            mock_instance = AsyncMock()
            mock_instance.ainvoke = AsyncMock(return_value=mock_response)
            mock_llm.return_value = mock_instance

            result = await judge._judge_faithfulness(question="Test?", answer="Answer", context="Context")

        assert result.score == 0.0
        assert result.ok is False

    @pytest.mark.asyncio
    async def test_judge_score_clamped_to_valid_range(self, judge):
        """Test that scores outside [0, 1] are clamped."""
        mock_response = AsyncMock()
        mock_response.content = '{"score": 1.5, "reasoning": "Over 1"}'

        with patch("copilot.infrastructure.langchain.llm.get_chat_llm") as mock_llm:
            mock_instance = AsyncMock()
            mock_instance.ainvoke = AsyncMock(return_value=mock_response)
            mock_llm.return_value = mock_instance

            result = await judge._judge_faithfulness(question="Test?", answer="Answer", context="Context")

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

            result = await judge._judge_faithfulness(question="Test?", answer="Answer", context="Context")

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

    def test_build_context_default_covers_deep_research_source_limit(self):
        sources = [{"content": f"Source {i}"} for i in range(16)]

        result = _build_context(sources)

        assert "Source 14" in result
        assert "Source 15" not in result

    def test_build_context_truncates_long_content(self):
        """Test _build_context truncates very long content."""
        long_content = "x" * 1000
        sources = [{"content": long_content}]
        result = _build_context(sources, max_chars=100)
        assert len(result) <= 150  # Account for newlines

    def test_build_context_default_keeps_evidence_after_first_500_chars(self):
        content = "x" * 1077 + "离职手续证据"

        result = _build_context([{"content": content}])

        assert "离职手续证据" in result

    def test_build_context_enforces_global_character_budget(self):
        sources = [{"content": "x" * 1000} for _ in range(10)]

        result = _build_context(sources, max_total_chars=2500)

        assert len(result) <= 2550  # separators add a small fixed overhead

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


class TestJudgeMetadata:
    """Judge provenance - a judge score is only reproducible if the judging
    model is known. P1-3: persist provider/model/base_url/temperature/prompt_version.
    """

    def test_metadata_has_required_keys(self):
        meta = judge_metadata()
        for key in ("provider", "model", "base_url_host", "temperature", "prompt_version"):
            assert key in meta, f"missing provenance key: {key}"

    def test_metadata_provider_matches_settings(self):
        from copilot.config import settings

        expected = (settings.LLM_PROVIDER or "anthropic").lower()
        assert judge_metadata()["provider"] == expected

    def test_metadata_temperature_is_zero_for_determinism(self):
        # The judge must run at temperature=0 so scores are reproducible; a
        # non-zero judge temperature would make the eval non-deterministic.
        assert judge_metadata()["temperature"] == 0.0

    def test_metadata_prompt_version_is_string_constant(self):
        assert judge_metadata()["prompt_version"] == JUDGE_PROMPT_VERSION
        assert isinstance(JUDGE_PROMPT_VERSION, str)
        # v1 is the initial version; any prompt template change must bump it.
        assert JUDGE_PROMPT_VERSION  # non-empty

    def test_metadata_base_url_host_is_netloc_only(self):
        # base_url_host must be the host (api.x.com), never the full URL with
        # path - the path can carry no secrets here, but recording only the
        # netloc keeps provenance minimal and avoids logging endpoint paths.
        from urllib.parse import urlparse

        from copilot.config import settings

        host = judge_metadata()["base_url_host"]
        meta = judge_metadata()
        base_url = settings.ANTHROPIC_BASE_URL if meta["provider"] == "anthropic" else settings.OPENAI_BASE_URL
        if base_url:
            assert host == urlparse(base_url).netloc
        else:
            assert host is None

    def test_metadata_anthropic_model_selected(self):
        from copilot.config import settings

        with patch.object(settings, "LLM_PROVIDER", "anthropic"):
            meta = judge_metadata()
            assert meta["model"] == settings.ANTHROPIC_MODEL

    def test_metadata_openai_model_selected(self):
        from copilot.config import settings

        with patch.object(settings, "LLM_PROVIDER", "openai"):
            meta = judge_metadata()
            assert meta["model"] == settings.OPENAI_MODEL
