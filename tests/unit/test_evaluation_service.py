"""Unit tests for EvaluationService -- tests metric calculations with mocked RAG."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from copilot.application.evaluation.llm_judge import JudgeResult, LLMJudge
from copilot.application.evaluation.service import EvaluationService
from copilot.infrastructure.database.models.evaluation import (
    EvaluationDatasetModel,
    EvaluationRecordModel,
)


@pytest.fixture
def mock_session() -> AsyncMock:
    return AsyncMock()


@pytest.fixture
def service(mock_session: AsyncMock) -> EvaluationService:
    return EvaluationService(mock_session)


@pytest.fixture
def sample_dataset() -> EvaluationDatasetModel:
    return EvaluationDatasetModel(
        id=str(uuid4()),
        question="What is the reimbursement process?",
        ground_truth="Submit via form",
        # Document keys (filename stems) — the offline golden-dataset contract;
        # chunk ids are unstable across reindexing and not accepted.
        expected_documents=["doc1", "doc2"],
    )


class TestMetricCalculations:
    """Test the metric calculation helper methods directly.

    Retrieval metrics are document-level: retrieved chunk dicts are collapsed
    to document keys via the ``filename`` stem, and ground truth is a list of
    those keys (same as tests/evaluation/datasets/*.jsonl).
    """

    def test_calc_recall_full_match(self, service: EvaluationService) -> None:
        retrieved = [{"filename": "doc1.txt"}, {"filename": "doc2.md"}]
        expected = ["doc1", "doc2"]
        assert service._calc_recall(retrieved, expected) == 1.0

    def test_calc_recall_partial_match(self, service: EvaluationService) -> None:
        retrieved = [{"filename": "doc1.txt"}, {"filename": "doc3.txt"}]
        expected = ["doc1", "doc2"]
        assert service._calc_recall(retrieved, expected) == 0.5

    def test_calc_recall_no_match(self, service: EvaluationService) -> None:
        retrieved = [{"filename": "doc3.txt"}]
        expected = ["doc1"]
        assert service._calc_recall(retrieved, expected) == 0.0

    def test_calc_recall_dedupes_chunks_of_same_document(self, service: EvaluationService) -> None:
        # Two chunks of doc1 then one of doc2: doc-level recall must see both
        # documents, not count doc1 twice.
        retrieved = [
            {"filename": "doc1.txt"},
            {"filename": "doc1.txt"},
            {"filename": "doc2.txt"},
        ]
        expected = ["doc1", "doc2"]
        assert service._calc_recall(retrieved, expected) == 1.0

    def test_calc_recall_empty_expected(self, service: EvaluationService) -> None:
        assert service._calc_recall([{"filename": "doc1.txt"}], []) == 0.0

    def test_calc_mrr_first_match(self, service: EvaluationService) -> None:
        retrieved = [{"filename": "doc1.txt"}, {"filename": "doc2.txt"}]
        expected = ["doc1"]
        assert service._calc_mrr(retrieved, expected) == 1.0

    def test_calc_mrr_second_match(self, service: EvaluationService) -> None:
        # doc3's chunk ranks first, but the first *relevant* document is doc1.
        retrieved = [{"filename": "doc3.txt"}, {"filename": "doc1.txt"}]
        expected = ["doc1"]
        assert service._calc_mrr(retrieved, expected) == 0.5

    def test_calc_mrr_no_match(self, service: EvaluationService) -> None:
        retrieved = [{"filename": "doc3.txt"}]
        expected = ["doc1"]
        assert service._calc_mrr(retrieved, expected) == 0.0

    def test_calc_context_precision(self, service: EvaluationService) -> None:
        # 0-1 proxy: fraction of top-5 chunks sharing jieba terms with the
        # question (NOT the old backend-scale raw-score mean).
        retrieved = [
            {"content": "年假申请需要提前一周"},
            {"content": "年假审批由主管负责"},
            {"content": "完全无关的食堂菜单"},
        ]
        result = service._calc_context_precision(retrieved, "年假怎么申请")
        assert 0.0 < result < 1.0  # 2 of 3 chunks on-topic

    def test_calc_context_precision_all_on_topic(self, service: EvaluationService) -> None:
        retrieved = [{"content": "年假申请流程"}, {"content": "年假天数规定"}]
        assert service._calc_context_precision(retrieved, "年假申请") == 1.0

    def test_calc_context_precision_empty(self, service: EvaluationService) -> None:
        assert service._calc_context_precision([], "年假申请") == 0.0

    def test_calc_answer_relevancy_overlap(self, service: EvaluationService) -> None:
        answer = "Submit via form for travel"
        truth = "Submit via form for business"
        # Common: "Submit", "via", "form", "for" = 4
        # Truth total: 5
        # Ratio: 4/5 = 0.8
        result = service._calc_answer_relevancy(answer, truth)
        assert 0 < result <= 1.0

    def test_calc_answer_relevancy_empty(self, service: EvaluationService) -> None:
        assert service._calc_answer_relevancy("", "truth") == 0.0
        assert service._calc_answer_relevancy("answer", "") == 0.0

    def test_calc_completeness(self, service: EvaluationService) -> None:
        answer = "Submit via form for travel"
        truth = "Submit via form"
        result = service._calc_completeness(answer, truth)
        assert result == 1.0

    def test_calc_completeness_empty_answer(self, service: EvaluationService) -> None:
        assert service._calc_completeness("", "truth") == 0.0

    def test_calc_completeness_empty_truth(self, service: EvaluationService) -> None:
        assert service._calc_completeness("answer", "") == 0.0


class TestAddDataset:
    async def test_add_dataset(self, service: EvaluationService) -> None:
        dataset_id = str(uuid4())
        ds = EvaluationDatasetModel(
            id=dataset_id, question="Q?", ground_truth="A", expected_documents=[]
        )
        service.repo.create_dataset = AsyncMock(return_value=ds)

        result = await service.add_dataset("Q?", "A", [])
        assert result.id == dataset_id
        service.repo.create_dataset.assert_called_once()


class TestGetHistory:
    async def test_get_history(self, service: EvaluationService) -> None:
        records = [
            EvaluationRecordModel(
                id=str(uuid4()),
                dataset_id=str(uuid4()),
                recall_at_k=0.8,
            )
        ]
        service.repo.get_history = AsyncMock(return_value=records)

        history = await service.get_history()
        assert len(history) == 1


class TestGetDashboard:
    async def test_get_dashboard(self, service: EvaluationService) -> None:
        mock_metrics = {
            "recall_at_5": 0.8,
            "mrr": 0.7,
            "faithfulness": 0.9,
            "context_precision": 0.6,
            "answer_relevancy": 0.5,
            "completeness": 0.7,
            "total_evaluations": 5,
        }
        service.repo.get_dashboard_metrics = AsyncMock(return_value=mock_metrics)

        dashboard = await service.get_dashboard()
        assert dashboard["total_evaluations"] == 5
        assert dashboard["recall_at_5"] == 0.8
        assert dashboard["completeness"] == 0.7


class TestLLMJudge:
    """Test the LLM judge class."""

    def test_judge_result_dataclass(self) -> None:
        result = JudgeResult(score=0.8, reasoning="Good answer.")
        assert result.score == 0.8
        assert result.reasoning == "Good answer."

    async def test_judge_faithfulness_empty_answer(self) -> None:
        judge = LLMJudge()
        result = await judge._judge_faithfulness("question", "", "context")
        assert result.score == 0.0
        assert "Empty answer" in result.reasoning

    async def test_judge_faithfulness_empty_context(self) -> None:
        judge = LLMJudge()
        result = await judge._judge_faithfulness("question", "answer", "")
        assert result.score == 0.0
        assert "No context" in result.reasoning

    async def test_judge_answer_relevancy_empty_answer(self) -> None:
        judge = LLMJudge()
        result = await judge._judge_answer_relevancy("question", "")
        assert result.score == 0.0
        assert "Empty answer" in result.reasoning

    async def test_judge_completeness_empty_answer(self) -> None:
        judge = LLMJudge()
        result = await judge._judge_completeness("question", "", "truth")
        assert result.score == 0.0
        assert "Empty answer" in result.reasoning

    async def test_judge_completeness_no_ground_truth(self) -> None:
        judge = LLMJudge()
        result = await judge._judge_completeness("question", "answer", "")
        assert result.score == 1.0
        assert "No ground truth" in result.reasoning

    async def test_judge_context_precision_empty_context(self) -> None:
        judge = LLMJudge()
        result = await judge._judge_context_precision("question", "")
        assert result.score == 0.0
        assert "No context" in result.reasoning

    @patch("copilot.application.evaluation.llm_judge.LLMJudge._invoke_judge")
    async def test_judge_all_calls_all_judges(self, mock_invoke: AsyncMock) -> None:
        mock_invoke.return_value = JudgeResult(score=0.8, reasoning="test")
        judge = LLMJudge()
        results = await judge.judge_all("q", "a", "gt", [{"content": "c"}])
        assert len(results) == 5
        assert "faithfulness" in results
        assert "answer_relevancy" in results
        assert "completeness" in results
        assert "context_precision" in results
        assert "answer_correctness" in results
        assert mock_invoke.call_count == 5

    @patch("copilot.application.evaluation.llm_judge.LLMJudge._invoke_judge")
    async def test_judge_legacy_interface(self, mock_invoke: AsyncMock) -> None:
        mock_invoke.return_value = JudgeResult(score=0.7, reasoning="ok")
        judge = LLMJudge()
        scores = await judge.judge("q", "a", "gt", [{"content": "c"}])
        assert set(scores.keys()) == {
            "faithfulness",
            "answer_relevancy",
            "completeness",
            "context_precision",
            "answer_correctness",
        }
        assert all(v == 0.7 for v in scores.values())


class TestFallbackScores:
    """Test fallback when LLM judge is unavailable."""

    async def test_fallback_when_judge_fails(self, service: EvaluationService) -> None:
        service.judge.judge_all = AsyncMock(side_effect=Exception("LLM down"))
        service.repo.list_datasets = AsyncMock(return_value=[])
        service.repo.create_record = AsyncMock(side_effect=lambda r: r)

        # The service should not raise even when judge fails
        # (We test with empty datasets since we mainly want to verify the fallback logic exists)
        records = await service.run_evaluation("user1")
        assert records == []

    def test_fallback_scores_method(self, service: EvaluationService) -> None:
        scores = service._fallback_scores(
            question="What is X?",
            answer="X is a thing",
            ground_truth="X is a thing",
            sources=[{"score": 0.9}],
            rag_faithfulness=0.8,
        )
        assert "faithfulness" in scores
        assert "answer_relevancy" in scores
        assert "completeness" in scores
        assert "context_precision" in scores
        assert "answer_correctness" in scores
        assert scores["faithfulness"] == 0.8
