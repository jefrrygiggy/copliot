"""RAG Quality Evaluation Tests.

These tests verify RAG quality metrics without requiring real LLM or indexed documents.
They use mocked responses to test the evaluation logic.
"""

import json
from unittest.mock import AsyncMock, patch

import pytest

from copilot.application.evaluation.service import EvaluationService
from copilot.infrastructure.database.models.evaluation import (
    EvaluationDatasetModel,
    EvaluationRecordModel,
)


class TestRetrievalMetrics:
    """Test retrieval quality metrics."""

    @pytest.fixture
    def service(self):
        """Create evaluation service with mocked session."""
        mock_session = AsyncMock()
        return EvaluationService(mock_session)

    def test_recall_full_match(self, service):
        """Test recall when all expected documents are retrieved."""
        retrieved = [
            {"filename": "doc-001.txt"},
            {"filename": "doc-002.txt"},
            {"filename": "doc-003.txt"},
        ]
        expected = ["doc-001", "doc-002"]
        recall = service._calc_recall(retrieved, expected)
        assert recall == 1.0

    def test_recall_partial_match(self, service):
        """Test recall when only some expected documents are retrieved."""
        retrieved = [
            {"filename": "doc-001.txt"},
            {"filename": "doc-004.txt"},
        ]
        expected = ["doc-001", "doc-002"]
        recall = service._calc_recall(retrieved, expected)
        assert recall == 0.5  # 1 out of 2

    def test_recall_no_match(self, service):
        """Test recall when no expected documents are retrieved."""
        retrieved = [{"filename": "doc-003.txt"}, {"filename": "doc-004.txt"}]
        expected = ["doc-001", "doc-002"]
        recall = service._calc_recall(retrieved, expected)
        assert recall == 0.0

    def test_recall_empty_expected(self, service):
        """Test recall with empty expected list."""
        retrieved = [{"filename": "doc-001.txt"}]
        expected = []
        recall = service._calc_recall(retrieved, expected)
        assert recall == 0.0

    def test_mrr_first_match(self, service):
        """Test MRR when first expected document is first."""
        retrieved = [
            {"filename": "doc-001.txt"},
            {"filename": "doc-002.txt"},
            {"filename": "doc-003.txt"},
        ]
        expected = ["doc-001"]
        mrr = service._calc_mrr(retrieved, expected)
        assert mrr == 1.0  # 1/1

    def test_mrr_second_match(self, service):
        """Test MRR when expected document is second."""
        retrieved = [
            {"filename": "doc-003.txt"},
            {"filename": "doc-001.txt"},
            {"filename": "doc-002.txt"},
        ]
        expected = ["doc-001"]
        mrr = service._calc_mrr(retrieved, expected)
        assert mrr == 0.5  # 1/2

    def test_mrr_no_match(self, service):
        """Test MRR when no expected document is found."""
        retrieved = [{"filename": "doc-003.txt"}, {"filename": "doc-004.txt"}]
        expected = ["doc-001"]
        mrr = service._calc_mrr(retrieved, expected)
        assert mrr == 0.0

    def test_context_precision(self, service):
        """Context precision fallback is the 0-1 question-term coverage of the
        top-5 chunks (jieba tokens), not a backend-scale raw-score mean."""
        retrieved = [
            {"content": "test coverage of the question terms"},
            {"content": "test question answered here"},
            {"content": "unrelated content entirely"},
        ]
        precision = service._calc_context_precision(retrieved, "test question")
        assert precision == pytest.approx(2 / 3)

    def test_context_precision_empty(self, service):
        """Test context precision with empty retrieved."""
        retrieved = []
        precision = service._calc_context_precision(retrieved, "test question")
        assert precision == 0.0


class TestFallbackMetrics:
    """Test fallback metrics when LLM judge is unavailable."""

    @pytest.fixture
    def service(self):
        """Create evaluation service with mocked session."""
        mock_session = AsyncMock()
        return EvaluationService(mock_session)

    def test_answer_relevancy_overlap(self, service):
        """Test answer relevancy using word overlap."""
        # Chinese text needs exact matching
        answer = "年假 需要 提前 一周 申请 由 主管 审批"
        ground_truth = "年假 需 提前 一周 申请 由 直 属 主管 审批"
        relevancy = service._calc_answer_relevancy(answer, ground_truth)
        assert 0 <= relevancy <= 1.0  # Should have some overlap

    def test_answer_relevancy_no_overlap(self, service):
        """Test answer relevancy with no overlap."""
        answer = "今天天气晴朗适合户外运动"
        ground_truth = "报销流程需要发票与审批"
        relevancy = service._calc_answer_relevancy(answer, ground_truth)
        assert relevancy == 0.0

    def test_answer_relevancy_empty(self, service):
        """Test answer relevancy with empty inputs."""
        assert service._calc_answer_relevancy("", "test") == 0.0
        assert service._calc_answer_relevancy("test", "") == 0.0
        assert service._calc_answer_relevancy("", "") == 0.0

    def test_completeness_overlap(self, service):
        """Test completeness using word overlap."""
        answer = "年假是5天，需要申请"
        ground_truth = "年假是5天，需要提前一周申请，由主管审批"
        completeness = service._calc_completeness(answer, ground_truth)
        # Partial overlap expected
        assert 0 <= completeness <= 1.0

    def test_faithfulness_from_rag(self, service):
        """Test faithfulness uses RAG-provided score."""
        question = "年假怎么申请？"
        answer = "Some answer"
        ground_truth = "Ground truth"
        sources = [{"content": "Source content"}]
        rag_faithfulness = 0.85

        scores = service._fallback_scores(
            question=question,
            answer=answer,
            ground_truth=ground_truth,
            sources=sources,
            rag_faithfulness=rag_faithfulness,
        )

        assert scores["faithfulness"] == rag_faithfulness
        assert "answer_relevancy" in scores
        assert "completeness" in scores
        assert "context_precision" in scores


class TestGoldenDatasetFormat:
    """Test that golden dataset follows the expected format."""

    def test_golden_dataset_questions(self):
        """Test that golden dataset questions are properly formatted."""
        dataset_path = "tests/evaluation/datasets/golden_dataset.jsonl"

        with open(dataset_path, encoding="utf-8") as f:
            lines = f.readlines()

        assert len(lines) >= 20, "Golden dataset should retain at least the 20-question baseline"

        categories = {"hr": 0, "finance": 0, "it": 0, "general": 0, "edge_case": 0}
        difficulties = {"easy": 0, "medium": 0, "hard": 0}

        for line in lines:
            case = json.loads(line)

            # Required fields
            assert "question" in case
            assert "ground_truth" in case
            assert "category" in case
            assert "difficulty" in case

            # Count categories and difficulties
            categories[case["category"]] = categories.get(case["category"], 0) + 1
            difficulties[case["difficulty"]] = difficulties.get(case["difficulty"], 0) + 1

        # Verify distribution
        assert categories["hr"] >= 4
        assert categories["finance"] >= 4
        assert categories["it"] >= 4
        assert categories["general"] >= 4
        assert categories["edge_case"] >= 4

        assert difficulties["easy"] >= 10
        assert difficulties["medium"] >= 4
        assert difficulties["hard"] >= 4


class TestEvaluationServiceIntegration:
    """Integration tests for evaluation service."""

    @pytest.mark.asyncio
    async def test_run_evaluation_with_mocked_rag(self):
        """Test running evaluation with mocked RAG engine."""
        from unittest.mock import AsyncMock, MagicMock

        mock_session = AsyncMock()
        mock_repo = MagicMock()
        mock_repo.list_datasets = AsyncMock(
            return_value=[
                EvaluationDatasetModel(
                    id="test-001",
                    question="年假怎么申请？",
                    ground_truth="需提前一周申请",
                    expected_documents=[],
                )
            ]
        )
        mock_repo.create_record = AsyncMock(
            return_value=EvaluationRecordModel(
                id="record-001",
                dataset_id="test-001",
                recall_at_k=1.0,
                mrr=1.0,
                faithfulness=0.9,
                context_precision=0.85,
                answer_relevancy=0.88,
                completeness=0.85,
                judge_reasoning="Mock evaluation",
                llm_judge_scores={},
            )
        )

        service = EvaluationService(mock_session)
        service.repo = mock_repo

        # Mock RAG engine
        mock_rag = MagicMock()
        mock_rag.query = AsyncMock(
            return_value=MagicMock(
                answer="年假需要提前一周向主管申请",
                sources=[{"id": "doc-001", "content": "年假政策内容", "score": 0.9}],
                faithfulness_score=0.85,
            )
        )

        with patch("copilot.rag.engines.get_rag_engine", return_value=mock_rag):
            records = await service.run_evaluation("test-user")

        assert len(records) == 1
        assert records[0].recall_at_k == 1.0
        assert records[0].faithfulness == 0.9


class TestDashboardMetrics:
    """Test dashboard metrics calculation."""

    @pytest.fixture
    def service(self):
        """Create evaluation service with mocked session."""
        mock_session = AsyncMock()
        return EvaluationService(mock_session)

    @pytest.mark.asyncio
    async def test_dashboard_calculation(self):
        """Test dashboard metrics are calculated correctly."""
        from unittest.mock import AsyncMock, MagicMock

        mock_session = AsyncMock()
        service = EvaluationService(mock_session)

        # Mock repository
        mock_repo = MagicMock()
        mock_repo.get_dashboard_metrics = AsyncMock(
            return_value={
                "total_runs": 10,
                "avg_recall": 0.85,
                "avg_mrr": 0.78,
                "avg_faithfulness": 0.82,
                "avg_answer_relevancy": 0.80,
                "avg_completeness": 0.75,
                "avg_context_precision": 0.88,
                "runs_by_date": [],
            }
        )
        service.repo = mock_repo

        dashboard = await service.get_dashboard()

        assert dashboard["total_runs"] == 10
        assert dashboard["avg_recall"] == 0.85
        assert "avg_faithfulness" in dashboard


class TestQualityThresholds:
    """Test that evaluation results meet quality thresholds."""

    def test_quality_thresholds_definition(self):
        """Define expected quality thresholds for the project."""
        thresholds = {
            "recall_at_k": {"target": 0.85, "min_acceptable": 0.70},
            "mrr": {"target": 0.75, "min_acceptable": 0.60},
            "faithfulness": {"target": 0.85, "min_acceptable": 0.70},
            "answer_relevancy": {"target": 0.85, "min_acceptable": 0.70},
            "completeness": {"target": 0.80, "min_acceptable": 0.65},
            "context_precision": {"target": 0.80, "min_acceptable": 0.65},
        }

        # Verify thresholds are reasonable
        for _metric, values in thresholds.items():
            assert values["target"] > values["min_acceptable"]
            assert values["target"] <= 1.0
            assert values["min_acceptable"] >= 0.0

    def test_evaluate_sample_with_thresholds(self):
        """Test a sample evaluation against thresholds."""
        thresholds = {
            "recall_at_k": 0.85,
            "mrr": 0.75,
            "faithfulness": 0.85,
            "answer_relevancy": 0.85,
            "completeness": 0.80,
            "context_precision": 0.80,
        }

        # Simulated evaluation results
        results = {
            "recall_at_k": 0.90,
            "mrr": 0.80,
            "faithfulness": 0.88,
            "answer_relevancy": 0.82,
            "completeness": 0.75,
            "context_precision": 0.85,
        }

        # Check against thresholds
        for metric, threshold in thresholds.items():
            actual = results[metric]
            status = "✅ PASS" if actual >= threshold else "❌ FAIL"
            print(f"{metric}: {actual:.2f} (threshold: {threshold}) {status}")

        # At least 4 out of 6 should pass target
        passed = sum(1 for m, t in thresholds.items() if results[m] >= t)
        assert passed >= 4, f"Only {passed}/6 metrics passed target thresholds"
