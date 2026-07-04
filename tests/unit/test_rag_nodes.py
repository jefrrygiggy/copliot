"""Unit tests for RAG graph components — tests state structure and routing logic."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from copilot.rag.graph import MAX_REWRITES, build_rag_graph
from copilot.rag.nodes.document_grading import DocumentGradingNode
from copilot.rag.nodes.faithfulness_check import FaithfulnessCheckNode
from copilot.rag.state import AgentState


@pytest.fixture
def base_state() -> dict:
    return {
        "user_id": "user123",
        "session_id": str(uuid4()),
        "question": "报销流程是什么",
        "rewritten_question": "",
        "intent": "",
        "retrieved_docs": [],
        "graded_docs": [],
        "answer": "",
        "faithfulness_score": 0.0,
        "retry_count": 0,
        "metadata": {},
    }


class TestAgentState:
    def test_state_structure(self, base_state: dict) -> None:
        assert "user_id" in base_state
        assert "question" in base_state
        assert "intent" in base_state
        assert "retrieved_docs" in base_state
        assert "graded_docs" in base_state
        assert "answer" in base_state
        assert "faithfulness_score" in base_state
        assert "retry_count" in base_state


class TestRAGGraph:
    def test_max_rewrites_value(self) -> None:
        assert MAX_REWRITES == 2

    def test_build_rag_graph(self) -> None:
        graph = build_rag_graph()
        assert graph is not None


class TestDocumentGradingNode:
    async def test_grading_empty_docs(self, base_state: dict) -> None:
        node = DocumentGradingNode()
        result = await node(base_state)
        assert result["graded_docs"] == []

    async def test_grading_with_high_score_docs(self, base_state: dict) -> None:
        # Mock LLM to always pass
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = '{"relevance": 0.9, "coverage": 0.9, "confidence": 0.9, "pass": true}'
        mock_llm.ainvoke = AsyncMock(return_value=mock_response)

        with patch.object(DocumentGradingNode, "__init__", lambda self: None):
            node = DocumentGradingNode()
            node.llm = mock_llm

        base_state["retrieved_docs"] = [
            {"id": "1", "content": "content", "score": 0.9, "source": "doc1"},
        ]
        result = await node(base_state)
        assert len(result["graded_docs"]) == 1

    def test_parse_json(self) -> None:
        node = DocumentGradingNode()
        # With code block
        result = node._parse_json("```json\n{\"confidence\": 0.9}\n```")
        assert result["confidence"] == 0.9
        # Without code block
        result = node._parse_json('{"confidence": 0.8}')
        assert result["confidence"] == 0.8
        # Invalid JSON
        result = node._parse_json("not json")
        assert result["confidence"] == 0.5


class TestFaithfulnessCheckNode:
    async def test_empty_answer(self, base_state: dict) -> None:
        node = FaithfulnessCheckNode()
        base_state["answer"] = ""
        base_state["graded_docs"] = []
        result = await node(base_state)
        assert result["faithfulness_score"] == 0.0

    async def test_empty_docs(self, base_state: dict) -> None:
        node = FaithfulnessCheckNode()
        base_state["answer"] = "Some answer"
        base_state["graded_docs"] = []
        result = await node(base_state)
        assert result["faithfulness_score"] == 0.0

    async def test_records_knowledge_gap_on_low_score(self, base_state: dict) -> None:
        # Mock LLM to return low score
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = '{"score": 0.5, "reason": "low faithfulness"}'
        mock_llm.ainvoke = AsyncMock(return_value=mock_response)

        with patch.object(FaithfulnessCheckNode, "__init__", lambda self: None):
            node = FaithfulnessCheckNode()
            node.llm = mock_llm

        base_state["answer"] = "Some answer"
        base_state["graded_docs"] = [
            {"id": "1", "content": "doc content", "score": 0.8, "source": "doc1"},
        ]
        result = await node(base_state)
        assert result["faithfulness_score"] == 0.5
        assert "knowledge_gap" in result["metadata"]
        assert result["metadata"]["knowledge_gap"]["gap_type"] == "hallucination"

    async def test_no_gap_on_high_score(self, base_state: dict) -> None:
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = '{"score": 0.9, "reason": "good"}'
        mock_llm.ainvoke = AsyncMock(return_value=mock_response)

        with patch.object(FaithfulnessCheckNode, "__init__", lambda self: None):
            node = FaithfulnessCheckNode()
            node.llm = mock_llm

        base_state["answer"] = "Some answer"
        base_state["graded_docs"] = [
            {"id": "1", "content": "doc content", "score": 0.8, "source": "doc1"},
        ]
        result = await node(base_state)
        assert result["faithfulness_score"] == 0.9
        assert "knowledge_gap" not in result["metadata"]


class TestRetrievalNodeMerge:
    def test_merge_deduplicates(self) -> None:
        from copilot.rag.nodes.retrieval import RetrievalNode

        node = RetrievalNode()
        vector = [
            {"id": "1", "score": 0.9, "content": "v1"},
            {"id": "2", "score": 0.8, "content": "v2"},
        ]
        text = [
            {"id": "2", "score": 0.7, "content": "t2"},  # duplicate id
            {"id": "3", "score": 0.6, "content": "t3"},
        ]
        merged = node._merge_results(vector, text)
        assert len(merged) == 3
        ids = {d["id"] for d in merged}
        assert ids == {"1", "2", "3"}


class TestQueryRewrite:
    async def test_rewrite_increments_retry(self, base_state: dict) -> None:
        from copilot.rag.nodes.query_rewrite import QueryRewriteNode

        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "员工差旅报销申请流程和审批要求"
        mock_llm.ainvoke = AsyncMock(return_value=mock_response)

        with patch.object(QueryRewriteNode, "__init__", lambda self: None):
            node = QueryRewriteNode()
            node.llm = mock_llm

        result = await node(base_state)
        assert result["retry_count"] == 1
        assert result["rewritten_question"] == "员工差旅报销申请流程和审批要求"

    async def test_rewrite_max_retries(self, base_state: dict) -> None:
        from copilot.rag.nodes.query_rewrite import MAX_REWRITES, QueryRewriteNode

        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "test"
        mock_llm.ainvoke = AsyncMock(return_value=mock_response)

        with patch.object(QueryRewriteNode, "__init__", lambda self: None):
            node = QueryRewriteNode()
            node.llm = mock_llm

        # Pre-set retry_count at max
        base_state["retry_count"] = MAX_REWRITES
        result = await node(base_state)
        assert result["retry_count"] == MAX_REWRITES + 1
