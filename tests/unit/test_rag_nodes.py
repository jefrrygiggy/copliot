"""Unit tests for RAG graph components — tests state structure and routing logic."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from copilot.rag.graph import MAX_REWRITES, build_rag_graph
from copilot.rag.nodes.answer_generation import AnswerGenerationNode
from copilot.rag.nodes.document_grading import DocumentGradingNode
from copilot.rag.nodes.faithfulness_check import FaithfulnessCheckNode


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
        assert MAX_REWRITES == 1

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
        with patch(
            "copilot.rag.nodes.document_grading._grading_threshold",
            return_value=0.5,
        ):
            result = await node(base_state)
        assert len(result["graded_docs"]) == 1
        mock_llm.ainvoke.assert_not_awaited()
        assert result["metadata"]["grading"]["method"] == "deterministic_evidence_gate"

    async def test_basic_weak_evidence_rewrites_without_llm(
        self,
        base_state: dict,
    ) -> None:
        node = DocumentGradingNode()
        node.llm = MagicMock()
        node.llm.ainvoke = AsyncMock(side_effect=AssertionError("LLM must not run"))
        base_state["retrieved_docs"] = [
            {"id": "1", "content": "weak", "score": 0.1, "source": "doc1"},
        ]

        with patch(
            "copilot.rag.nodes.document_grading._grading_threshold",
            return_value=0.5,
        ):
            result = await node(base_state)

        assert result["graded_docs"] == []
        assert result["metadata"]["grading"]["status"] == "fail"
        node.llm.ainvoke.assert_not_awaited()

    async def test_full_mode_keeps_llm_coverage_gate(
        self,
        base_state: dict,
    ) -> None:
        node = DocumentGradingNode()
        response = MagicMock()
        response.content = '{"confidence": 0.9, "pass": true}'
        node.llm = MagicMock()
        node.llm.ainvoke = AsyncMock(return_value=response)
        node._parse_json = MagicMock(
            return_value={"confidence": 0.9, "pass": True}
        )
        base_state["metadata"]["verification_level"] = "full"
        base_state["retrieved_docs"] = [
            {"id": "1", "content": "evidence", "score": 0.2, "source": "doc1"},
        ]

        with patch(
            "copilot.rag.nodes.document_grading._grading_threshold",
            return_value=0.5,
        ):
            result = await node(base_state)

        assert result["graded_docs"]
        assert result["metadata"]["grading"]["method"] == "llm_coverage_gate"
        node.llm.ainvoke.assert_awaited_once()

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
        base_state["metadata"]["verification_level"] = "full"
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
        base_state["metadata"]["verification_level"] = "full"
        base_state["graded_docs"] = [
            {"id": "1", "content": "doc content", "score": 0.8, "source": "doc1"},
        ]
        result = await node(base_state)
        assert result["faithfulness_score"] == 0.9
        assert "knowledge_gap" not in result["metadata"]

    async def test_basic_reuses_deterministic_verification_without_llm(
        self,
        base_state: dict,
    ) -> None:
        node = FaithfulnessCheckNode()
        node.llm = MagicMock()
        node.llm.ainvoke = AsyncMock(side_effect=AssertionError("LLM must not run"))
        base_state["answer"] = "病假需要医院证明 [1]"
        base_state["graded_docs"] = [
            {"id": "1", "content": "病假需要上传医院证明。", "score": 0.8},
        ]
        base_state["metadata"] = {
            "verification_level": "basic",
            "verification": {"grounded_ratio": 0.92},
        }

        result = await node(base_state)

        assert result["faithfulness_score"] == 0.92
        assert result["metadata"]["faithfulness"]["method"] == "deterministic_grounding"


class TestRetrievalNodeMerge:
    async def test_single_query_result_is_deduplicated(self) -> None:
        # Supervisor decomposition supplies a focused task. Retrieval therefore
        # invokes the RRF-fused retriever once and deduplicates by chunk id.
        from copilot.rag.nodes.retrieval import RetrievalNode

        node = RetrievalNode()
        calls: list[str] = []

        async def fake_aretrieve(query, top_k=20, *, accessible_document_ids=None):
            calls.append(query)
            return [
                {"id": "1", "score": 0.03, "content": "v1",
                 "source": "d1", "document_id": "d1",
                 "department_ids": [], "role_ids": [],
                 "title": "", "filename": ""},
                {"id": "1", "score": 0.03, "content": "v1 duplicate",
                 "source": "d1", "document_id": "d1",
                 "department_ids": [], "role_ids": [],
                 "title": "", "filename": ""},
                {"id": "2", "score": 0.02, "content": "v2",
                 "source": "d1", "document_id": "d1",
                 "department_ids": [], "role_ids": [],
                 "title": "", "filename": ""},
            ]

        fake_retriever = MagicMock()
        fake_retriever.aretrieve = fake_aretrieve

        with patch(
            "copilot.rag.nodes.retrieval.HybridLlamaRetriever",
            return_value=fake_retriever,
        ), patch(
            "copilot.rag.nodes.retrieval.rerank_documents",
            new=AsyncMock(side_effect=lambda q, docs, top_k=20: docs[:top_k]),
        ):
            result = await node(
                {
                    "question": "policy",
                    "user_id": "",
                }
            )

        merged = result["retrieved_docs"]
        ids = [d["id"] for d in merged]
        assert calls == ["policy"]
        assert len(ids) == len(set(ids)), f"duplicates: {ids}"
        assert set(ids) == {"1", "2"}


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


class TestBC015DocumentGradingPartial:
    """BC-015 fix #2: keep best-effort docs when retries exhausted."""

    @staticmethod
    def _grading_node(low_confidence: float) -> DocumentGradingNode:
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = (
            f'{{"relevance": 0.3, "coverage": 0.3, "confidence": {low_confidence}, "pass": false}}'
        )
        mock_llm.ainvoke = AsyncMock(return_value=mock_response)
        with patch.object(DocumentGradingNode, "__init__", lambda self: None):
            node = DocumentGradingNode()
            node.llm = mock_llm
            node._parse_json = MagicMock(
                return_value={"confidence": low_confidence, "pass": False}
            )
        return node

    async def test_partial_keeps_best_effort_docs_when_retries_exhausted(self, base_state: dict) -> None:
        # Grading fails (confidence 0.3 < 0.5 threshold), but retries are exhausted
        # and we did retrieve something -> keep docs as best-effort "partial".
        node = self._grading_node(low_confidence=0.3)
        base_state["metadata"]["verification_level"] = "full"
        base_state["retry_count"] = MAX_REWRITES  # retries exhausted
        base_state["retrieved_docs"] = [
            {"id": "1", "content": "病假流程内容", "score": 0.49, "source": "handbook"},
        ]
        with patch(
            "copilot.rag.nodes.document_grading._grading_threshold",
            return_value=0.5,
        ):
            result = await node(base_state)
        assert len(result["graded_docs"]) == 1  # docs kept, NOT cleared
        assert result["metadata"]["grading"]["status"] == "partial"

    async def test_fail_clears_docs_when_retries_remain(self, base_state: dict) -> None:
        # Grading fails, but retries remain -> clear graded_docs so routing
        # sends to query_rewrite for another attempt (not answer_generation).
        node = self._grading_node(low_confidence=0.3)
        base_state["metadata"]["verification_level"] = "full"
        base_state["retry_count"] = 0  # retries remain
        base_state["retrieved_docs"] = [
            {"id": "1", "content": "irrelevant", "score": 0.1, "source": "x"},
        ]
        result = await node(base_state)
        assert result["graded_docs"] == []  # cleared -> retry
        assert result["metadata"]["grading"]["status"] == "fail"

    async def test_no_docs_status(self, base_state: dict) -> None:
        node = self._grading_node(low_confidence=0.9)
        base_state["retrieved_docs"] = []  # nothing retrieved
        result = await node(base_state)
        assert result["graded_docs"] == []
        assert result["metadata"]["grading"]["status"] == "no_docs"


class TestBC015AnswerGenerationPrompt:
    """BC-015 fix #3: strengthened prompt + partial-coverage directive."""

    @staticmethod
    def _capture_node() -> tuple[AnswerGenerationNode, list]:
        """Build an AnswerGenerationNode whose llm.ainvoke records the SystemMessage."""
        captured: list = []

        async def fake_ainvoke(messages, **kwargs):  # noqa: ANN001
            captured.append(messages)
            mock_resp = MagicMock()
            mock_resp.content = "已覆盖：年假5天 [1]。未覆盖：能否与病假合并。"
            return mock_resp

        mock_llm = MagicMock()
        mock_llm.ainvoke = fake_ainvoke
        with patch.object(AnswerGenerationNode, "__init__", lambda self: None):
            node = AnswerGenerationNode()
            node.llm = mock_llm
        return node, captured

    @staticmethod
    def _partial_state(status: str) -> dict:
        return {
            "user_id": "u",
            "session_id": "s",
            "question": "年假和病假能一起请吗",
            "rewritten_question": "",
            "intent": "knowledge",
            "graded_docs": [
                {"id": "1", "content": "年假每年5天，按工龄递增。", "score": 0.5, "source": "handbook"},
            ],
            "answer": "",
            "faithfulness_score": 0.0,
            "retry_count": MAX_REWRITES,
            # Retrieval node now stashes the resolved ACL snapshot into
            # metadata; mirror that production state so the final Context
            # Guard in answer_generation is exercised as admin here.
            "metadata": {
                "grading": {"confidence": 0.3, "status": status},
                "acl_is_admin": True,
                "accessible_document_ids": None,
            },
        }

    async def test_partial_directive_appended_when_status_partial(self) -> None:
        node, captured = self._capture_node()
        await node(self._partial_state(status="partial"))
        system_prompt = captured[0][0].content  # SystemMessage(content=prompt)
        assert "本次检索仅部分覆盖" in system_prompt
        assert "未覆盖" in system_prompt

    async def test_no_partial_directive_when_status_pass(self) -> None:
        node, captured = self._capture_node()
        await node(self._partial_state(status="pass"))
        system_prompt = captured[0][0].content
        assert "本次检索仅部分覆盖" not in system_prompt  # directive only on partial

    async def test_base_prompt_forbids_fabrication(self) -> None:
        node, captured = self._capture_node()
        await node(self._partial_state(status="pass"))
        system_prompt = captured[0][0].content
        # Strengthened honesty rules present in every answer prompt
        assert "严禁编造" in system_prompt
        assert "[1] [2]" in system_prompt  # citation rule


class TestBC015FallbackPrompt:
    """BC-015 fix #1: deterministic fallback must not fabricate."""

    async def test_fallback_template_forbids_fabrication(self) -> None:
        from copilot.rag.nodes.fallback import FallbackNode

        result = await FallbackNode()(
            {"question": "电脑故障怎么处理", "metadata": {}}
        )

        assert "知识库当前未覆盖" in result["answer"]
        assert "不能基于常识推测或编造" in result["answer"]
        assert result["faithfulness_score"] == 0.0
