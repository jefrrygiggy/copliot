"""RAG ACL fail-closed tests (requirement 2, 5).

When the ACL / DB lookup raises, RetrievalNode must:
  * return zero retrieved docs (never widen access)
  * set a security_flag indicating fail-closed

The retrieval node is owned by subtask 2; these tests stub
``ACLService.build_filter`` to raise so the security invariant is locked in
regardless of backend availability.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

from copilot.rag.nodes.retrieval import RetrievalNode


def _state(question: str = "What is the policy?", user_id: str = "user-1") -> dict[str, Any]:
    return {
        "question": question,
        "rewritten_question": question,
        "user_id": user_id,
        "metadata": {},
    }


class TestRetrievalFailClosed:
    async def test_acl_build_raises_returns_empty_with_security_flag(self) -> None:
        node = RetrievalNode()
        with patch(
            "copilot.application.document.acl_service.ACLService.build_filter",
            new=AsyncMock(side_effect=RuntimeError("DB down")),
        ):
            result = await node(_state())
        assert result["retrieved_docs"] == []
        flag = result.get("metadata", {}).get("security_flag", "")
        assert flag, "fail-closed must set a security_flag"
        assert "fail_closed" in flag or "unavailable" in flag

    async def test_acl_build_raises_never_widens_access(self) -> None:
        """A failure must never leak documents (empty list, not the full corpus)."""
        node = RetrievalNode()
        with patch(
            "copilot.application.document.acl_service.ACLService.build_filter",
            new=AsyncMock(side_effect=RuntimeError("ACL unavailable")),
        ), patch(
            "copilot.infrastructure.llamaindex.retriever.HybridLlamaRetriever.aretrieve",
            new=AsyncMock(return_value=[{"id": "secret-doc", "text": "leaked"}]),
        ):
            result = await node(_state())
        # Even though the retriever would return a doc, fail-closed short
        # circuits before retrieval, so nothing is returned.
        assert result["retrieved_docs"] == []

    async def test_empty_question_returns_empty_without_acl(self) -> None:
        node = RetrievalNode()
        result = await node(_state(question=""))
        assert result["retrieved_docs"] == []

    async def test_non_admin_empty_acl_returns_empty(self) -> None:
        """A non-admin resolved to zero accessible docs gets zero results."""
        from copilot.application.document.acl_service import ACLFilter

        node = RetrievalNode()
        empty_filter = ACLFilter(
            user_id="user-1",
            department_id="dept",
            role_ids=["r1"],
            role_codes=["employee"],
            accessible_document_ids=[],  # access to nothing
            is_admin=False,
        )
        with patch(
            "copilot.application.document.acl_service.ACLService.build_filter",
            new=AsyncMock(return_value=empty_filter),
        ), patch(
            "copilot.infrastructure.llamaindex.retriever.HybridLlamaRetriever.aretrieve",
            new=AsyncMock(return_value=[]),
        ), patch(
            "copilot.infrastructure.langchain.reranker.rerank_documents",
            new=AsyncMock(side_effect=lambda q, docs, top_k=20: docs[:top_k]),
        ):
            result = await node(_state())
        assert result["retrieved_docs"] == []
