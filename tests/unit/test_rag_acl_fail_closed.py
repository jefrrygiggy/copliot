"""Regression tests for fail-closed retrieval ACL (phase 1, subtask 2, req 5).

Covers:
* DB/ACL lookup failure in the retrieval node returns an empty result set
  (no docs leaked) instead of failing open.
* Final source-level ACL Context Guard in answer_generation drops cited docs
  the principal must not see, and fails closed when the snapshot is missing.
* Admins pass through unchanged.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

from copilot.rag.nodes.answer_generation import AnswerGenerationNode
from copilot.rag.nodes.retrieval import RetrievalNode


def _admin_acl_filter():
    """An ACLFilter that represents an admin (no document-level restriction)."""
    from copilot.application.document.acl_service import ACLFilter

    return ACLFilter(
        user_id="admin1",
        department_id="dept-a",
        role_ids=["r-admin"],
        role_codes=["ADMIN"],
        accessible_document_ids=[],
        is_admin=True,
    )


def _user_acl_filter(accessible: list[str]):
    from copilot.application.document.acl_service import ACLFilter

    return ACLFilter(
        user_id="user1",
        department_id="dept-b",
        role_ids=["r-staff"],
        role_codes=["STAFF"],
        accessible_document_ids=list(accessible),
        is_admin=False,
    )


class TestRetrievalFailsClosedOnAclError:
    async def test_acl_db_failure_returns_no_docs_and_fail_closed_flag(self) -> None:
        node = RetrievalNode()

        async def _boom_build_filter(_user_id):  # noqa: ANN001
            raise RuntimeError("DB down")

        fake_acl_service = MagicMock()
        fake_acl_service.build_filter = _boom_build_filter

        with patch(
            "copilot.application.document.acl_service.ACLService",
            return_value=fake_acl_service,
        ), patch(
            "copilot.rag.nodes.retrieval.HybridLlamaRetriever"
        ) as retriever_cls:
            # The retriever must never be called when ACL resolution failed.
            retriever_cls.return_value.aretrieve = AsyncMock(
                side_effect=AssertionError("retriever must not run on ACL failure")
            )
            result = await node(
                {
                    "question": "报销流程",
                    "user_id": "user1",
                    "metadata": {},
                }
            )

        assert result["retrieved_docs"] == []
        assert result["accessible_document_ids"] == []
        assert (
            result["metadata"]["security_flag"] == "acl_unavailable_fail_closed"
        )


class TestRetrievalStashesAclSnapshot:
    async def test_non_admin_snapshot_stashed_in_metadata(self) -> None:
        node = RetrievalNode()

        async def fake_aretrieve(query, top_k=20, *, accessible_document_ids=None):
            # accessible_document_ids must be the resolved list (not None).
            assert accessible_document_ids == ["d1", "d2"]
            return []

        fake_retriever = MagicMock()
        fake_retriever.aretrieve = fake_aretrieve

        fake_acl_service = MagicMock()
        fake_acl_service.build_filter = AsyncMock(
            return_value=_user_acl_filter(accessible=["d1", "d2"])
        )

        with patch(
            "copilot.rag.nodes.retrieval.HybridLlamaRetriever",
            return_value=fake_retriever,
        ), patch(
            "copilot.application.document.acl_service.ACLService",
            return_value=fake_acl_service,
        ):
            result = await node(
                {
                    "question": "policy",
                    "user_id": "user1",
                    "metadata": {},
                }
            )

        meta = result["metadata"]
        assert meta["acl_is_admin"] is False
        assert meta["accessible_document_ids"] == ["d1", "d2"]
        assert meta["acl_department_id"] == "dept-b"
        assert meta["acl_role_ids"] == ["r-staff"]
        assert result["accessible_document_ids"] == ["d1", "d2"]


class TestAnswerGenerationStage3Acl:
    @staticmethod
    def _node_no_llm() -> AnswerGenerationNode:
        with patch.object(AnswerGenerationNode, "__init__", lambda self: None):
            node = AnswerGenerationNode()
            node.llm = MagicMock()
            node.llm.ainvoke = AsyncMock(
                return_value=MagicMock(content="回答 [1]")
            )
        return node

    async def test_admin_snapshot_passes_docs_through(self) -> None:
        node = self._node_no_llm()
        docs = [
            {"id": "1", "content": "c", "score": 0.9, "source": "d1"},
        ]
        result = await node(
            {
                "user_id": "admin1",
                "question": "q",
                "graded_docs": docs,
                "metadata": {
                    "acl_is_admin": True,
                    "accessible_document_ids": None,
                },
            }
        )
        assert "回答" in result["answer"]
        node.llm.ainvoke.assert_awaited()

    async def test_missing_snapshot_for_user_fails_closed(self) -> None:
        node = self._node_no_llm()
        docs = [
            {"id": "1", "content": "secret", "score": 0.9, "source": "d1"},
        ]
        result = await node(
            {
                "user_id": "user1",
                "question": "q",
                "graded_docs": docs,
                "metadata": {},  # no ACL snapshot
            }
        )
        assert result["answer"] == "抱歉，未找到相关文档。"
        node.llm.ainvoke.assert_not_awaited()

    async def test_unauthorized_cited_doc_dropped_before_llm(self) -> None:
        node = self._node_no_llm()
        # Doc restricted to dept-a / role r-foo, but the user is in dept-b
        # with role r-staff and an accessible set that does not include d1.
        docs = [
            {
                "id": "1",
                "content": "secret",
                "score": 0.9,
                "source": "d1",
                "document_id": "d1",
                "department_ids": ["dept-a"],
                "role_ids": ["r-foo"],
            }
        ]
        result = await node(
            {
                "user_id": "user1",
                "question": "q",
                "graded_docs": docs,
                "metadata": {
                    "acl_is_admin": False,
                    "accessible_document_ids": [],  # user has access to nothing
                    "acl_department_id": "dept-b",
                    "acl_role_ids": ["r-staff"],
                },
            }
        )
        assert result["answer"] == "抱歉，未找到相关文档。"
        node.llm.ainvoke.assert_not_awaited()

    async def test_public_chunk_with_empty_access_set_is_allowed(self) -> None:
        # A chunk with no dept/role restrictions is public; even an empty
        # accessible set must not block it (matches filter_by_acl semantics).
        node = self._node_no_llm()
        docs = [
            {
                "id": "1",
                "content": "public doc",
                "score": 0.9,
                "source": "d1",
                "document_id": "d1",
                "department_ids": [],
                "role_ids": [],
            }
        ]
        result = await node(
            {
                "user_id": "user1",
                "question": "q",
                "graded_docs": docs,
                "metadata": {
                    "acl_is_admin": False,
                    "accessible_document_ids": [],
                    "acl_department_id": "dept-b",
                    "acl_role_ids": ["r-staff"],
                },
            }
        )
        assert "public doc" in result["answer"] or result["answer"] == "回答 [1]"
        node.llm.ainvoke.assert_awaited()

    async def test_stage3_acl_exception_fails_closed(self) -> None:
        # If the final ACL computation raises, the node must fail closed
        # (no docs reach the LLM) rather than proceed with untrusted docs.
        import copilot.rag.nodes.answer_generation as ag_mod

        def _boom_filter(*args, **kwargs):  # noqa: ANN001, ANN002, ANN003
            raise RuntimeError("Context Guard ACL compute failed")

        node = self._node_no_llm()
        with patch.object(ag_mod, "filter_by_acl", side_effect=_boom_filter):
            result = await node(
                {
                    "user_id": "user1",
                    "question": "q",
                    "graded_docs": [
                        {
                            "id": "1",
                            "content": "secret",
                            "score": 0.9,
                            "source": "d1",
                            "document_id": "d1",
                            "department_ids": ["dept-a"],
                            "role_ids": ["r-foo"],
                        }
                    ],
                    "metadata": {
                        "acl_is_admin": False,
                        "accessible_document_ids": ["d1"],
                        "acl_department_id": "dept-b",
                        "acl_role_ids": ["r-staff"],
                    },
                }
            )
        assert result["answer"] == "抱歉，未找到相关文档。"
        node.llm.ainvoke.assert_not_awaited()

    async def test_authorized_cited_doc_reaches_llm(self) -> None:
        # Doc in the accessible set with no dept/role restriction is allowed
        # through to the LLM (happy path preserved).
        node = self._node_no_llm()
        docs = [
            {
                "id": "1",
                "content": "public doc",
                "score": 0.9,
                "source": "d1",
                "document_id": "d1",
                "department_ids": [],
                "role_ids": [],
            }
        ]
        result = await node(
            {
                "user_id": "user1",
                "question": "q",
                "graded_docs": docs,
                "metadata": {
                    "acl_is_admin": False,
                    "accessible_document_ids": ["d1"],
                    "acl_department_id": "dept-b",
                    "acl_role_ids": ["r-staff"],
                },
            }
        )
        node.llm.ainvoke.assert_awaited()
        assert result["answer"] == "回答 [1]"

    async def test_anonymous_request_skips_final_check(self) -> None:
        # No user_id -> no ACL snapshot needed; docs flow through (gated
        # upstream by the auth boundary). LLM is invoked.
        node = self._node_no_llm()
        docs = [
            {"id": "1", "content": "c", "score": 0.9, "source": "d1"},
        ]
        result = await node(
            {
                "user_id": "",
                "question": "q",
                "graded_docs": docs,
                "metadata": {},
            }
        )
        node.llm.ainvoke.assert_awaited()
        assert result["answer"] == "回答 [1]"
