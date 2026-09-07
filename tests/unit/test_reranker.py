"""Unit tests for the reranker's field-preservation contract.

The reranker only re-scores by content, but it MUST carry through the ACL +
provenance fields (``document_id``/``department_ids``/``role_ids``/``title``/
``filename``) so the Stage-2 zero-trust ``filter_by_acl`` post-check in
``rag/nodes/retrieval.py`` can re-verify access on the reranked list. Stripping
them makes ``compute_effective_permission`` see empty department/role lists and
fall back to ``chunk_no_restrictions`` -> ``can_access=True`` for every chunk,
neutering the second ACL gate.

Mocks the remote HTTP rerank service AND the local cross-encoder so no live
BGE reranker (1.3GB model) is ever loaded.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from copilot.infrastructure.langchain import reranker as rmod


def _doc(idx: int, doc_id: str, depts: list[str]) -> dict:
    return {
        "id": f"c{idx}",
        "content": f"content {idx}",
        "source": doc_id,
        "score": 0.01 * idx,
        "document_id": doc_id,
        "department_ids": depts,
        "role_ids": [f"role-{idx}"] if idx % 2 else [],
        "title": f"Title {idx}",
        "filename": f"file{idx}.pdf",
    }


class _FakeResp:
    def __init__(self, scores: list[dict]) -> None:
        self._scores = scores

    def raise_for_status(self) -> None:  # noqa: D401
        return None

    def json(self) -> dict:
        return {"scores": self._scores}


class _FakeAsyncClient:
    """Stand-in for httpx.AsyncClient that returns a fixed rerank payload."""

    def __init__(self, scores: list[dict], *args: object, **kwargs: object) -> None:
        self._scores = scores

    async def __aenter__(self) -> _FakeAsyncClient:
        return self

    async def __aexit__(self, *args: object) -> bool:
        return False

    async def post(self, *args: object, **kwargs: object) -> _FakeResp:
        return _FakeResp(self._scores)


class TestRerankFieldPreservation:
    """The remote rerank path must preserve all ACL + provenance fields."""

    @pytest.mark.asyncio
    async def test_remote_preserves_acl_fields_after_rerank(self) -> None:
        docs = [_doc(1, "d1", ["dept-1"]), _doc(2, "d2", ["dept-2"])]
        # Reranker reverses the order (doc at index 1 first, higher score).
        scores = [{"index": 1, "score": 0.99}, {"index": 0, "score": 0.45}]

        with patch.object(rmod, "settings"), patch.object(
            rmod.settings, "RERANK_SERVICE_URL", "http://rerank.local"
        ), patch("httpx.AsyncClient", lambda *a, **kw: _FakeAsyncClient(scores, *a, **kw)):
            out = await rmod._rerank_remote("query", docs, top_k=5)

        assert [d["id"] for d in out] == ["c2", "c1"]
        top = out[0]
        # Cross-encoder score replaces the retrieval score.
        assert top["score"] == 0.99
        # Every ACL + provenance field carried through from the original doc.
        assert top["document_id"] == "d2"
        assert top["department_ids"] == ["dept-2"]
        assert top["role_ids"] == []
        assert top["title"] == "Title 2"
        assert top["filename"] == "file2.pdf"
        assert top["source"] == "d2"
        assert top["content"] == "content 2"

    @pytest.mark.asyncio
    async def test_remote_out_of_range_index_is_dropped(self) -> None:
        docs = [_doc(1, "d1", ["dept-1"])]
        scores = [{"index": 0, "score": 0.9}, {"index": 5, "score": 0.1}]

        with patch.object(rmod, "settings"), patch.object(
            rmod.settings, "RERANK_SERVICE_URL", "http://rerank.local"
        ), patch("httpx.AsyncClient", lambda *a, **kw: _FakeAsyncClient(scores, *a, **kw)):
            out = await rmod._rerank_remote("query", docs, top_k=5)

        assert len(out) == 1
        assert out[0]["document_id"] == "d1"

    @pytest.mark.asyncio
    async def test_rerank_documents_failure_preserves_all_fields(self) -> None:
        """BC-010: rerank failure returns documents[:top_k] in merge order.

        The passthrough must keep full field sets (not just id/content) so the
        Stage-2 ACL check still has document_id/department_ids/role_ids to work
        with on the degraded path too.
        """
        docs = [_doc(1, "d1", ["dept-1"]), _doc(2, "d2", ["dept-2"])]
        # Configure a settings mock with a real RERANK_PROVIDER string so the
        # dispatch routes to the httpx-using _rerank_remote (provider=="bge" +
        # RERANK_SERVICE_URL set). A bare MagicMock for settings leaves
        # RERANK_PROVIDER as a non-string MagicMock -> dispatch falls through to
        # _rerank_local, which tries to load the 1.3GB cross-encoder model and
        # hangs. The httpx patch then makes _rerank_remote raise, exercising the
        # BC-010 passthrough.
        mock_settings = MagicMock()
        mock_settings.RERANK_PROVIDER = "bge"
        mock_settings.RERANK_SERVICE_URL = "http://rerank.local"
        with patch.object(rmod, "settings", mock_settings), patch(
            "httpx.AsyncClient", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom"))
        ), patch.object(rmod, "_rerank_local", side_effect=RuntimeError("local boom")):
            out = await rmod.rerank_documents("query", docs, top_k=5)

        assert len(out) == 2
        assert out[0]["document_id"] == "d1"
        assert out[0]["department_ids"] == ["dept-1"]
        assert out[1]["document_id"] == "d2"
        assert out[1]["department_ids"] == ["dept-2"]
        assert {item["rerank_backend"] for item in out} == {"rrf_fallback"}


class TestLocalCrossEncoderPath:
    """The local fallback scores via HuggingFaceCrossEncoder.score directly.

    langchain >= 1.0 dropped ``CrossEncoderReranker``; the local path now calls
    ``.score([(query, content), ...])`` itself. These mock the cross-encoder so
    the 1.3GB model is never loaded, and assert field preservation + sorting +
    async (off-loop) behavior.
    """

    @pytest.mark.asyncio
    async def test_local_preserves_acl_fields_and_sorts_by_score(self) -> None:
        docs = [_doc(1, "d1", ["dept-1"]), _doc(2, "d2", ["dept-2"])]
        # Cross-encoder reverses relevance: doc[1] (d2) scores higher.
        fake_ce = MagicMock()
        fake_ce.score.return_value = [0.12, 0.97]

        with patch.object(rmod, "get_local_cross_encoder", return_value=fake_ce):
            out = await rmod._rerank_local("query", docs, top_k=5)

        # score() called with (query, content) pairs, off the event loop.
        fake_ce.score.assert_called_once()
        pairs = fake_ce.score.call_args.args[0]
        assert pairs == [("query", "content 1"), ("query", "content 2")]

        # Sorted desc by cross-encoder score -> d2 first.
        assert [d["id"] for d in out] == ["c2", "c1"]
        assert out[0]["score"] == 0.97
        # All ACL + provenance fields carried through.
        assert out[0]["document_id"] == "d2"
        assert out[0]["department_ids"] == ["dept-2"]
        assert out[0]["role_ids"] == []
        assert out[0]["title"] == "Title 2"
        assert out[0]["filename"] == "file2.pdf"
        assert out[0]["source"] == "d2"
        assert out[0]["content"] == "content 2"

    @pytest.mark.asyncio
    async def test_local_respects_top_k(self) -> None:
        docs = [_doc(i, f"d{i}", [f"dept-{i}"]) for i in range(1, 5)]
        fake_ce = MagicMock()
        fake_ce.score.return_value = [0.1, 0.4, 0.9, 0.2]

        with patch.object(rmod, "get_local_cross_encoder", return_value=fake_ce):
            out = await rmod._rerank_local("query", docs, top_k=2)

        assert len(out) == 2
        # Highest scores (0.9 -> c3, 0.4 -> c2) kept, sorted desc.
        assert [d["id"] for d in out] == ["c3", "c2"]

    @pytest.mark.asyncio
    async def test_rerank_documents_uses_local_when_no_remote_url(self) -> None:
        """With RERANK_SERVICE_URL unset, rerank_documents dispatches to local."""
        docs = [_doc(1, "d1", ["dept-1"]), _doc(2, "d2", ["dept-2"])]
        fake_ce = MagicMock()
        fake_ce.score.return_value = [0.5, 0.8]

        with patch.object(rmod, "settings"), patch.object(
            rmod.settings, "RERANK_SERVICE_URL", ""
        ), patch.object(rmod, "get_local_cross_encoder", return_value=fake_ce):
            out = await rmod.rerank_documents("query", docs, top_k=5)

        assert [d["id"] for d in out] == ["c2", "c1"]
        assert out[0]["document_id"] == "d2"
        assert out[0]["department_ids"] == ["dept-2"]

    @pytest.mark.asyncio
    async def test_remote_failure_degrades_to_local_cross_encoder(self) -> None:
        docs = [_doc(1, "d1", ["dept-1"]), _doc(2, "d2", ["dept-2"])]
        mock_settings = MagicMock()
        mock_settings.RERANK_PROVIDER = "bge"
        mock_settings.RERANK_SERVICE_URL = "http://rerank.local"
        local_result = [{**docs[1], "score": 0.92}, {**docs[0], "score": 0.31}]

        with patch.object(rmod, "settings", mock_settings), patch.object(
            rmod, "_rerank_remote", side_effect=RuntimeError("remote down")
        ), patch.object(
            rmod, "_rerank_local", return_value=local_result
        ) as local:
            out = await rmod.rerank_documents("query", docs, top_k=5)

        local.assert_awaited_once_with("query", docs, 5)
        assert [item["id"] for item in out] == ["c2", "c1"]
        assert {item["rerank_backend"] for item in out} == {"bge_local_fallback"}

    @pytest.mark.asyncio
    async def test_local_runs_score_off_the_event_loop(self) -> None:
        """The blocking .score() call must run via asyncio.to_thread, not inline.

        We assert this by checking the call happens in a *different* thread than
        the running event loop's thread.
        """
        import threading

        main_thread = threading.get_ident()
        captured: dict[str, int] = {}

        def fake_score(_pairs):
            captured["thread"] = threading.get_ident()
            return [0.1, 0.2]

        fake_ce = MagicMock()
        fake_ce.score.side_effect = fake_score

        docs = [_doc(1, "d1", ["dept-1"]), _doc(2, "d2", ["dept-2"])]
        with patch.object(rmod, "get_local_cross_encoder", return_value=fake_ce):
            await rmod._rerank_local("query", docs, top_k=5)

        assert "thread" in captured, "score() was never called"
        assert captured["thread"] != main_thread, (
            "cross-encoder.score ran on the event-loop thread; it should run in a "
            "worker thread via asyncio.to_thread so it does not block the loop"
        )
