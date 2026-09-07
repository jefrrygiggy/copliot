"""Unit tests for the DashScope rerank backend (``qwen3-rerank``).

Covers: native rerank API request shape, the ``relevance_score`` -> ``score``
field mapping, ACL-field preservation through the rerank (same contract as the
BGE remote path), the Bearer auth header, out-of-range index dropping, and the
``rerank_documents`` dispatch on ``RERANK_PROVIDER=dashscope``.

Mock httpx so no live rerank model is called.
"""

from __future__ import annotations

from unittest.mock import patch

import httpx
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
    def __init__(self, results: list[dict]) -> None:
        self._results = results

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"output": {"results": self._results}}


class _FakeAsyncClient:
    """Stand-in for httpx.AsyncClient used in `async with`."""

    def __init__(self, results: list[dict], *args: object, **kwargs: object) -> None:
        self._results = results
        self.post_url: str | None = None
        self.post_kwargs: dict | None = None

    async def __aenter__(self) -> _FakeAsyncClient:
        return self

    async def __aexit__(self, *args: object) -> bool:
        return False

    async def post(self, url: str, **kwargs: object) -> _FakeResp:
        self.post_url = url
        self.post_kwargs = kwargs
        return _FakeResp(self._results)


class TestDashScopeRerankRequest:
    @pytest.mark.asyncio
    async def test_request_shape_and_auth_header(self) -> None:
        docs = [_doc(1, "d1", ["dept-1"]), _doc(2, "d2", ["dept-2"])]
        results = [{"index": 0, "relevance_score": 0.9}, {"index": 1, "relevance_score": 0.4}]

        captured: dict = {}

        def factory(*a, **kw):
            f = _FakeAsyncClient(results, *a, **kw)
            captured["fake"] = f
            return f

        with patch.object(rmod, "settings") as s, patch("httpx.AsyncClient", factory):
            s.DASHSCOPE_RERANK_BASE_URL = "https://dashscope.aliyuncs.com"
            s.DASHSCOPE_RERANK_MODEL = "qwen3-rerank"
            s.DASHSCOPE_API_KEY = "key-rerank-abc"
            await rmod._rerank_dashscope("衣服质量", docs, top_k=5)

        fake = captured["fake"]
        # Native rerank endpoint (NOT the OpenAI-compatible embeddings base).
        assert fake.post_url == "/api/v1/services/rerank/text-rerank/text-rerank"
        body = fake.post_kwargs["json"]
        assert body["model"] == "qwen3-rerank"
        assert body["input"]["query"] == "衣服质量"
        assert body["input"]["documents"] == ["content 1", "content 2"]
        assert body["parameters"]["return_documents"] is False
        assert body["parameters"]["top_n"] == 5
        # Auth header.
        assert fake.post_kwargs["headers"]["Authorization"] == "Bearer key-rerank-abc"

    @pytest.mark.asyncio
    async def test_preserves_acl_fields_and_maps_relevance_score(self) -> None:
        docs = [_doc(1, "d1", ["dept-1"]), _doc(2, "d2", ["dept-2"])]
        # Reranker reverses order: doc at index 1 first, higher relevance.
        results = [{"index": 1, "relevance_score": 0.99}, {"index": 0, "relevance_score": 0.45}]

        with patch.object(rmod, "settings") as s, patch(
            "httpx.AsyncClient", lambda *a, **kw: _FakeAsyncClient(results, *a, **kw)
        ):
            s.DASHSCOPE_RERANK_BASE_URL = "https://dashscope.aliyuncs.com"
            s.DASHSCOPE_RERANK_MODEL = "qwen3-rerank"
            s.DASHSCOPE_API_KEY = "k"
            out = await rmod._rerank_dashscope("query", docs, top_k=5)

        assert [d["id"] for d in out] == ["c2", "c1"]
        top = out[0]
        # relevance_score mapped onto the score field.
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
    async def test_out_of_range_index_is_dropped(self) -> None:
        docs = [_doc(1, "d1", ["dept-1"])]
        results = [{"index": 0, "relevance_score": 0.9}, {"index": 5, "relevance_score": 0.1}]

        with patch.object(rmod, "settings") as s, patch(
            "httpx.AsyncClient", lambda *a, **kw: _FakeAsyncClient(results, *a, **kw)
        ):
            s.DASHSCOPE_RERANK_BASE_URL = "https://dashscope.aliyuncs.com"
            s.DASHSCOPE_RERANK_MODEL = "qwen3-rerank"
            s.DASHSCOPE_API_KEY = "k"
            out = await rmod._rerank_dashscope("query", docs, top_k=5)

        assert len(out) == 1
        assert out[0]["document_id"] == "d1"


class _FlakyAsyncClient:
    """``post()`` raises ``httpx.ConnectError`` for the first N attempts.

    A fresh client instance is constructed per retry attempt, so the call
    counter lives in the shared ``state`` dict rather than on the instance.
    """

    def __init__(self, results: list[dict], state: dict, *args: object, **kwargs: object) -> None:
        self._results = results
        self._state = state

    async def __aenter__(self) -> _FlakyAsyncClient:
        return self

    async def __aexit__(self, *args: object) -> bool:
        return False

    async def post(self, url: str, **kwargs: object) -> _FakeResp:
        self._state["calls"] += 1
        if self._state["calls"] <= self._state["fail_times"]:
            raise httpx.ConnectError("[Errno 11001] getaddrinfo failed")
        return _FakeResp(self._results)


async def _no_sleep(_delay: float) -> None:
    return None


class TestDashScopeTransientRetry:
    """Bounded transport-level retry for transient DNS/connect failures."""

    @pytest.mark.asyncio
    async def test_transient_dns_error_is_retried_and_succeeds(self) -> None:
        docs = [_doc(1, "d1", ["dept-1"]), _doc(2, "d2", ["dept-2"])]
        results = [{"index": 0, "relevance_score": 0.9}, {"index": 1, "relevance_score": 0.4}]
        state = {"calls": 0, "fail_times": 1}  # fails once, succeeds on attempt 2

        with patch.object(rmod, "settings") as s, patch(
            "httpx.AsyncClient", lambda *a, **kw: _FlakyAsyncClient(results, state, *a, **kw)
        ), patch("asyncio.sleep", _no_sleep):
            s.DASHSCOPE_RERANK_BASE_URL = "https://dashscope.aliyuncs.com"
            s.DASHSCOPE_RERANK_MODEL = "qwen3-rerank"
            s.DASHSCOPE_API_KEY = "k"
            out = await rmod._rerank_dashscope("query", docs, top_k=5)

        assert state["calls"] == 2  # one failure + one retry, not a fallthrough
        assert [d["id"] for d in out] == ["c1", "c2"]
        assert out[0]["score"] == 0.9

    @pytest.mark.asyncio
    async def test_persistent_transport_error_raises_after_max_attempts(self) -> None:
        docs = [_doc(1, "d1", ["dept-1"])]
        state = {"calls": 0, "fail_times": 99}  # fails every attempt

        with patch.object(rmod, "settings") as s, patch(
            "httpx.AsyncClient", lambda *a, **kw: _FlakyAsyncClient([], state, *a, **kw)
        ), patch("asyncio.sleep", _no_sleep), pytest.raises(httpx.ConnectError):
            s.DASHSCOPE_RERANK_BASE_URL = "https://dashscope.aliyuncs.com"
            s.DASHSCOPE_RERANK_MODEL = "qwen3-rerank"
            s.DASHSCOPE_API_KEY = "k"
            await rmod._rerank_dashscope("query", docs, top_k=5)

        assert state["calls"] == 3  # bounded: 3 attempts max

    @pytest.mark.asyncio
    async def test_http_status_error_is_not_retried(self) -> None:
        docs = [_doc(1, "d1", ["dept-1"])]
        state = {"calls": 0, "fail_times": 0}
        request = httpx.Request("POST", "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank")

        class _StatusErrClient(_FlakyAsyncClient):
            async def post(self, url: str, **kwargs: object) -> _FakeResp:
                self._state["calls"] += 1
                raise httpx.HTTPStatusError(
                    "400 Bad Request", request=request, response=httpx.Response(400, request=request)
                )

        with patch.object(rmod, "settings") as s, patch(
            "httpx.AsyncClient", lambda *a, **kw: _StatusErrClient([], state, *a, **kw)
        ), pytest.raises(httpx.HTTPStatusError):
            s.DASHSCOPE_RERANK_BASE_URL = "https://dashscope.aliyuncs.com"
            s.DASHSCOPE_RERANK_MODEL = "qwen3-rerank"
            s.DASHSCOPE_API_KEY = "k"
            await rmod._rerank_dashscope("query", docs, top_k=5)

        assert state["calls"] == 1  # deterministic API error: fail fast


class TestRerankDispatch:
    @pytest.mark.asyncio
    async def test_dashscope_provider_routes_to_dashscope_backend(self) -> None:
        """RERANK_PROVIDER=dashscope -> _rerank_dashscope (not BGE, not local)."""
        docs = [_doc(1, "d1", ["dept-1"]), _doc(2, "d2", ["dept-2"])]

        called: dict = {}

        async def fake_dashscope(query, documents, top_k):
            called["dashscope"] = True
            return [{**documents[0], "score": 0.8}, {**documents[1], "score": 0.3}]

        with patch.object(rmod, "settings") as s, patch.object(
            rmod, "_rerank_dashscope", side_effect=fake_dashscope
        ):
            s.RERANK_PROVIDER = "dashscope"
            out = await rmod.rerank_documents("query", docs, top_k=5)

        assert called.get("dashscope") is True
        assert out[0]["score"] == 0.8
        assert out[0]["document_id"] == "d1"
        assert out[0]["rerank_backend"] == "dashscope"

    @pytest.mark.asyncio
    async def test_dashscope_failure_preserves_merge_order(self) -> None:
        """BC-010: any rerank failure returns documents[:top_k] in merge order
        with full field sets intact."""
        docs = [_doc(1, "d1", ["dept-1"]), _doc(2, "d2", ["dept-2"])]
        with patch.object(rmod, "settings") as s, patch(
            "httpx.AsyncClient", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom"))
        ), patch.object(rmod, "_rerank_local", side_effect=RuntimeError("local boom")):
            s.RERANK_PROVIDER = "dashscope"
            s.DASHSCOPE_RERANK_BASE_URL = "https://dashscope.aliyuncs.com"
            s.DASHSCOPE_RERANK_MODEL = "qwen3-rerank"
            s.DASHSCOPE_API_KEY = "k"
            out = await rmod.rerank_documents("query", docs, top_k=5)

        assert len(out) == 2
        # Merge order preserved, full field set intact (Stage-2 ACL check still works).
        assert out[0]["document_id"] == "d1"
        assert out[0]["department_ids"] == ["dept-1"]
        assert out[1]["document_id"] == "d2"
        assert {item["rerank_backend"] for item in out} == {"rrf_fallback"}
