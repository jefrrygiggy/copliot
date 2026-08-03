"""Unit tests for the DashScope embedding backend.

Mock httpx so no live network call is made. Covers: request-body shape
(model/input/dimensions/encoding_format), OpenAI-style response parsing (sort
by index), sync+async paths, the Bearer auth header, and failure propagation.

Also covers the ``get_embedding_model`` provider dispatch and the cross-vector-
space fallback guard in ``aembed_documents`` (DashScope failure must NOT fall
back to the local BGE model - different vector space silently corrupts the index).
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from copilot.infrastructure.langchain import embeddings as emod
from copilot.infrastructure.langchain.embeddings import DashScopeEmbeddings


def _make_emb() -> DashScopeEmbeddings:
    return DashScopeEmbeddings(
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key="key-test-123",
        model="text-embedding-v4",
        dimensions=1024,
    )


class _FakeResp:
    def __init__(self, payload: dict) -> None:
        self._p = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._p


class _FakeAsyncClient(_FakeResp):
    """Async client that records the last post() call."""

    async def post(self, url: str, **kwargs: object) -> _FakeResp:
        self.url = url
        self.kwargs = kwargs
        return self


class _FakeSyncClient(_FakeResp):
    """Sync client that records the last post() call."""

    def post(self, url: str, **kwargs: object) -> _FakeResp:
        self.url = url
        self.kwargs = kwargs
        return self


class _RaisingAsyncClient:
    async def post(self, url: str, **kwargs: object) -> _FakeResp:
        raise RuntimeError("DashScope 503")


# OpenAI-compatible payload: entries deliberately out of order to verify the
# index-sort. Two embedding dims for readability (real backend returns 1024).
_OAI_PAYLOAD = {
    "data": [
        {"index": 1, "embedding": [0.5, 0.6]},
        {"index": 0, "embedding": [0.1, 0.2]},
    ],
    "model": "text-embedding-v4",
    "usage": {"prompt_tokens": 4, "total_tokens": 4},
}


class TestDashScopeRequestShape:
    @pytest.mark.asyncio
    async def test_aembed_documents_payload_and_parse(self) -> None:
        emb = _make_emb()
        fake = _FakeAsyncClient(_OAI_PAYLOAD)
        emb._client = fake  # type: ignore[assignment]

        out = await emb.aembed_documents(["alpha", "beta"])

        # Request shape.
        assert fake.url == "/embeddings"
        body = fake.kwargs["json"]
        assert body["model"] == "text-embedding-v4"
        assert body["input"] == ["alpha", "beta"]
        assert body["dimensions"] == 1024
        assert body["encoding_format"] == "float"
        # Auth header.
        assert fake.kwargs["headers"]["Authorization"] == "Bearer key-test-123"
        # Response parsed + sorted by index (index 0 first despite being 2nd in payload).
        assert out == [[0.1, 0.2], [0.5, 0.6]]

    @pytest.mark.asyncio
    async def test_aembed_query_single(self) -> None:
        emb = _make_emb()
        fake = _FakeAsyncClient({"data": [{"index": 0, "embedding": [0.7, 0.8]}]})
        emb._client = fake  # type: ignore[assignment]

        out = await emb.aembed_query("hello")

        assert fake.kwargs["json"]["input"] == ["hello"]
        assert out == [0.7, 0.8]

    def test_embed_documents_sync(self) -> None:
        emb = _make_emb()
        fake = _FakeSyncClient(_OAI_PAYLOAD)
        emb._sync_client = fake  # type: ignore[assignment]

        out = emb.embed_documents(["alpha", "beta"])

        assert fake.url == "/embeddings"
        assert fake.kwargs["json"]["input"] == ["alpha", "beta"]
        assert out == [[0.1, 0.2], [0.5, 0.6]]

    def test_embed_query_sync(self) -> None:
        emb = _make_emb()
        fake = _FakeSyncClient({"data": [{"index": 0, "embedding": [0.9, 1.0]}]})
        emb._sync_client = fake  # type: ignore[assignment]

        out = emb.embed_query("hi")

        assert fake.kwargs["json"]["input"] == ["hi"]
        assert out == [0.9, 1.0]


class _RecordingAsyncClient:
    """Async client that records every post() call and returns a per-batch vector.

    Each batch returns a deterministic embedding (index-based) so the caller can
    verify the inputs were split into <=10-sized batches and reassembled in order.
    """

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def post(self, url: str, **kwargs: object) -> _FakeResp:
        self.calls.append({"url": url, **kwargs})
        inputs = kwargs["json"]["input"]
        data = [{"index": i, "embedding": [float(i), float(i) + 0.1]} for i in range(len(inputs))]
        return _FakeResp({"data": data})


class _RecordingSyncClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def post(self, url: str, **kwargs: object) -> _FakeResp:
        self.calls.append({"url": url, **kwargs})
        inputs = kwargs["json"]["input"]
        data = [{"index": i, "embedding": [float(i), float(i) + 0.1]} for i in range(len(inputs))]
        return _FakeResp({"data": data})


class TestDashScopeBatchLimit:
    """DashScope rejects >10 inputs per request; aembed_documents must split + reassemble."""

    @pytest.mark.asyncio
    async def test_large_batch_split_into_chunks_of_ten(self) -> None:
        emb = _make_emb()
        rec = _RecordingAsyncClient()
        emb._client = rec  # type: ignore[assignment]
        texts = [f"chunk {i}" for i in range(25)]  # 3 batches: 10 + 10 + 5

        out = await emb.aembed_documents(texts)

        # 3 requests, each <= 10 inputs.
        assert len(rec.calls) == 3
        assert [len(c["json"]["input"]) for c in rec.calls] == [10, 10, 5]
        for c in rec.calls:
            assert c["url"] == "/embeddings"
            assert c["json"]["dimensions"] == 1024
        # All 25 reassembled in input order, each batch's own index restarted at 0.
        assert len(out) == 25
        assert out[0] == [0.0, 0.1]   # first of batch 1
        assert out[10] == [0.0, 0.1]  # first of batch 2 (index restarts)
        assert out[24] == [4.0, 4.1]  # last of batch 3 (index 4 in a 5-batch)

    def test_large_batch_split_sync(self) -> None:
        emb = _make_emb()
        rec = _RecordingSyncClient()
        emb._sync_client = rec  # type: ignore[assignment]

        out = emb.embed_documents([f"c{i}" for i in range(15)])

        assert [len(c["json"]["input"]) for c in rec.calls] == [10, 5]
        assert len(out) == 15


class TestDashScopeFailurePropagation:
    @pytest.mark.asyncio
    async def test_aembed_documents_failure_raises_to_caller(self) -> None:
        emb = _make_emb()
        emb._client = _RaisingAsyncClient()  # type: ignore[assignment]

        with pytest.raises(RuntimeError, match="DashScope 503"):
            await emb.aembed_documents(["x"])

    @pytest.mark.asyncio
    async def test_aembed_query_failure_returns_empty_vector(self) -> None:
        """The module-level aembed_query helper degrades to [] (ES-only, BC-011)."""
        emb = _make_emb()
        emb._client = _RaisingAsyncClient()  # type: ignore[assignment]
        with patch.object(emod, "settings") as s, patch.object(
            emod, "get_embedding_model", return_value=emb
        ):
            s.EMBEDDING_PROVIDER = "dashscope"
            out = await emod.aembed_query("anything")
        assert out == []


class TestGetEmbeddingModelDispatch:
    def test_dashscope_is_default(self) -> None:
        with patch.object(emod, "settings") as s:
            s.EMBEDDING_PROVIDER = "dashscope"
            s.DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
            s.DASHSCOPE_API_KEY = "k"
            s.DASHSCOPE_EMBEDDING_MODEL = "text-embedding-v4"
            s.DASHSCOPE_EMBEDDING_DIMENSIONS = 1024
            emod._dashscope_embeddings = None  # force fresh
            model = emod.get_embedding_model()
            assert isinstance(model, DashScopeEmbeddings)

    def test_bge_remote_when_service_url_set(self) -> None:
        with patch.object(emod, "settings") as s:
            s.EMBEDDING_PROVIDER = "bge"
            s.EMBEDDING_SERVICE_URL = "http://bge.local"
            emod._remote_embeddings = None
            model = emod.get_embedding_model()
            assert isinstance(model, emod.RemoteBGEEmbeddings)


class TestCrossVectorSpaceFallbackGuard:
    """aembed_documents must NOT fall back to the local BGE model under the
    dashscope provider (different vector space -> silent index corruption)."""

    @pytest.mark.asyncio
    async def test_dashscope_failure_returns_empty_not_bge(self) -> None:
        emb = _make_emb()
        emb._client = _RaisingAsyncClient()  # type: ignore[assignment]
        with patch.object(emod, "settings") as s, patch.object(
            emod, "get_embedding_model", return_value=emb
        ), patch.object(emod, "_get_local_model") as local_mock:
            s.EMBEDDING_PROVIDER = "dashscope"
            out = await emod.aembed_documents(["a", "b"])

        assert out == []
        local_mock.assert_not_called()  # the whole point: no BGE fallback

    @pytest.mark.asyncio
    async def test_bge_provider_still_falls_back_to_local(self) -> None:
        emb = _make_emb()
        emb._client = _RaisingAsyncClient()  # type: ignore[assignment]
        local_model = MagicMock()
        local_model.aembed_documents = AsyncMock(return_value=[[0.0], [0.0]])
        with patch.object(emod, "settings") as s, patch.object(
            emod, "get_embedding_model", return_value=emb
        ), patch.object(emod, "_get_local_model", return_value=local_model):
            s.EMBEDDING_PROVIDER = "bge"
            out = await emod.aembed_documents(["a", "b"])

        assert out == [[0.0], [0.0]]
