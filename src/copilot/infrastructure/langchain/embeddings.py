"""Embedding backend - DashScope (default) or self-hosted BGE, pluggable via settings.

``EMBEDDING_PROVIDER`` selects the backend:

* ``dashscope`` (default) - Alibaba DashScope ``text-embedding-v4`` over the
  OpenAI-compatible endpoint. Keeps the heavy models out of the backend process
  and does not depend on the self-hosted BGE server.
* ``bge`` - ``RemoteBGEEmbeddings`` when ``EMBEDDING_SERVICE_URL`` is set, else
  the local ``HuggingFaceEmbeddings`` model.

**Fallback policy:** ``aembed_documents`` previously fell back to the local BGE
model on remote failure. A remote failure under the ``dashscope`` provider must
NOT cross-fall-back to BGE - the two are different vector spaces, so mixing them
silently corrupts the index. Only the ``bge`` provider may use the local model
as a fallback. ``aembed_query`` returns an empty vector on failure (retrieval
degrades to ES-only, BC-011) regardless of provider.
"""

from __future__ import annotations

import logging

from langchain_core.embeddings import Embeddings

from copilot.config import settings

logger = logging.getLogger(__name__)

_embedding_model = None
_remote_embeddings: RemoteBGEEmbeddings | None = None
_dashscope_embeddings: DashScopeEmbeddings | None = None


class DashScopeEmbeddings(Embeddings):
    """LangChain ``Embeddings`` backed by the DashScope OpenAI-compatible endpoint.

    Mirrors ``RemoteBGEEmbeddings``'s dual sync/async client shape so it drops
    into the same call sites. ``dimensions`` is passed through so the output dim
    matches the Milvus collection (no schema change).
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        dimensions: int,
        timeout: float = 30.0,
    ) -> None:
        import httpx

        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.dimensions = dimensions
        self.timeout = timeout
        # trust_env=False: bypass system HTTP_PROXY so requests reach DashScope
        # directly (consistent with the BGE client).
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=timeout, trust_env=False)
        self._sync_client = httpx.Client(base_url=self.base_url, timeout=timeout, trust_env=False)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    # DashScope text-embedding-v4 rejects batches larger than 10 inputs
    # ("batch size is invalid, it should not be larger than 10"). Chunk any
    # request that exceeds it so a doc with >10 chunks still embeds in one call.
    _BATCH_LIMIT = 10

    def _payload(self, texts: list[str]) -> dict[str, object]:
        return {
            "model": self.model,
            "input": texts,
            "dimensions": self.dimensions,
            "encoding_format": "float",
        }

    @staticmethod
    def _parse(data: list[dict]) -> list[list[float]]:
        # OpenAI-compatible responses may arrive out of order; sort by index.
        data = sorted(data, key=lambda item: item["index"])
        return [item["embedding"] for item in data]

    @staticmethod
    def _chunks(texts: list[str], size: int) -> list[list[str]]:
        return [texts[i : i + size] for i in range(0, len(texts), size)]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for batch in self._chunks(texts, self._BATCH_LIMIT):
            resp = self._sync_client.post("/embeddings", headers=self._headers(), json=self._payload(batch))
            resp.raise_for_status()
            out.extend(self._parse(resp.json()["data"]))
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(list(texts))

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for batch in self._chunks(list(texts), self._BATCH_LIMIT):
            resp = await self._client.post(
                "/embeddings", headers=self._headers(), json=self._payload(batch)
            )
            resp.raise_for_status()
            out.extend(self._parse(resp.json()["data"]))
        return out

    async def aembed_query(self, text: str) -> list[float]:
        resp = await self._client.post("/embeddings", headers=self._headers(), json=self._payload([text]))
        resp.raise_for_status()
        return self._parse(resp.json()["data"])[0]


class RemoteBGEEmbeddings(Embeddings):
    """LangChain ``Embeddings`` backed by a remote BGE HTTP service."""

    def __init__(self, base_url: str, timeout: float = 30.0) -> None:
        import httpx

        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        # trust_env=False: bypass system HTTP_PROXY so requests reach the model
        # server directly (the server is a raw IP, not routable via corp proxy).
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=timeout, trust_env=False)
        self._sync_client = httpx.Client(base_url=self.base_url, timeout=timeout, trust_env=False)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        # Synchronous path (used by LlamaIndex LangchainEmbedding).
        resp = self._sync_client.post("/embed", json={"inputs": texts})
        resp.raise_for_status()
        return resp.json()["embeddings"]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(list(texts))

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        resp = await self._client.post("/embed", json={"inputs": list(texts)})
        resp.raise_for_status()
        return resp.json()["embeddings"]

    async def aembed_query(self, text: str) -> list[float]:
        resp = await self._client.post("/embed", json={"inputs": [text]})
        resp.raise_for_status()
        return resp.json()["embeddings"][0]


def _get_local_model():
    global _embedding_model
    if _embedding_model is None:
        from langchain_community.embeddings import HuggingFaceEmbeddings

        _embedding_model = HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embedding_model


def get_embedding_model() -> Embeddings:
    """Return the active embedding backend, selected by ``EMBEDDING_PROVIDER``.

    * ``dashscope`` (default) -> ``DashScopeEmbeddings`` over the OpenAI-compatible
      endpoint.
    * ``bge`` -> ``RemoteBGEEmbeddings`` when ``EMBEDDING_SERVICE_URL`` is set, else
      the local ``HuggingFaceEmbeddings`` model.
    """
    global _remote_embeddings, _dashscope_embeddings
    provider = settings.EMBEDDING_PROVIDER
    if provider == "dashscope":
        if _dashscope_embeddings is None:
            _dashscope_embeddings = DashScopeEmbeddings(
                base_url=settings.DASHSCOPE_BASE_URL,
                api_key=settings.DASHSCOPE_API_KEY,
                model=settings.DASHSCOPE_EMBEDDING_MODEL,
                dimensions=settings.DASHSCOPE_EMBEDDING_DIMENSIONS,
            )
        return _dashscope_embeddings
    if provider == "bge":
        remote_url = settings.EMBEDDING_SERVICE_URL
        if remote_url:
            if _remote_embeddings is None:
                _remote_embeddings = RemoteBGEEmbeddings(remote_url)
            return _remote_embeddings
        return _get_local_model()
    # local / unknown -> BGE local model (same as the legacy no-URL path).
    return _get_local_model()


async def aembed_query(text: str) -> list[float]:
    """Generate embedding for a query (async).

    On remote failure returns an empty vector instead of falling back to the
    local model. Query-time local fallback loads a ~2GB CPU model and runs
    inference per call -- far too slow for RAG latency, and under BGE 502
    spikes it stalled every affected query for 30-70s. The retrieval node
    already degrades to ES-only when the query vector is empty (BC-011), which
    is the right tradeoff at query time. Document indexing still uses the local
    fallback via ``aembed_documents`` (BGE provider only) to keep the index
    complete.
    """
    model = get_embedding_model()
    try:
        return await model.aembed_query(text)
    except Exception:
        logger.warning(
            "remote embedding failed; returning empty vector (retrieval degrades to ES-only)",
            exc_info=True,
        )
        return []


async def aembed_documents(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for documents (async).

    Falls back to the local BGE model **only under the ``bge`` provider**. Under
    ``dashscope`` a failure returns ``[]`` so the caller skips those chunks -
    crossing vector spaces (DashScope query vec vs BGE doc vec, or vice versa)
    would silently corrupt retrieval, and re-running the reindex is cheap.
    """
    model = get_embedding_model()
    try:
        return await model.aembed_documents(texts)
    except Exception:
        if settings.EMBEDDING_PROVIDER == "bge":
            logger.warning("remote embedding failed, falling back to local model", exc_info=True)
            return await _get_local_model().aembed_documents(texts)
        logger.warning("dashscope embedding failed; returning [] (caller skips these chunks)", exc_info=True)
        return []
