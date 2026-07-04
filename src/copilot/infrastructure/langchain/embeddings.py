"""BGE embedding — remote HTTP service first, local model as fallback.

When ``settings.EMBEDDING_SERVICE_URL`` is set, embeddings are computed by a
remote model service (e.g. deployed on a server) over HTTP. This keeps the
heavy ~2GB model out of the backend process. When the URL is empty or the
remote call fails, it falls back to loading the model locally via
``HuggingFaceEmbeddings``.
"""

from __future__ import annotations

import asyncio
import logging

from langchain_core.embeddings import Embeddings

from copilot.config import settings

logger = logging.getLogger(__name__)

_embedding_model = None
_remote_embeddings: "RemoteBGEEmbeddings | None" = None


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
    """Return the active embedding backend.

    Prefers the remote HTTP service when ``EMBEDDING_SERVICE_URL`` is set;
    otherwise loads the local BGE model.
    """
    global _remote_embeddings
    remote_url = settings.EMBEDDING_SERVICE_URL
    if remote_url:
        if _remote_embeddings is None:
            _remote_embeddings = RemoteBGEEmbeddings(remote_url)
        return _remote_embeddings
    return _get_local_model()


async def aembed_query(text: str) -> list[float]:
    """Generate embedding for a query (async)."""
    model = get_embedding_model()
    try:
        return await model.aembed_query(text)
    except Exception:
        # Remote failure: fall back to local model.
        logger.warning("remote embedding failed, falling back to local model", exc_info=True)
        return await _get_local_model().aembed_query(text)


async def aembed_documents(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for documents (async)."""
    model = get_embedding_model()
    try:
        return await model.aembed_documents(texts)
    except Exception:
        logger.warning("remote embedding failed, falling back to local model", exc_info=True)
        return await _get_local_model().aembed_documents(texts)
