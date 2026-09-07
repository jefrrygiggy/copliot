"""Reranker - DashScope (default) / remote BGE / local cross-encoder / merge-order fallback.

``RERANK_PROVIDER`` selects the primary backend:

* ``dashscope`` (default) - DashScope native rerank API (``qwen3-rerank``).
* ``bge`` - remote BGE cross-encoder service when ``RERANK_SERVICE_URL`` is set,
  else the local ``HuggingFaceCrossEncoder`` (``bge-reranker-large``).

On any failure it ultimately preserves the caller's merge order (BC-010).

The local path used to wrap the cross-encoder in langchain's
``CrossEncoderReranker`` document-compressor, but that class was removed in
langchain >= 1.0 (``langchain.retrievers.document_compressors`` no longer
exists). We now call ``HuggingFaceCrossEncoder.score`` directly and sort
ourselves - same scoring model, no dependency on the dropped compressor.
"""

import asyncio
import time
from typing import Any, Protocol, cast

from copilot.config import settings
from copilot.infrastructure.monitoring.metrics import rerank_latency_seconds


class _CrossEncoder(Protocol):
    def score(self, text_pairs: list[tuple[str, str]]) -> Any: ...


_cross_encoder: _CrossEncoder | None = None


def get_local_cross_encoder() -> _CrossEncoder:
    """Lazy-load the local BGE cross-encoder model (fallback path only).

    Loads ``BAAI/bge-reranker-large`` (a ~1.3GB cross-encoder). Only
    constructed when the remote rerank service is unavailable, so the model is
    never resident on the hot (remote) path.
    """
    global _cross_encoder
    if _cross_encoder is None:
        from langchain_community.cross_encoders import HuggingFaceCrossEncoder

        _cross_encoder = cast(
            _CrossEncoder,
            HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-large"),
        )
    return _cross_encoder


def _score_sort(
    documents: list[dict[str, Any]], top_k: int
) -> list[dict[str, Any]]:
    return sorted(documents, key=lambda d: d.get("score", 0), reverse=True)[:top_k]


async def _rerank_remote(
    query: str, documents: list[dict[str, Any]], top_k: int
) -> list[dict[str, Any]]:
    import httpx

    base_url = (settings.RERANK_SERVICE_URL or "").rstrip("/")
    contents = [d.get("content", "") for d in documents]
    # trust_env=False: bypass system HTTP_PROXY (raw server IP, not proxied).
    async with httpx.AsyncClient(base_url=base_url, timeout=30.0, trust_env=False) as client:
        resp = await client.post("/rerank", json={"query": query, "documents": contents, "top_n": top_k})
        resp.raise_for_status()
        scored = resp.json()["scores"]
    # Carry the full original doc through, overriding only the score with the
    # cross-encoder score. This preserves id/content/source + all ACL fields.
    return [
        {**documents[item["index"]], "score": item["score"]}
        for item in scored
        if 0 <= item["index"] < len(documents)
    ]


async def _rerank_dashscope(
    query: str, documents: list[dict[str, Any]], top_k: int
) -> list[dict[str, Any]]:
    """Rerank via the DashScope native rerank API (e.g. ``qwen3-rerank``).

    OpenAI protocol has no rerank route, so this uses the DashScope
    ``/services/rerank/text-rerank/text-rerank`` endpoint rather than the
    OpenAI-compatible base used for embeddings. Same ACL-field preserve contract
    as the BGE remote path - only the score is overridden.

    Transient transport-level failures (DNS ``getaddrinfo`` flaps, connection
    resets) are retried up to 3 attempts with linear backoff before falling
    back. HTTP status errors (4xx/5xx) are NOT retried - they are deterministic
    API failures, not network noise. Backend attribution stays honest: if every
    attempt fails, ``rerank_documents`` marks the result ``rrf_fallback``.

    .. note:: The request/response shape is the documented DashScope rerank
       standard (shared by ``gte-rerank``). ``qwen3-rerank`` is expected to share
       it via a model-name swap; the first call verifies - a 400 means the path
       or body needs adjusting.
    """
    import asyncio

    import httpx

    contents = [d.get("content", "") for d in documents]
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        try:
            async with httpx.AsyncClient(
                base_url=settings.DASHSCOPE_RERANK_BASE_URL.rstrip("/"),
                timeout=30.0,
                trust_env=False,
            ) as client:
                resp = await client.post(
                    "/api/v1/services/rerank/text-rerank/text-rerank",
                    headers={
                        "Authorization": f"Bearer {settings.DASHSCOPE_API_KEY}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": settings.DASHSCOPE_RERANK_MODEL,
                        "input": {"query": query, "documents": contents},
                        "parameters": {"return_documents": False, "top_n": top_k},
                    },
                )
                resp.raise_for_status()
                results = resp.json()["output"]["results"]
            break
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            # TransportError covers DNS/connect/read timeouts - retryable.
            # HTTPStatusError from raise_for_status is re-raised only on the
            # final attempt; a 4xx would fail identically on retry.
            if isinstance(exc, httpx.HTTPStatusError) or attempt == max_attempts:
                raise
            await asyncio.sleep(1.0 * attempt)
    # ``relevance_score`` is DashScope's field name (BGE uses ``score``).
    return [
        {**documents[item["index"]], "score": item["relevance_score"]}
        for item in results
        if 0 <= item["index"] < len(documents)
    ]


def _cross_encoder_score_sync(
    cross_encoder: _CrossEncoder,
    pairs: list[tuple[str, str]],
) -> list[float]:
    """Run the (blocking) cross-encoder scorer - meant for asyncio.to_thread."""
    return [float(value) for value in cross_encoder.score(pairs)]


async def _rerank_local(
    query: str, documents: list[dict[str, Any]], top_k: int
) -> list[dict[str, Any]]:
    """Rerank with the local BGE cross-encoder, preserving all ACL fields.

    ``HuggingFaceCrossEncoder.score`` is synchronous and CPU-bound (and its
    first call lazy-loads the model), so the whole thing runs in a worker
    thread via ``asyncio.to_thread`` to avoid blocking the event loop.
    """
    cross_encoder = get_local_cross_encoder()
    pairs = [(query, d.get("content", "")) for d in documents]
    # Load + infer off the event loop. (Both model load and inference block.)
    scores = await asyncio.to_thread(_cross_encoder_score_sync, cross_encoder, pairs)

    # Attach the cross-encoder score to each original doc (full field set
    # carried through - same preserve contract as the remote path), then sort.
    scored = [
        {**doc, "score": float(score)}
        for doc, score in zip(documents, scores, strict=False)
    ]
    scored.sort(key=lambda d: d.get("score", 0.0), reverse=True)
    return scored[:top_k]


async def rerank_documents(
    query: str,
    documents: list[dict[str, Any]],
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Rerank documents, dispatching by ``RERANK_PROVIDER``.

    Each document should be a dict with at least a "content" field.
    Provider order: ``dashscope`` (qwen3-rerank) -> ``bge`` (remote, then local
    cross-encoder) -> on any failure, preserve the caller's merge order (BC-010).
    """
    if not documents:
        return []

    import logging

    log = logging.getLogger(__name__)
    start_time = time.monotonic()
    provider = settings.RERANK_PROVIDER

    remote_failed = False

    # Level 1: configured remote reranker.
    if provider == "dashscope" or (
        provider == "bge" and settings.RERANK_SERVICE_URL
    ):
        try:
            if provider == "dashscope":
                result = await _rerank_dashscope(query, documents, top_k)
            else:
                result = await _rerank_remote(query, documents, top_k)
            rerank_latency_seconds.observe(time.monotonic() - start_time)
            backend = "dashscope" if provider == "dashscope" else "bge_remote"
            return [{**document, "rerank_backend": backend} for document in result]
        except Exception as exc:
            remote_failed = True
            log.warning("Remote reranker failed; degrading to local CrossEncoder: %s", exc)

    # Level 2: local BGE CrossEncoder. It runs off the event loop inside
    # _rerank_local and is attempted even when the remote provider is down.
    try:
        result = await _rerank_local(query, documents, top_k)
        rerank_latency_seconds.observe(time.monotonic() - start_time)
        backend = "bge_local_fallback" if remote_failed else "bge_local"
        return [{**document, "rerank_backend": backend} for document in result]
    except Exception as exc:
        # Level 3: preserve the RRF order. Never sort by raw cosine/BM25 scores:
        # those score spaces are not comparable.
        log.warning(
            "Local reranker failed; preserving RRF merge order: %s",
            exc,
        )
        rerank_latency_seconds.observe(time.monotonic() - start_time)
        return [
            {**document, "rerank_backend": "rrf_fallback"}
            for document in documents[:top_k]
        ]
