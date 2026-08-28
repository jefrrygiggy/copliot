"""Health check endpoint with component-level probing."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any
from urllib.parse import urlparse

from fastapi import APIRouter
from fastapi.responses import JSONResponse

router = APIRouter()
logger = logging.getLogger(__name__)


async def _check_tcp(host: str, port: int, *, timeout: float = 1.0) -> None:
    """Fail fast before invoking a synchronous SDK health probe.

    Cancelling ``asyncio.to_thread`` cannot stop a blocking socket connect.
    This native-async preflight avoids creating such a thread while a service
    is unavailable (the common case in unit/integration test environments).
    """
    normalized_host = "127.0.0.1" if host == "localhost" else host
    _reader, writer = await asyncio.wait_for(
        asyncio.open_connection(normalized_host, port),
        timeout=timeout,
    )
    writer.close()
    await writer.wait_closed()


async def _check_http_health(
    host: str,
    port: int,
    path: str,
    *,
    secure: bool,
    timeout: float = 2.0,
) -> int:
    """Issue a tiny HTTP health request using asyncio-only networking."""
    normalized_host = "127.0.0.1" if host == "localhost" else host
    connect = asyncio.open_connection(
        normalized_host,
        port,
        ssl=secure,
        server_hostname=host if secure else None,
    )
    reader, writer = await asyncio.wait_for(connect, timeout=timeout)
    try:
        request = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Connection: close\r\n\r\n"
        )
        writer.write(request.encode("ascii"))
        await asyncio.wait_for(writer.drain(), timeout=timeout)
        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        parts = status_line.decode("ascii", errors="replace").split()
        if len(parts) < 2 or not parts[1].isdigit():
            raise RuntimeError("invalid dependency health response")
        return int(parts[1])
    finally:
        writer.close()
        await writer.wait_closed()


def _probe_failure(component: str, exc: Exception) -> dict[str, str]:
    """Log diagnostic detail internally without leaking topology publicly."""
    logger.warning("%s health probe failed: %s", component, exc, exc_info=True)
    return {"status": "unreachable", "error": "dependency probe failed"}


async def _check_mysql() -> dict[str, Any]:
    """Probe MySQL with SELECT 1."""
    try:
        from sqlalchemy import text

        from copilot.infrastructure.database.connection import async_session_factory

        start = time.monotonic()
        async with async_session_factory() as session:
            await session.execute(text("SELECT 1"))
        latency = round((time.monotonic() - start) * 1000, 1)
        return {"status": "ok", "latency_ms": latency}
    except Exception as e:
        return _probe_failure("mysql", e)


async def _check_redis() -> dict[str, Any]:
    """Probe Redis with PING."""
    try:
        from copilot.infrastructure.redis.client import redis_client

        start = time.monotonic()
        await redis_client.client.ping()
        latency = round((time.monotonic() - start) * 1000, 1)
        return {"status": "ok", "latency_ms": latency}
    except Exception as e:
        return _probe_failure("redis", e)


async def _check_milvus() -> dict[str, Any]:
    """Probe the configured Milvus gRPC endpoint without blocking the loop."""
    try:
        from copilot.config import settings

        start = time.monotonic()
        await _check_tcp(settings.MILVUS_HOST, settings.MILVUS_PORT)
        latency = round((time.monotonic() - start) * 1000, 1)
        return {
            "status": "ok",
            "latency_ms": latency,
            "probe": "grpc_endpoint",
            "collection": settings.MILVUS_COLLECTION,
        }
    except Exception as e:
        return _probe_failure("milvus", e)


async def _check_rabbitmq() -> dict[str, Any]:
    """Probe RabbitMQ without mutating the publisher connection lifecycle."""
    try:
        from copilot.config import settings
        from copilot.infrastructure.rabbitmq.publisher import rabbitmq_publisher

        start = time.monotonic()
        conn = rabbitmq_publisher._connection
        probe = "publisher_connection"
        if not conn or conn.is_closed:
            endpoint = urlparse(settings.RABBITMQ_URL)
            if not endpoint.hostname:
                return {"status": "misconfigured", "error": "invalid endpoint"}
            await _check_tcp(endpoint.hostname, endpoint.port or 5672)
            probe = "amqp_endpoint"
        latency = round((time.monotonic() - start) * 1000, 1)
        return {"status": "ok", "latency_ms": latency, "probe": probe}
    except Exception as e:
        return _probe_failure("rabbitmq", e)


async def _check_minio() -> dict[str, Any]:
    """Probe MinIO's native readiness endpoint with bounded async I/O."""
    try:
        from copilot.config import settings

        start = time.monotonic()
        parsed = urlparse(f"//{settings.MINIO_ENDPOINT}")
        if not parsed.hostname or not parsed.port:
            return {"status": "misconfigured", "error": "invalid endpoint"}
        status_code = await _check_http_health(
            parsed.hostname,
            parsed.port,
            "/minio/health/ready",
            secure=settings.MINIO_SECURE,
        )
        latency = round((time.monotonic() - start) * 1000, 1)
        if status_code != 200:
            return {"status": "unreachable", "error": "service is not ready"}
        return {
            "status": "ok",
            "latency_ms": latency,
            "probe": "server_readiness",
            "bucket": settings.MINIO_BUCKET,
        }
    except Exception as e:
        return _probe_failure("minio", e)


async def _check_llm() -> dict[str, Any]:
    """Validate provider credentials/model wiring without paid generation."""
    try:
        from copilot.config import settings
        from copilot.infrastructure.langchain.llm import get_chat_llm

        provider = (settings.LLM_PROVIDER or "").lower()
        api_key = settings.ANTHROPIC_API_KEY if provider == "anthropic" else settings.OPENAI_API_KEY
        model = settings.ANTHROPIC_MODEL if provider == "anthropic" else settings.OPENAI_MODEL
        if provider not in {"anthropic", "openai"} or not api_key or not model:
            return {"status": "misconfigured", "error": "provider credentials or model missing"}
        get_chat_llm(temperature=0, streaming=True)
        return {"status": "ok", "provider": provider, "model": model, "probe": "client_config"}
    except Exception as e:
        return _probe_failure("llm", e)


async def _check_embedding() -> dict[str, Any]:
    """Validate embedding provider wiring and vector dimension contract."""
    try:
        from copilot.config import settings

        provider = settings.EMBEDDING_PROVIDER.lower()
        if provider == "dashscope":
            if not settings.DASHSCOPE_API_KEY or not settings.DASHSCOPE_BASE_URL:
                return {"status": "misconfigured", "error": "embedding credentials missing"}
            if settings.DASHSCOPE_EMBEDDING_DIMENSIONS != settings.EMBEDDING_DIMENSION:
                return {"status": "misconfigured", "error": "embedding dimension mismatch"}
        elif provider == "bge" and not (settings.EMBEDDING_SERVICE_URL or settings.EMBEDDING_MODEL):
            return {"status": "misconfigured", "error": "embedding endpoint or model missing"}
        elif provider not in {"dashscope", "bge", "local"}:
            return {"status": "misconfigured", "error": "unknown embedding provider"}
        return {
            "status": "ok",
            "provider": provider,
            "dimension": settings.EMBEDDING_DIMENSION,
            "probe": "configuration",
        }
    except Exception as e:
        return _probe_failure("embedding", e)


async def _check_reranker() -> dict[str, Any]:
    """Validate reranker provider wiring without loading a multi-GB model."""
    try:
        from copilot.config import settings

        provider = settings.RERANK_PROVIDER.lower()
        if provider == "dashscope" and (
            not settings.DASHSCOPE_API_KEY or not settings.DASHSCOPE_RERANK_BASE_URL
        ):
            return {"status": "misconfigured", "error": "reranker credentials missing"}
        if provider == "bge" and not (settings.RERANK_SERVICE_URL or settings.EMBEDDING_MODEL):
            return {"status": "misconfigured", "error": "reranker endpoint or model missing"}
        if provider not in {"dashscope", "bge", "local"}:
            return {"status": "misconfigured", "error": "unknown reranker provider"}
        return {"status": "ok", "provider": provider, "probe": "configuration"}
    except Exception as e:
        return _probe_failure("reranker", e)


async def _check_elasticsearch() -> dict[str, Any]:
    """Probe the Elasticsearch cluster health (lexical retrieval leg)."""
    try:
        from copilot.config import settings
        from copilot.infrastructure.elasticsearch.client import get_elasticsearch_client

        start = time.monotonic()
        client = get_elasticsearch_client()
        health = await client.cluster.health()
        status = str((health or {}).get("status", ""))
        if status not in {"green", "yellow"}:
            return {"status": "degraded", "cluster_status": status}
        return {
            "status": "ok",
            "cluster_status": status,
            "index": settings.ELASTICSEARCH_INDEX,
        }
    except Exception as e:
        return _probe_failure("elasticsearch", e)


async def _health_payload() -> dict[str, Any]:
    """Return a bounded component-level readiness snapshot."""
    probe_timeout_seconds = 3.0
    results = await asyncio.gather(
        *(
            asyncio.wait_for(probe, timeout=probe_timeout_seconds)
            for probe in (
                _check_mysql(), _check_redis(), _check_milvus(), _check_rabbitmq(),
                _check_minio(), _check_elasticsearch(), _check_llm(), _check_embedding(),
                _check_reranker(),
            )
        ),
        return_exceptions=True,
    )

    names = [
        "mysql", "redis", "milvus", "rabbitmq", "minio", "elasticsearch", "llm",
        "embedding", "reranker",
    ]
    from copilot.config import settings

    required = {
        item.strip()
        for item in settings.READINESS_REQUIRED_COMPONENTS.split(",")
        if item.strip()
    }
    components: dict[str, dict[str, Any]] = {}
    healthy_count = 0

    for name, result in zip(names, results, strict=True):
        if isinstance(result, BaseException):
            logger.warning("Health probe failed for %s: %s", name, result)
            component = {"status": "unreachable", "error": "probe failed or timed out"}
        else:
            component = result
        components[name] = component
        component["required"] = name in required
        if component.get("status") == "ok":
            healthy_count += 1

    total = len(names)
    ratio = healthy_count / total

    required_ready = all(
        components.get(name, {}).get("status") == "ok" for name in required
    )
    if ratio == 1.0 and required_ready:
        status = "ok"
    elif ratio >= 0.7:
        status = "degraded"
    else:
        status = "down"

    return {"status": status, "ready": required_ready, "components": components}


@router.get("/health/live")
async def liveness_check() -> dict[str, str]:
    """Process liveness probe; it intentionally has no downstream dependency."""
    return {"status": "ok"}


@router.get("/health/ready")
async def readiness_check() -> JSONResponse:
    """Dependency readiness probe with a non-2xx response when not fully ready."""
    payload = await _health_payload()
    return JSONResponse(status_code=200 if payload["ready"] else 503, content=payload)


@router.get("/health")
async def health_check() -> dict[str, Any]:
    """Backward-compatible component health report.

    Returns:
        - status: "ok" if all components healthy,
                  "degraded" if >= 70% healthy,
                  "down" if < 70% healthy
        - components: per-component status with latency

    Compatibility callers always receive HTTP 200 and should inspect ``status``.
    Orchestrators should use ``/health/live`` and ``/health/ready``.
    """
    return await _health_payload()
