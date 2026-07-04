"""Health check endpoint with component-level probing."""

from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import APIRouter

router = APIRouter()
logger = logging.getLogger(__name__)


async def _check_postgres() -> dict[str, Any]:
    """Probe PostgreSQL with SELECT 1."""
    try:
        from copilot.infrastructure.database.connection import async_session_factory
        from sqlalchemy import text

        start = time.monotonic()
        async with async_session_factory() as session:
            await session.execute(text("SELECT 1"))
        latency = round((time.monotonic() - start) * 1000, 1)
        return {"status": "ok", "latency_ms": latency}
    except Exception as e:
        return {"status": "unreachable", "error": str(e)[:200]}


async def _check_redis() -> dict[str, Any]:
    """Probe Redis with PING."""
    try:
        from copilot.infrastructure.redis.client import redis_client

        start = time.monotonic()
        await redis_client.client.ping()
        latency = round((time.monotonic() - start) * 1000, 1)
        return {"status": "ok", "latency_ms": latency}
    except Exception as e:
        return {"status": "unreachable", "error": str(e)[:200]}


async def _check_milvus() -> dict[str, Any]:
    """Probe Milvus with has_collection."""
    try:
        from copilot.infrastructure.milvus.client import milvus_client

        start = time.monotonic()
        # Force lazy connection init + collection check
        milvus_client.client.has_collection(milvus_client.collection_name)
        latency = round((time.monotonic() - start) * 1000, 1)
        return {"status": "ok", "latency_ms": latency}
    except Exception as e:
        return {"status": "unreachable", "error": str(e)[:200]}


async def _check_elasticsearch() -> dict[str, Any]:
    """Probe Elasticsearch with a simple info request."""
    try:
        from copilot.infrastructure.elasticsearch.client import es_client

        start = time.monotonic()
        # Use info() which works across ES 7/8/9 client versions
        await es_client.client.info()
        latency = round((time.monotonic() - start) * 1000, 1)
        return {"status": "ok", "latency_ms": latency}
    except Exception as e:
        return {"status": "unreachable", "error": str(e)[:200]}


async def _check_rabbitmq() -> dict[str, Any]:
    """Probe RabbitMQ by checking publisher connection."""
    try:
        from copilot.infrastructure.rabbitmq.publisher import rabbitmq_publisher

        start = time.monotonic()
        conn = rabbitmq_publisher._connection
        if conn and not conn.is_closed:
            latency = round((time.monotonic() - start) * 1000, 1)
            return {"status": "ok", "latency_ms": latency}
        return {"status": "unreachable", "error": "connection not open"}
    except Exception as e:
        return {"status": "unreachable", "error": str(e)[:200]}


@router.get("/health")
async def health_check() -> dict[str, Any]:
    """Component-level health check.

    Returns:
        - status: "ok" if all components healthy,
                  "degraded" if >= 70% healthy,
                  "down" if < 70% healthy
        - components: per-component status with latency
    """
    import asyncio

    probes = await asyncio.gather(
        _check_postgres(),
        _check_redis(),
        _check_milvus(),
        _check_elasticsearch(),
        _check_rabbitmq(),
        return_exceptions=False,
    )

    names = ["postgres", "redis", "milvus", "elasticsearch", "rabbitmq"]
    components: dict[str, dict[str, Any]] = {}
    healthy_count = 0

    for name, result in zip(names, probes):
        components[name] = result
        if result.get("status") == "ok":
            healthy_count += 1

    total = len(names)
    ratio = healthy_count / total

    if ratio == 1.0:
        status = "ok"
    elif ratio >= 0.7:
        status = "degraded"
    else:
        status = "down"

    return {
        "status": status,
        "components": components,
    }
