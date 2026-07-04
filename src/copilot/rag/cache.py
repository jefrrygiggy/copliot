"""RAG Query Cache — Redis-based caching of RAG results."""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

from copilot.infrastructure.redis.client import redis_client

logger = logging.getLogger(__name__)

CACHE_TTL = 3600  # 1 hour


def _cache_key(question: str) -> str:
    raw = question.strip().lower()
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


async def get_cached_result(question: str) -> dict[str, Any] | None:
    """Get cached RAG result for a question. Returns None on miss."""
    try:
        key = _cache_key(question)
        data = await redis_client.client.get(f"rag:cache:{key}")
        if data:
            return json.loads(data)
    except Exception:
        pass
    return None


async def set_cached_result(question: str, result: dict[str, Any]) -> None:
    """Cache a RAG result."""
    try:
        key = _cache_key(question)
        await redis_client.client.set(f"rag:cache:{key}", json.dumps(result), ex=CACHE_TTL)
    except Exception:
        pass


async def get_cache_stats() -> dict[str, Any]:
    """Get cache hit/miss statistics from Redis counters."""
    try:
        hits = int(await redis_client.client.get("rag:stats:cache_hits") or 0)
        misses = int(await redis_client.client.get("rag:stats:cache_misses") or 0)
        total = hits + misses
        return {
            "hits": hits,
            "misses": misses,
            "hit_rate": round(hits / total, 4) if total > 0 else 0.0,
        }
    except Exception:
        return {"hits": 0, "misses": 0, "hit_rate": 0.0}


async def record_cache_hit() -> None:
    try:
        await redis_client.client.incr("rag:stats:cache_hits")
    except Exception:
        pass


async def record_cache_miss() -> None:
    try:
        await redis_client.client.incr("rag:stats:cache_misses")
    except Exception:
        pass
