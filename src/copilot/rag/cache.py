"""RAG Query Cache - Redis-based caching of RAG results.

Cache keys are ACL/tenant/strategy/corpus-isolated so that a cache hit can
never bypass a fresh authorization decision and two different ACL contexts
never share an entry. The key shape is::

    rag:cache:{version}:{tenant_id}:{acl_fingerprint}:{corpus_version}:{strategy}:{question_hash}

where:

* ``version``      - bumps invalidate all prior entries (currently ``"v3"``)
* ``tenant_id``    - tenant scope from the request's SecurityContext
* ``acl_fingerprint`` - stable digest of the principal's ACL scope
  (SecurityContext.acl_fingerprint()); any change to the principal's
  accessible documents / roles / admin flag changes the fingerprint and
  therefore the key, so an entry written under one ACL is a natural miss
  for a different ACL - the fingerprint-in-key IS the authorization
  decision, no second DB ACL lookup is performed on a hit.
* ``corpus_version`` - stable corpus digest (settings.RAG_CORPUS_VERSION,
  default ``"1"``); bump when the indexed corpus changes.
* ``strategy``     - RAG strategy name (e.g. ``"standard"``)
* ``question_hash`` - sha256(normalized_question)[:16]

The broad ``except Exception`` is preserved so a cache failure never breaks
a user request; debug logs record only non-sensitive components
(tenant + fingerprint prefix + strategy + hit/miss) - never the question or
any secret.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
from typing import Any, cast

from copilot.infrastructure.redis.client import redis_client

logger = logging.getLogger(__name__)

CACHE_TTL = 3600  # 1 hour
CACHE_KEY_VERSION = "v3"
DEFAULT_CORPUS_VERSION = "1"
DEFAULT_STRATEGY = "default"


def _question_hash(question: str) -> str:
    """sha256 of the normalized question, truncated to 16 hex chars.

    Normalization is ``strip().lower()`` so trivial whitespace/casing
    differences collapse to the same hash while preserving the semantic
    question content.
    """
    raw = question.strip().lower()
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _resolve_corpus_version() -> str:
    """Read the corpus version from settings without importing it eagerly.

    ``RAG_CORPUS_VERSION`` is an optional shared setting; until the synthesis
    agent adds it to ``config.py`` we fall back to ``DEFAULT_CORPUS_VERSION``.
    The import is lazy so that simply importing this module never forces a
    full settings instantiation.
    """
    try:
        from copilot.config import settings

        return str(getattr(settings, "RAG_CORPUS_VERSION", DEFAULT_CORPUS_VERSION))
    except Exception:
        return DEFAULT_CORPUS_VERSION


def build_cache_key(
    question: str,
    *,
    tenant_id: str,
    acl_fingerprint: str,
    corpus_version: str | None = None,
    strategy: str = DEFAULT_STRATEGY,
) -> str:
    """Build the full versioned, ACL/tenant/strategy/corpus-scoped Redis key.

    Parameters
    ----------
    question:
        Raw user question (normalized internally before hashing).
    tenant_id:
        Tenant scope from the request's SecurityContext.
    acl_fingerprint:
        ``SecurityContext.acl_fingerprint()`` - the ACL authorization
        decision encoded into the key. Two different fingerprints produce
        different keys, so an entry written under one ACL is a miss for
        another ACL.
    corpus_version:
        Stable corpus digest. When ``None`` it is resolved from settings at
        call time (default ``"1"``).
    strategy:
        RAG strategy name; ``"default"`` when unknown.
    """
    if corpus_version is None:
        corpus_version = _resolve_corpus_version()
    qhash = _question_hash(question)
    fp = acl_fingerprint or DEFAULT_STRATEGY
    return (
        f"rag:cache:{CACHE_KEY_VERSION}:{tenant_id}:{fp}:{corpus_version}:{strategy}:{qhash}"
    )


def _cache_key(
    question: str,
    *,
    tenant_id: str = "default",
    acl_fingerprint: str = DEFAULT_STRATEGY,
    corpus_version: str | None = None,
    strategy: str = DEFAULT_STRATEGY,
) -> str:
    """Backward-compatible thin wrapper around :func:`build_cache_key`.

    Kept for any internal callers that only need the key string.
    """
    return build_cache_key(
        question,
        tenant_id=tenant_id,
        acl_fingerprint=acl_fingerprint,
        corpus_version=corpus_version,
        strategy=strategy,
    )


async def get_cached_result(
    question: str,
    *,
    tenant_id: str = "default",
    acl_fingerprint: str = DEFAULT_STRATEGY,
    corpus_version: str | None = None,
    strategy: str = DEFAULT_STRATEGY,
) -> dict[str, Any] | None:
    """Get cached RAG result for a question under the given ACL scope.

    The lookup key is built from the caller's ``acl_fingerprint``; if the
    live principal's fingerprint differs from the fingerprint an entry was
    written under, the lookup naturally misses. This means a cache hit
    never bypasses a fresh authorization decision - the fingerprint in the
    key IS that decision. Returns ``None`` on miss or any cache failure.
    """
    try:
        key = build_cache_key(
            question,
            tenant_id=tenant_id,
            acl_fingerprint=acl_fingerprint,
            corpus_version=corpus_version,
            strategy=strategy,
        )
        data = await redis_client.client.get(key)
        if data:
            logger.debug(
                "rag cache hit tenant=%s fp_prefix=%s strategy=%s",
                tenant_id,
                (acl_fingerprint or "")[:4],
                strategy,
            )
            return cast("dict[str, Any] | None", json.loads(data))
        logger.debug(
            "rag cache miss tenant=%s fp_prefix=%s strategy=%s",
            tenant_id,
            (acl_fingerprint or "")[:4],
            strategy,
        )
    except Exception:
        # Cache failures must never break a user request; only the
        # non-sensitive components above are logged (no question/secret).
        logger.debug("rag cache get failed", exc_info=True)
    return None


async def set_cached_result(
    question: str,
    result: dict[str, Any],
    *,
    tenant_id: str = "default",
    acl_fingerprint: str = DEFAULT_STRATEGY,
    corpus_version: str | None = None,
    strategy: str = DEFAULT_STRATEGY,
) -> None:
    """Cache a RAG result under the given ACL/tenant/strategy scope."""
    try:
        key = build_cache_key(
            question,
            tenant_id=tenant_id,
            acl_fingerprint=acl_fingerprint,
            corpus_version=corpus_version,
            strategy=strategy,
        )
        await redis_client.client.set(key, json.dumps(result), ex=CACHE_TTL)
    except Exception:
        logger.debug("rag cache set failed", exc_info=True)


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
    with contextlib.suppress(Exception):
        await redis_client.client.incr("rag:stats:cache_hits")


async def record_cache_miss() -> None:
    with contextlib.suppress(Exception):
        await redis_client.client.incr("rag:stats:cache_misses")
