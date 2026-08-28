"""Async Elasticsearch client — lazy singleton (mirrors the Milvus pattern).

Heavy client construction happens on first use so importing this module (and
therefore app startup) never touches the network. Callers treat the returned
object as an ``AsyncElasticsearch``; the ``Any`` annotation keeps the module
importable (and unit-testable with fakes) without the elasticsearch package
installed, matching the codebase's infrastructure-seam convention.
"""

from __future__ import annotations

import logging
from typing import Any

from copilot.config import settings

logger = logging.getLogger(__name__)

_es_client: Any = None


def get_elasticsearch_client() -> Any:
    """Return the singleton ``AsyncElasticsearch`` client.

    Timeouts are deliberately tight (the lexical leg degrades to dense-only on
    failure rather than stalling the chat path), with a small retry budget for
    transient connection blips.
    """
    global _es_client
    if _es_client is not None:
        return _es_client

    from elasticsearch import AsyncElasticsearch

    _es_client = AsyncElasticsearch(
        hosts=[settings.ELASTICSEARCH_URL],
        request_timeout=10.0,
        retry_on_timeout=True,
        max_retries=2,
    )
    logger.info(
        "AsyncElasticsearch client ready (url=%s, index=%s)",
        settings.ELASTICSEARCH_URL,
        settings.ELASTICSEARCH_INDEX,
    )
    return _es_client


async def close_elasticsearch_client() -> None:
    """Release the singleton (used by graceful worker shutdown)."""
    global _es_client
    if _es_client is not None:
        try:
            await _es_client.close()
        except Exception:  # noqa: BLE001 - shutdown must never raise
            logger.warning("Elasticsearch client close failed", exc_info=True)
        _es_client = None
