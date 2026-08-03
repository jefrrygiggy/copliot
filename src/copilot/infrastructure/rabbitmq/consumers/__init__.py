"""Idempotent, version-guarded parse/embed/index consumers.

Phase-3 hardening re-exports the three pipeline-stage consumers plus the
shared retry/DLQ helpers they delegate to. The retry policy, prefetch, DLQ
routing, and graceful shutdown live in ONE place:
:mod:`copilot.infrastructure.rabbitmq.worker_runtime`.

Public surface
--------------
* :class:`DocumentParseConsumer`  - parse stage (download -> extract -> chunk)
* :class:`EmbeddingConsumer`     - embed stage (BGE embeddings -> Redis cache)
* :class:`IndexConsumer`         - index stage (delete + ingest -> Milvus)
* :class:`KnowledgeGapReevaluationConsumer` - post-index gap regression
* :func:`build_outbox_repo`      - construct an outbox repo bound to a session
* :func:`bounded_backoff_delay`  - bounded exponential backoff for retries
* :func:`sleep_backoff`           - await the bounded backoff
"""

from __future__ import annotations

from copilot.infrastructure.rabbitmq.consumers.embedding import EmbeddingConsumer
from copilot.infrastructure.rabbitmq.consumers.index import IndexConsumer
from copilot.infrastructure.rabbitmq.consumers.knowledge_gap import (
    KnowledgeGapReevaluationConsumer,
)
from copilot.infrastructure.rabbitmq.consumers.parse import DocumentParseConsumer
from copilot.infrastructure.rabbitmq.worker_runtime import (
    ConsumerRunner,
    OutboxRepositoryPort,
    bounded_backoff_delay,
    build_outbox_repo,
    sleep_backoff,
)

__all__ = [
    "DocumentParseConsumer",
    "EmbeddingConsumer",
    "IndexConsumer",
    "KnowledgeGapReevaluationConsumer",
    "ConsumerRunner",
    "OutboxRepositoryPort",
    "bounded_backoff_delay",
    "build_outbox_repo",
    "sleep_backoff",
]
