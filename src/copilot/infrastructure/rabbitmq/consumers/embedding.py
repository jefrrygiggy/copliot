"""Embedding consumer - idempotent, version-guarded, transactional.

Phase-3 hardening mirrors the parse consumer's contract:

* **Versioned envelope**: reads the canonical event envelope (``DocumentEvent``)
  carrying ``event_id`` (dedup), ``document_version`` (stale guard),
  ``correlation_id`` (threaded), and ``payload.chunk_ids``.
* **Dedup**: ``record_processed_event`` in the SAME transaction as the status
  write; a duplicate redelivery acks as a no-op.
* **Stale-version guard**: rejects an older ``document_version`` without
  mutation.
* **Idempotent work**: re-running embed over the same ``chunk_ids`` rewrites
  the same cached embeddings in Redis. No duplicate vectors arise because the
  index consumer delete-then-inserts (its own idempotency), and embed writes
  to the cache keyed by ``chunk_hash`` (a pure function of chunk text).
* **Transactional next stage**: appends a NEW outbox event for
  ``document.index`` inside the same transaction - NEVER publishes directly.
* **Normalized status**: the document stays PROCESSING through embed (the
  index consumer transitions PROCESSING -> INDEXING). No EMBEDDING/EMBEDDED
  literal is written, so the CHECK constraint (t3) needs no widening.
"""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING, Any

from copilot.config import settings
from copilot.infrastructure.database.connection import async_session_factory
from copilot.infrastructure.rabbitmq.worker_runtime import (
    ConsumerRunner,
    OutboxRepositoryPort,
    build_next_event,
    build_outbox_repo,
    call_failure_marker,
    get_chunks_for_version,
    is_version_processable,
    mark_pending_version_failed,
    parse_envelope,
    record_processed_event,
)

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import async_sessionmaker

logger = logging.getLogger(__name__)


class EmbeddingConsumer:
    """Idempotent embedding consumer.

    :meth:`_generate_embeddings` is a plain async method taking the decoded
    envelope dict so ``t6`` can drive it with a fake session factory + fake
    outbox repo + fake embedder.
    """

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[Any] | None = None,
        outbox_repo_factory: Any = None,
        document_repo_factory: Any = None,
        embedder: Any = None,
        cache: Any = None,
        connection_factory: Any = None,
        runner: ConsumerRunner | None = None,
        failure_marker: Any = None,
    ) -> None:
        self._session_factory = session_factory or async_session_factory
        self._outbox_repo_factory = outbox_repo_factory or build_outbox_repo
        self._document_repo_factory = document_repo_factory or _document_repo
        # Injectable embedder (aembed_documents) and cache (redis_client) so
        # tests never hit a real BGE model server or Redis.
        self._embedder = embedder
        self._cache = cache
        self._connection_factory = connection_factory
        self._runner = runner
        self._failure_marker = failure_marker or (
            lambda document_id, document_version, error=None: mark_pending_version_failed(
                self._session_factory,
                self._document_repo_factory,
                document_id,
                document_version,
                error,
            )
        )

    def _get_cache(self) -> Any:
        if self._cache is not None:
            return self._cache
        try:
            from copilot.infrastructure.redis.client import redis_client

            return redis_client
        except Exception:  # noqa: BLE001 - cache is best-effort, never fatal
            return None

    def _get_embedder(self) -> Any:
        if self._embedder is not None:
            return self._embedder
        from copilot.infrastructure.langchain.embeddings import aembed_documents

        return aembed_documents

    async def start(self) -> None:
        runner = self._runner or ConsumerRunner(
            queue_name="document.embed",
            handler=self._on_message,
            connection_factory=self._connection_factory,
            prefetch_count=int(getattr(settings, "RABBITMQ_PREFETCH_COUNT", 1)),
        )
        self._runner = runner
        await runner.run()

    def request_stop(self) -> None:
        if self._runner is not None:
            self._runner.request_stop()

    async def _on_message(self, envelope: dict[str, Any]) -> None:
        await self._generate_embeddings(envelope)

    async def _generate_embeddings(self, envelope: dict[str, Any]) -> None:
        event = parse_envelope(envelope)
        document_id = event["document_id"]
        event_id = event["event_id"]
        event_version = event["document_version"]
        correlation_id = event.get("correlation_id")
        payload = event.get("payload") or {}
        chunk_ids: list[str] = list(payload.get("chunk_ids") or [])
        logger.info(
            "embed event_id=%s document_id=%s version=%s chunks=%d corr=%s",
            event_id,
            document_id,
            event_version,
            len(chunk_ids),
            correlation_id,
        )

        async with self._session_factory() as session:
            repo = self._document_repo_factory(session)
            outbox: OutboxRepositoryPort = self._outbox_repo_factory(session)
            try:
                # 1) Dedup in the SAME transaction.
                newly_recorded = await record_processed_event(
                    outbox,
                    event_id,
                    document_id,
                    "document.embed",
                    event_version,
                )
                if not newly_recorded:
                    logger.info(
                        "embed event_id=%s already processed; ack no-op",
                        event_id,
                    )
                    await session.commit()
                    return

                # 2) Stale-version guard.
                if not await is_version_processable(repo, outbox, document_id, event_version):
                    logger.warning(
                        "non-pending event event_id=%s document_id=%s event_version=%s; "
                        "ack without mutation",
                        event_id,
                        document_id,
                        event_version,
                    )
                    await session.commit()
                    return

                # 3) Idempotent embed work. Re-running over the same chunk_ids
                # rewrites the same cached embeddings keyed by chunk_hash.
                chunks = await get_chunks_for_version(
                    repo,
                    document_id,
                    event_version,
                    chunk_ids,
                )
                await self._embed_chunks(chunks)

                # 4) Status stays PROCESSING (no EMBEDDING/EMBEDDED literal).
                # The index consumer transitions PROCESSING -> INDEXING.

                # 5) Transactional next stage: append outbox event for
                # document.index in the SAME transaction.
                if not await is_version_processable(repo, outbox, document_id, event_version):
                    await session.rollback()
                    return

                index_event = build_next_event(
                    document_id=document_id,
                    document_version=event_version,
                    event_type="document.index",
                    correlation_id=correlation_id,
                    payload={"chunk_ids": [str(c.id) for c in chunks]},
                )
                await outbox.append(index_event)

                await session.commit()
                logger.info(
                    "embed complete event_id=%s document_id=%s chunks=%d",
                    event_id,
                    document_id,
                    len(chunks),
                )
            except Exception as exc:
                logger.exception(
                    "embed failed event_id=%s document_id=%s", event_id, document_id
                )
                await session.rollback()
                await call_failure_marker(
                    self._failure_marker, document_id, event_version, exc
                )
                raise

    async def _embed_chunks(self, chunks: list[Any]) -> dict[str, list[float]]:
        """Load cached embeddings, computing + caching any that are missing.

        Parent chunks are skipped: BGE's 512-token window cannot embed a
        ~1000-token parent without truncation, and their vectors are derived
        at index time as the normalized mean of their children's embeddings.

        Cache (Redis) and embedder are best-effort: a cache miss recomputes via
        the BGE embedder; a cache failure degrades to computing all. Mirrors
        the legacy behavior but is injectable for tests.
        """
        embeddable = [
            chunk
            for chunk in chunks
            if getattr(chunk, "chunk_type", "child") == "child"
        ]
        cached_embeddings: dict[str, list[float]] = {}
        missing: list[Any] = []
        cache = self._get_cache()
        if cache is not None:
            for chunk in embeddable:
                try:
                    cached = await cache.get_embedding(chunk.chunk_hash)
                except Exception:  # noqa: BLE001 - cache best-effort
                    missing.append(chunk)
                    continue
                if cached is None:
                    missing.append(chunk)
                else:
                    cached_embeddings[str(chunk.id)] = cached
        else:
            missing = list(embeddable)

        if missing:
            embedder = self._get_embedder()
            embeddings = await embedder([chunk.chunk_text for chunk in missing])
            for chunk, embedding in zip(missing, embeddings, strict=False):
                cached_embeddings[str(chunk.id)] = embedding
                if cache is not None:
                    with contextlib.suppress(Exception):
                        await cache.set_embedding(chunk.chunk_hash, embedding)

        return cached_embeddings


def _document_repo(session: Any) -> Any:
    from copilot.infrastructure.repositories.document import DocumentRepository

    return DocumentRepository(session)


__all__ = ["EmbeddingConsumer"]
