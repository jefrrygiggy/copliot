"""Index consumer - idempotent, version-guarded, transactional terminal stage.

Phase-3 hardening: the index stage is the TERMINAL pipeline stage. It shares
the parse/embed idempotency contract (dedup + stale-version guard) and:

* **Guarded status transitions**: PROCESSING -> INDEXING (entering) then
  INDEXING -> INDEXED (success), via ``update_status_transitioned`` so an
  out-of-order or already-advanced row does not silently overwrite. Uses the
  existing ``DocumentStatus`` enum (no INDEXING literal widening needed beyond
  what the enum already has).
* **Idempotent vector write**: ``delete_document_from_stores`` +
  ``ingest_nodes`` over the same chunk set. A re-delivery after a crash point
  converges on the same vectors (delete-then-insert heals a partial prior run).
* **Terminal outbox completion**: the index stage signals completion via the
  :meth:`record_processed_event` insert at the top of the handler (the
  processed_events row IS the COMPLETED signal - per the outbox state-machine
  contract a COMPLETED event is one whose downstream effect is confirmed,
  "minimally PENDING->DISPATCHED->(consumer COMPLETED via processed_events)").
  The :class:`OutboxRepositoryPort` does not expose a ``mark_completed`` method;
  the index consumer does not call one. No next-stage publish (terminal stage).
"""

from __future__ import annotations

import contextlib
import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from copilot.config import settings
from copilot.domain.document.entities import DocumentStatus
from copilot.infrastructure.database.connection import async_session_factory
from copilot.infrastructure.rabbitmq.worker_runtime import (
    ConsumerRunner,
    OutboxRepositoryPort,
    activate_version,
    build_outbox_repo,
    call_failure_marker,
    get_chunks_for_version,
    is_version_processable,
    mark_pending_version_failed,
    parse_envelope,
    record_processed_event,
    update_version_status,
)

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import async_sessionmaker

logger = logging.getLogger(__name__)


class IndexConsumer:
    """Idempotent index consumer (terminal stage)."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[Any] | None = None,
        outbox_repo_factory: Any = None,
        document_repo_factory: Any = None,
        gap_repo_factory: Any = None,
        embedder: Any = None,
        cache: Any = None,
        ingestor: Any = None,
        es_pipeline: Any = None,
        connection_factory: Any = None,
        runner: ConsumerRunner | None = None,
        failure_marker: Any = None,
    ) -> None:
        self._session_factory = session_factory or async_session_factory
        self._outbox_repo_factory = outbox_repo_factory or build_outbox_repo
        self._document_repo_factory = document_repo_factory or _document_repo
        self._gap_repo_factory = gap_repo_factory or _gap_repo
        self._embedder = embedder
        self._cache = cache
        # Injectable ingestor namespace so tests avoid Milvus. Must expose
        # build_text_nodes / delete_document_from_stores / ingest_nodes.
        self._ingestor = ingestor
        # Injectable Elasticsearch pipeline namespace so tests avoid ES. Must
        # expose es_index_nodes / es_delete_document_version (lexical leg —
        # ES write failure fails the stage exactly like a Milvus failure).
        self._es_pipeline = es_pipeline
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
        except Exception:  # noqa: BLE001
            return None

    def _get_embedder(self) -> Any:
        if self._embedder is not None:
            return self._embedder
        from copilot.infrastructure.langchain.embeddings import aembed_documents

        return aembed_documents

    def _get_ingestor(self) -> Any:
        if self._ingestor is not None:
            return self._ingestor
        from copilot.infrastructure.llamaindex import ingest

        return ingest

    def _get_es_pipeline(self) -> Any:
        """ES lexical-leg write/delete namespace (lazy, injectable for tests)."""
        if self._es_pipeline is not None:
            return self._es_pipeline
        from copilot.infrastructure.elasticsearch import pipeline

        return pipeline

    async def start(self) -> None:
        runner = self._runner or ConsumerRunner(
            queue_name="document.index",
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
        await self._build_index(envelope)

    async def _build_index(self, envelope: dict[str, Any]) -> None:
        event = parse_envelope(envelope)
        document_id = event["document_id"]
        event_id = event["event_id"]
        event_version = event["document_version"]
        correlation_id = event.get("correlation_id")
        payload = event.get("payload") or {}
        chunk_ids: list[str] = list(payload.get("chunk_ids") or [])
        logger.info(
            "index event_id=%s document_id=%s version=%s chunks=%d corr=%s",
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
                # 1) Dedup.
                newly_recorded = await record_processed_event(
                    outbox,
                    event_id,
                    document_id,
                    "document.index",
                    event_version,
                )
                if not newly_recorded:
                    logger.info(
                        "index event_id=%s already processed; ack no-op",
                        event_id,
                    )
                    await session.commit()
                    return

                # 2) Stale-version guard.
                if not await is_version_processable(repo, outbox, document_id, event_version):
                    logger.warning(
                        "non-pending event event_id=%s document_id=%s event_version=%s; ack without mutation",
                        event_id,
                        document_id,
                        event_version,
                    )
                    await session.commit()
                    return

                # 3) Guarded transition PROCESSING -> INDEXING (entering).
                await update_version_status(
                    repo,
                    document_id,
                    event_version,
                    DocumentStatus.INDEXING,
                )

                document = await repo.get_by_id_with_acl(document_id)
                if document is None:
                    raise ValueError(f"Document {document_id} not found")

                chunks = await get_chunks_for_version(
                    repo,
                    document_id,
                    event_version,
                    chunk_ids,
                )
                if not chunks:
                    if not await is_version_processable(
                        repo, outbox, document_id, event_version
                    ):
                        await session.rollback()
                        return
                    await activate_version(repo, document_id, event_version)
                    await self._enqueue_gap_reevaluations(
                        session,
                        outbox,
                        document_id=document_id,
                        document_version=event_version,
                        correlation_id=correlation_id,
                    )
                    await session.commit()
                    return

                # 4) Idempotent vector write (delete + re-insert heals partials).
                children = [
                    c for c in chunks if getattr(c, "chunk_type", "child") == "child"
                ]
                parents = [
                    c for c in chunks if getattr(c, "chunk_type", "child") == "parent"
                ]
                embeddings = await self._resolve_embeddings(children)
                parent_embeddings = _parent_mean_embeddings(chunks, embeddings)
                ingestor = self._get_ingestor()
                es_pipeline = self._get_es_pipeline()
                if not await is_version_processable(repo, outbox, document_id, event_version):
                    await session.rollback()
                    return
                await self._delete_version_vectors(
                    ingestor, document_id, event_version
                )
                await ingestor.delete_parent_document_version(
                    document_id, event_version
                )
                # Lexical leg (ES) delete mirrors the dense delete: the retried
                # event must converge instead of duplicating indexed chunks.
                await es_pipeline.es_delete_document_version(
                    document_id, event_version
                )
                index_document = await self._version_metadata_view(
                    repo, document, document_id, event_version
                )
                child_nodes = ingestor.build_text_nodes(
                    children, index_document, embeddings
                )
                parent_nodes = ingestor.build_parent_text_nodes(
                    parents, index_document, parent_embeddings
                )
                await ingestor.ingest_nodes(child_nodes)
                await ingestor.ingest_parent_nodes(parent_nodes)
                # Lexical leg (ES) dual-write: same nodes, same failure path —
                # an ES write failure rolls the stage back exactly like a
                # Milvus failure (ES is a required leg, not best-effort).
                await es_pipeline.es_index_nodes(child_nodes + parent_nodes)

                # 5) Guarded transition INDEXING -> INDEXED. No next-stage
                # publish (terminal stage); completion is signaled by the
                # processed_events row inserted at the top of the handler.
                if not await is_version_processable(repo, outbox, document_id, event_version):
                    await session.rollback()
                    return
                await activate_version(repo, document_id, event_version)
                await self._enqueue_gap_reevaluations(
                    session,
                    outbox,
                    document_id=document_id,
                    document_version=event_version,
                    correlation_id=correlation_id,
                )

                await session.commit()
                logger.info(
                    "index complete event_id=%s document_id=%s chunks=%d",
                    event_id,
                    document_id,
                    len(chunks),
                )
            except Exception as exc:
                logger.exception("index failed event_id=%s document_id=%s", event_id, document_id)
                await session.rollback()
                await call_failure_marker(
                    self._failure_marker, document_id, event_version, exc
                )
                raise

    @staticmethod
    async def _version_metadata_view(
        repo: Any,
        document: Any,
        document_id: str,
        document_version: int,
    ) -> Any:
        """Overlay pending snapshot metadata without mutating the active ORM row."""
        getter = getattr(repo, "get_version", None)
        if not callable(getter):
            return document
        snapshot = await getter(document_id, document_version)
        if snapshot is None:
            return document
        return SimpleNamespace(
            id=document.id,
            acl_entries=document.acl_entries,
            title=snapshot.title,
            filename=snapshot.filename,
            active_version=document_version,
            version=document_version,
        )

    @staticmethod
    async def _delete_version_vectors(
        ingestor: Any, document_id: str, document_version: int
    ) -> None:
        """Drop only the version being replaced; never delete an older active set."""
        versioned = getattr(ingestor, "delete_document_version_from_stores", None)
        if versioned is not None:
            await versioned(document_id, document_version)
            return
        if int(document_version) != 1:
            raise RuntimeError("ingestor does not support version-scoped vector deletion")
        await ingestor.delete_document_from_stores(document_id)

    async def _enqueue_gap_reevaluations(
        self,
        session: Any,
        outbox: OutboxRepositoryPort,
        *,
        document_id: str,
        document_version: int,
        correlation_id: str | None,
    ) -> None:
        """Atomically enqueue every gap waiting for this indexed version."""

        from copilot.domain.document.events import gap_reevaluation_event

        gap_repo = self._gap_repo_factory(session)
        gaps = await gap_repo.waiting_for_document(document_id, document_version)
        for gap in gaps:
            await outbox.append(
                gap_reevaluation_event(
                    document_id=document_id,
                    document_version=document_version,
                    correlation_id=correlation_id or str(gap.id),
                    gap_id=str(gap.id),
                    requested_by=str(gap.verification_requested_by or ""),
                )
            )
            await gap_repo.mark_reevaluation_queued(gap, document_version)

    async def _resolve_embeddings(self, chunks: list[Any]) -> dict[str, list[float]]:
        """Load embeddings from the cache, recomputing any that are missing."""
        embeddings: dict[str, list[float]] = {}
        missing: list[Any] = []
        cache = self._get_cache()
        if cache is not None:
            for chunk in chunks:
                try:
                    cached = await cache.get_embedding(chunk.chunk_hash)
                except Exception:  # noqa: BLE001 - cache best-effort
                    missing.append(chunk)
                    continue
                if cached is None:
                    missing.append(chunk)
                else:
                    embeddings[str(chunk.id)] = cached
        else:
            missing = list(chunks)

        if missing:
            embedder = self._get_embedder()
            new_embeddings = await embedder([chunk.chunk_text for chunk in missing])
            for chunk, embedding in zip(missing, new_embeddings, strict=False):
                embeddings[str(chunk.id)] = embedding
                if cache is not None:
                    with contextlib.suppress(Exception):
                        await cache.set_embedding(chunk.chunk_hash, embedding)
        return embeddings


def _document_repo(session: Any) -> Any:
    from copilot.infrastructure.repositories.document import DocumentRepository

    return DocumentRepository(session)


def _parent_mean_embeddings(
    chunks: list[Any], child_embeddings: dict[str, list[float]]
) -> dict[str, list[float]]:
    """Derive parent vectors as the normalized mean of their children's.

    BGE's 512-token window cannot embed a ~1000-token parent without
    truncation; the mean of its children's embeddings approximates the
    section's topic vector at zero extra embedding cost. Parents without any
    embedded child get no vector (they are still lexically indexed in ES).
    """
    import math

    groups: dict[str, list[list[float]]] = {}
    for chunk in chunks:
        if getattr(chunk, "chunk_type", "child") != "child":
            continue
        parent_id = getattr(chunk, "parent_chunk_id", None)
        vector = child_embeddings.get(str(chunk.id))
        if not parent_id or not vector:
            continue
        groups.setdefault(str(parent_id), []).append(vector)

    parent_embeddings: dict[str, list[float]] = {}
    for parent_id, vectors in groups.items():
        dim = len(vectors[0])
        mean = [sum(vector[i] for vector in vectors) / len(vectors) for i in range(dim)]
        norm = math.sqrt(sum(component * component for component in mean)) or 1.0
        parent_embeddings[parent_id] = [component / norm for component in mean]
    return parent_embeddings


def _gap_repo(session: Any) -> Any:
    from copilot.infrastructure.repositories.knowledge_gap import (
        KnowledgeGapRepository,
    )

    return KnowledgeGapRepository(session)


__all__ = ["IndexConsumer"]
