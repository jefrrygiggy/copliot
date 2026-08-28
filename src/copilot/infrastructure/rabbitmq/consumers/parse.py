"""Document parse consumer - idempotent, version-guarded, transactional.

Phase-3 hardening makes the parse handler at-least-once + idempotent:

* **Versioned envelope**: reads the canonical event envelope
  (:class:`copilot.infrastructure.messaging.events.DocumentEvent`) off the
  message, NOT a bare ``document_id``. The envelope carries ``event_id`` (dedup
  key), ``document_version`` (monotonic, source of stale-event detection),
  ``occurred_at``, ``correlation_id`` (threaded end-to-end), and a typed
  ``payload``.
* **Dedup**: calls ``OutboxRepository.record_processed_event`` inside the SAME
  DB transaction that writes chunks + the status transition. A duplicate
  redelivery of the same ``event_id`` is a no-op (returns ``False``) and the
  consumer acks without re-doing work.
* **Stale-version guard**: if ``event.document_version`` < the current
  ``DocumentModel.version`` at handle time, the event is stale - ack + log a
  warning without mutating state (no out-of-order overwrite).
* **Idempotent work**: ``delete_chunks`` + re-insert over the same
  ``document_id``; the UNIQUE(document_id, chunk_index) constraint (from t3)
  means a re-delivery after a crash point converges on the same chunk rows.
* **Transactional next stage**: appends a NEW outbox event for
  ``document.embed`` inside the same transaction - NEVER publishes directly to
  the broker (closes the dual-write gap).
* **Normalized status**: uses the existing ``DocumentStatus`` enum
  (PROCESSING/INDEXING/INDEXED/READY/FAILED), NOT the legacy
  PARSING/PARSED/EMBEDDING/EMBEDDED literals, so the CHECK constraint (t3)
  does not need widening. The upload service already transitioned
  UPLOADING -> PROCESSING before publishing the parse event, so parse work
  happens while the document is PROCESSING and leaves it PROCESSING.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from copilot.config import settings
from copilot.infrastructure.database.connection import async_session_factory
from copilot.infrastructure.database.models.document import DocumentChunkModel
from copilot.infrastructure.rabbitmq.worker_runtime import (
    ConsumerRunner,
    OutboxRepositoryPort,
    build_next_event,
    build_outbox_repo,
    call_failure_marker,
    delete_chunks_for_version,
    is_version_processable,
    mark_pending_version_failed,
    parse_envelope,
    record_processed_event,
)

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import async_sessionmaker

logger = logging.getLogger(__name__)


class DocumentParseConsumer:
    """Idempotent parse consumer.

    The handler method :meth:`_parse_document` is a plain async function
    taking the decoded envelope dict, so ``t6`` can drive it directly with a
    fake session factory + fake outbox repo + fake storage and assert
    idempotency / stale-version rejection / dedup without a live broker.
    """

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[Any] | None = None,
        outbox_repo_factory: Any = None,
        document_repo_factory: Any = None,
        storage: Any = None,
        connection_factory: Any = None,
        runner: ConsumerRunner | None = None,
        failure_marker: Any = None,
    ) -> None:
        self._session_factory = session_factory or async_session_factory
        # outbox_repo_factory(session) -> OutboxRepositoryPort; defaults to the
        # concrete adapter bound to the SAME session as the chunk writes.
        self._outbox_repo_factory = outbox_repo_factory or build_outbox_repo
        # document_repo_factory(session) -> DocumentRepository; defaults to the
        # concrete adapter bound to the SAME session. Injectable so tests pass
        # an in-memory fake repo.
        self._document_repo_factory = document_repo_factory or _document_repo
        # Injectable storage so tests pass a FakeStorage instead of minio_client.
        self._storage = storage
        self._connection_factory = connection_factory
        self._runner = runner
        # failure_marker(document_id) -> Awaitable; defaults to the real
        # fresh-session FAILED transition. Injectable so tests do not need a
        # real DocumentRepository bound to the fake session.
        self._failure_marker = failure_marker or (
            lambda document_id, document_version, error=None: mark_pending_version_failed(
                self._session_factory,
                self._document_repo_factory,
                document_id,
                document_version,
                error,
            )
        )

    # ------------------------------------------------------------------
    # Storage indirection (so tests inject a fake)
    # ------------------------------------------------------------------
    def _get_storage(self) -> Any:
        if self._storage is not None:
            return self._storage
        from copilot.infrastructure.minio.client import minio_client

        return minio_client

    # ------------------------------------------------------------------
    # Broker lifecycle (delegates to ConsumerRunner)
    # ------------------------------------------------------------------
    async def start(self) -> None:
        runner = self._runner or ConsumerRunner(
            queue_name="document.parse",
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
        """Runner entry point: the runner already decoded the body to a dict."""
        await self._parse_document(envelope)

    # ------------------------------------------------------------------
    # Handler (testable directly)
    # ------------------------------------------------------------------
    async def _parse_document(self, envelope: dict[str, Any]) -> None:
        event = parse_envelope(envelope)
        document_id = event["document_id"]
        event_id = event["event_id"]
        event_version = event["document_version"]
        correlation_id = event.get("correlation_id")
        payload = event.get("payload") or {}
        object_key = str(payload.get("object_key") or "")
        file_type = str(payload.get("file_type") or "")
        logger.info(
            "parse event_id=%s document_id=%s version=%s corr=%s",
            event_id,
            document_id,
            event_version,
            correlation_id,
        )

        async with self._session_factory() as session:
            repo = self._document_repo_factory(session)
            outbox: OutboxRepositoryPort = self._outbox_repo_factory(session)
            try:
                # 1) Dedup: record this event in the SAME transaction. A
                # duplicate redelivery returns False -> ack without re-doing work.
                newly_recorded = await record_processed_event(
                    outbox,
                    event_id,
                    document_id,
                    "document.parse",
                    event_version,
                )
                if not newly_recorded:
                    logger.info(
                        "parse event_id=%s already processed; ack no-op",
                        event_id,
                    )
                    await session.commit()
                    return

                # 2) Stale-version guard: reject a redelivery whose version is
                # older than the current document version. Ack without mutation.
                if not await is_version_processable(repo, outbox, document_id, event_version):
                    logger.warning(
                        "non-pending event event_id=%s document_id=%s event_version=%s; ack without mutation",
                        event_id,
                        document_id,
                        event_version,
                    )
                    await session.commit()
                    return

                # 3) The actual parse work (idempotent: delete + re-insert).
                storage = self._get_storage()
                file_bytes = await storage.download(object_key)

                from copilot.application.document.chunker import build_chunk_specs
                from copilot.application.document.parsers import extract_document

                structured_document = await extract_document(
                    file_bytes,
                    file_type,
                    prefer_pdf_layout=settings.PDF_LAYOUT_PARSER_ENABLED,
                )
                # Tokenization (and first-use tokenizer loading) is CPU/blocking
                # work.  Keep it off the consumer event loop so one large
                # document cannot stall RabbitMQ heartbeats or other handlers.
                specs = await asyncio.to_thread(
                    build_chunk_specs,
                    structured_document,
                    strategy=settings.CHUNKING_STRATEGY,
                    parent_size=settings.PARENT_CHUNK_SIZE,
                    child_size=settings.CHILD_CHUNK_SIZE,
                    child_overlap=settings.CHILD_CHUNK_OVERLAP,
                    semantic_threshold=settings.SEMANTIC_BOUNDARY_THRESHOLD,
                    semantic_min_size=settings.SEMANTIC_MIN_CHUNK_SIZE,
                    hard_max_tokens=settings.CHILD_CHUNK_HARD_MAX,
                    tokenizer_name=settings.CHUNK_TOKENIZER,
                )

                await delete_chunks_for_version(repo, document_id, event_version)
                chunk_ids = [str(uuid4()) for _ in specs]
                parent_ids = {
                    spec.parent_group: chunk_ids[index]
                    for index, spec in enumerate(specs)
                    if spec.chunk_type == "parent" and spec.parent_group is not None
                }
                chunks = [
                    DocumentChunkModel(
                        id=chunk_ids[index],
                        document_id=document_id,
                        chunk_index=index,
                        chunk_text=spec.text,
                        chunk_hash=hashlib.sha256(spec.text.encode("utf-8")).hexdigest(),
                        chunk_type=spec.chunk_type,
                        parent_chunk_id=(
                            parent_ids.get(spec.parent_group)
                            if spec.chunk_type == "child" and spec.parent_group is not None
                            else None
                        ),
                        chunk_strategy=spec.strategy,
                        chunk_metadata=spec.metadata,
                    )
                    for index, spec in enumerate(specs)
                ]
                # The attribute is mapped by the versioned schema.  Assigning
                # it dynamically is harmless during a rolling v1 deployment
                # and lets compatible repository fakes retain version scope.
                for chunk in chunks:
                    chunk.document_version = event_version
                if chunks:
                    await repo.add_chunks(chunks)

                # 4) Status: document is PROCESSING (set by upload); parse work
                # does not advance it - normalize to the existing enum so the
                # CHECK constraint (t3) needs no PARSING/PARSED widening.

                # 5) Transactional next stage: append a NEW outbox event for
                # document.embed inside the SAME transaction. NEVER publish
                # directly to the broker (closes the dual-write gap).
                # A cancellation/failure can land while parsing runs.  Do not
                # leave chunks or enqueue a late next-stage event in that case.
                if not await is_version_processable(repo, outbox, document_id, event_version):
                    await session.rollback()
                    return

                embed_event = build_next_event(
                    document_id=document_id,
                    document_version=event_version,
                    event_type="document.embed",
                    correlation_id=correlation_id,
                    payload={
                        # Parent chunk ids ride along so downstream stages see
                        # the full build; the embed stage skips them (their
                        # vectors are the normalized mean of their children's,
                        # computed at index time) and the index stage indexes
                        # them into the parent collection + ES.
                        "chunk_ids": [str(c.id) for c in chunks],
                        "chunk_strategy": settings.CHUNKING_STRATEGY,
                    },
                )
                await outbox.append(embed_event)

                await session.commit()
                logger.info(
                    "parse complete event_id=%s document_id=%s chunks=%d",
                    event_id,
                    document_id,
                    len(chunks),
                )
            except Exception as exc:
                logger.exception("parse failed event_id=%s document_id=%s", event_id, document_id)
                await session.rollback()
                # Mark FAILED via the guarded transition on a FRESH session so
                # the failure is durable even if the work transaction rolled back.
                await call_failure_marker(
                    self._failure_marker, document_id, event_version, exc
                )
                raise


async def _mark_failed(
    session_factory: async_sessionmaker[Any],
    document_id: str,
    document_version: int = 1,
    error: str | None = None,
) -> None:
    """Backward-compatible, version-guarded failure marker."""
    await mark_pending_version_failed(
        session_factory,
        _document_repo,
        document_id,
        document_version,
        error,
    )


def _document_repo(session: Any) -> Any:
    """Local DocumentRepository accessor bound to the SAME session as outbox.

    Keeps the dedup write + chunk writes + status transition in ONE transaction.
    """
    from copilot.infrastructure.repositories.document import DocumentRepository

    return DocumentRepository(session)


__all__ = ["DocumentParseConsumer"]
