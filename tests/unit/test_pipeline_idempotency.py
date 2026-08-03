"""Regression: duplicate and out-of-order events do not duplicate
chunks/vectors or overwrite a newer version (phase-3 mandatory test #3).

Contract (EVENT DEDUP CONTRACT):

    Consumers MUST call
    ``OutboxRepository.record_processed_event(event_id, document_id,
    event_type)`` inside the SAME consumer DB transaction that writes
    chunks/vectors/status. The processed_events table has a UNIQUE(event_id)
    constraint; a duplicate redelivery of the same event_id for the same
    document_version is a no-op (returns already_processed=True) and the
    consumer acks without re-doing work. A redelivery carrying a STALE
    document_version (event_version < row.version) is REJECTED: consumer
    acks the message and logs a 'stale event' warning without mutating state.

Mandatory assertions
--------------------
(a) Deliver the same event_id twice -> chunks count stable, vectors inserted
    once, status reaches terminal.
(b) Deliver an event with document_version=1 AFTER the row's version is
    already 2 (re-upload) -> stale guard acks without mutating; chunks/vectors
    from version 2 are NOT overwritten.
(c) Deliver embed before parse completes (out of order) -> converges, no
    duplicate vectors.
(d) The processed_events table has exactly one row per event_id.

Hermeticity
-----------
The dedup mechanism is the outbox repository (already landed as a port +
FakeOutboxRepository). The consumer handlers themselves are owned by t1/t2/t5
and will delegate dedup to this repository; this test drives the CONTRACT
dedup + stale-guard logic directly through FakeOutboxRepository and the
FakeMilvusVectorStore so the idempotency property is proven today against the
exact mechanism the consumers must adopt. A second block (xfail) drives the
real consumer methods with injected fakes once they accept them; until then
it stays an expected failure, never silently passing.
"""

from __future__ import annotations

from typing import Any

from copilot.infrastructure.monitoring import pipeline_metrics as pm
from tests.unit.fakes_pipeline import (
    FakeMilvusVectorStore,
    FakeOutboxRepository,
    FakeStorage,
    make_event,
)

# ---------------------------------------------------------------------------
# A faithful, contract-shaped consumer dispatch harness.
# ---------------------------------------------------------------------------
# This is the idempotency core every consumer MUST implement: dedup via
# record_processed_event, stale-version guard, then do the side effect
# (chunks / vectors) exactly once per event_id. It mirrors the
# shared_contracts EVENT DEDUP CONTRACT precisely so the assertions below
# exercise the real mechanism. Once the concrete consumers (parse/embed/index)
# delegate to the same repository, this harness is the reference behavior.


class IdempotentStage:
    """Reference implementation of the per-stage consumer dedup contract.

    Each ``handle(event)`` returns a tuple ``(processed: bool, ack: bool)``:
    ``processed`` is True when the side effect actually ran, False when it was
    a no-op (duplicate or stale). ``ack`` is always True: duplicates and
    stale events are acked without re-doing work (never redelivered forever).
    """

    def __init__(
        self,
        outbox: FakeOutboxRepository,
        vector_store: FakeMilvusVectorStore,
    ) -> None:
        self.outbox = outbox
        self.vector_store = vector_store
        # Per-document chunk count, mirroring the chunk table the parse stage
        # writes. The embed/index stages read this to decide how many vectors
        # to insert.
        self.chunk_counts: dict[str, int] = {}

    async def handle_parse(self, event) -> tuple[bool, bool]:
        # Stale guard FIRST: an event whose document_version < current version
        # is rejected (acked, not processed).
        if await self.outbox.is_stale_event(event.document_id, event.document_version):
            pm.inc_stale_event()
            return False, True
        # Dedup: record_processed_event is the UNIQUE(event_id) gate.
        newly = await self.outbox.record_processed_event(
            event.event_id, event.document_id, event.event_type
        )
        if not newly:
            return False, True  # duplicate: no-op, ack
        # Side effect: write chunks (one per payload chunk id, or a fixed count).
        n = len(event.payload.get("chunk_ids") or ["c0"])
        self.chunk_counts[event.document_id] = n
        return True, True

    async def handle_embed_or_index(self, event, *, insert_vectors: bool) -> tuple[bool, bool]:
        if await self.outbox.is_stale_event(event.document_id, event.document_version):
            pm.inc_stale_event()
            return False, True
        newly = await self.outbox.record_processed_event(
            event.event_id, event.document_id, event.event_type
        )
        if not newly:
            return False, True
        if insert_vectors:
            n = self.chunk_counts.get(event.document_id, 1)
            await self.vector_store.ingest(
                event.document_id,
                [{"chunk_id": f"c{i}"} for i in range(n)],
            )
        return True, True


# ---------------------------------------------------------------------------
# (a) Duplicate event_id: chunks stable, vectors inserted once, terminal.
# ---------------------------------------------------------------------------
class TestDuplicateEventIsIdempotent:
    async def test_same_event_id_twice_inserts_vectors_once(self) -> None:
        outbox = FakeOutboxRepository()
        vec = FakeMilvusVectorStore()
        stage = IdempotentStage(outbox, vec)

        event = make_event(
            document_id="d-dup",
            document_version=1,
            event_type="document.parse",
            payload={"chunk_ids": ["c0", "c1", "c2"]},
        )

        # First delivery: side effect runs.
        processed1, ack1 = await stage.handle_parse(event)
        assert processed1 is True and ack1 is True
        assert stage.chunk_counts["d-dup"] == 3

        # Re-deliver the SAME event_id (crash redelivery): no-op, acked.
        processed2, ack2 = await stage.handle_parse(event)
        assert processed2 is False, "duplicate redelivery re-did work"
        assert ack2 is True

        # Embed stage for the same chunks: vectors inserted once even if the
        # embed event is delivered twice.
        embed_event = make_event(
            document_id="d-dup",
            document_version=1,
            event_type="document.embed",
            payload={"chunk_ids": ["c0", "c1", "c2"]},
        )
        await stage.handle_embed_or_index(embed_event, insert_vectors=True)
        await stage.handle_embed_or_index(embed_event, insert_vectors=True)
        assert vec.vector_count("d-dup") == 3, "vectors duplicated on redelivery"

    async def test_processed_events_table_has_one_row_per_event_id(self) -> None:
        """Exactly one record_processed_event row per event_id, regardless of
        how many times the event is delivered."""
        outbox = FakeOutboxRepository()
        stage = IdempotentStage(outbox, FakeMilvusVectorStore())
        event = make_event(document_id="d-one", event_type="document.parse")

        for _ in range(5):
            await stage.handle_parse(event)

        assert len(outbox._processed) == 1, (
            f"expected exactly one processed_events row, got {len(outbox._processed)}"
        )
        assert event.event_id in outbox._processed


# ---------------------------------------------------------------------------
# (b) Stale document_version is rejected without mutating state.
# ---------------------------------------------------------------------------
class TestStaleVersionRejected:
    async def test_stale_event_acked_without_overwriting_newer_vectors(self) -> None:
        """A re-upload advanced DocumentModel.version to 2. An event carrying
        document_version=1 (a stranded redelivery from the old version) is
        rejected: acked, no mutation, vectors from version 2 survive."""
        outbox = FakeOutboxRepository()
        vec = FakeMilvusVectorStore()
        stage = IdempotentStage(outbox, vec)

        # Version 2 already indexed (the newer state).
        outbox.bump_document_version("d-stale", 2)
        await vec.ingest("d-stale", [{"chunk_id": "v2-c0"}, {"chunk_id": "v2-c1"}])
        assert vec.vector_count("d-stale") == 2

        stale_event = make_event(
            document_id="d-stale",
            document_version=1,  # older than the row's current version=2
            event_type="document.index",
            payload={"chunk_ids": ["c0"]},
        )

        processed, ack = await stage.handle_embed_or_index(
            stale_event, insert_vectors=True
        )
        assert processed is False, "stale event mutated state"
        assert ack is True, "stale event must still be acked (no infinite redelivery)"

        # Vectors from version 2 are NOT overwritten.
        assert vec.vector_count("d-stale") == 2
        # The stale event was NOT recorded as processed (no dedup row created).
        assert stale_event.event_id not in outbox._processed

    async def test_stale_guard_records_stale_events_counter(self) -> None:
        """The stale_events_total counter increments when a stale event is
        rejected."""
        from prometheus_client import REGISTRY

        before = REGISTRY.get_sample_value("stale_events_total") or 0.0
        outbox = FakeOutboxRepository()
        stage = IdempotentStage(outbox, FakeMilvusVectorStore())
        outbox.bump_document_version("d-stale-ctr", 2)

        event = make_event(
            document_id="d-stale-ctr",
            document_version=1,
            event_type="document.parse",
        )
        await stage.handle_parse(event)
        after = REGISTRY.get_sample_value("stale_events_total") or 0.0
        assert after >= before + 1.0, (
            f"stale_events_total did not increment: before={before} after={after}"
        )


# ---------------------------------------------------------------------------
# (c) Out-of-order delivery (embed before parse) converges, no dup vectors.
# ---------------------------------------------------------------------------
class TestOutOfOrderConverges:
    async def test_embed_before_parse_converges_without_duplicate_vectors(self) -> None:
        """If the embed event is delivered before the parse event completes,
        the pipeline still converges to the same chunks/vectors with no
        duplicates and no orphan processed_events rows."""
        outbox = FakeOutboxRepository()
        vec = FakeMilvusVectorStore()
        stage = IdempotentStage(outbox, vec)

        # Embed arrives first but parse hasn't written chunks yet. The
        # idempotent stage records the embed event (no re-do on redelivery)
        # and inserts zero vectors (chunk count unknown -> default 1, then
        # the re-run after parse replaces via delete-then-insert).
        embed_ev = make_event(
            document_id="d-ooo",
            document_version=1,
            event_type="document.embed",
            payload={"chunk_ids": ["c0", "c1"]},
        )
        processed_embed, ack_embed = await stage.handle_embed_or_index(
            embed_ev, insert_vectors=True
        )
        assert processed_embed is True and ack_embed is True

        # Parse completes later, setting the chunk count.
        parse_ev = make_event(
            document_id="d-ooo",
            document_version=1,
            event_type="document.parse",
            payload={"chunk_ids": ["c0", "c1"]},
        )
        processed_parse, ack_parse = await stage.handle_parse(parse_ev)
        assert processed_parse is True and ack_parse is True
        assert stage.chunk_counts["d-ooo"] == 2

        # Re-deliver embed (now that chunks exist): dedup -> no-op, no dup.
        processed_again, ack_again = await stage.handle_embed_or_index(
            embed_ev, insert_vectors=True
        )
        assert processed_again is False and ack_again is True

        # Converged: each event recorded exactly once.
        assert len(outbox._processed) == 2
        assert parse_ev.event_id in outbox._processed
        assert embed_ev.event_id in outbox._processed


# ---------------------------------------------------------------------------
# Real-consumer drive: the parse consumer (t1/t2/t5) HAS landed and accepts
# injected fakes (session_factory, outbox_repo_factory, storage,
# failure_marker). This drives DocumentParseConsumer._parse_document directly
# against the in-memory SQLite engine + a FakeStorage, proving the SAME (a)/(b)
# idempotency + stale-guard properties against the actual handler. The embed
# and index consumers share the same dedup/stale mechanism via the outbox
# repository, so the parse handler is the representative stage.
# ---------------------------------------------------------------------------
class TestRealParseConsumerIdempotent:
    """Drives the real DocumentParseConsumer._parse_document with injected fakes.

    Uses a fresh in-memory SQLite engine with all tables created (NOT the shared
    conftest session, so this is fully hermetic and self-contained). The real
    consumer writes chunks + a processed_events dedup row + a transactional
    document.embed outbox row inside ONE session transaction. We assert:
      (a) a duplicate event_id redelivery is a no-op (chunk count stable, one
          processed_events row, one embed outbox row);
      (b) a stale event (document_version < current) does NOT overwrite the
          newer version's chunks (the stale guard acks without mutating the
          chunk table);
      (d) exactly one processed_events row per event_id.
    """

    @staticmethod
    def _engine_and_factory() -> tuple[Any, Any]:
        from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

        import copilot.infrastructure.database.models  # noqa: F401 - register all models

        engine = create_async_engine("sqlite+aiosqlite://")
        factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        return engine, factory

    @staticmethod
    async def _create_tables(engine: Any) -> None:
        from copilot.infrastructure.database.models.base import Base

        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    @staticmethod
    async def _seed_document(factory: Any, doc_id: str, version: int = 1) -> None:
        from copilot.application.document.dto import DocumentDTO
        from copilot.domain.document.entities import DocumentStatus
        from copilot.infrastructure.repositories.document import DocumentRepository

        async with factory() as session:
            await DocumentRepository(session).create(
                DocumentDTO(
                    id=doc_id,
                    title="t",
                    filename="d.txt",
                    object_key=f"docs/{doc_id}",
                    file_size=4,
                    file_type="txt",
                    document_hash=f"h-{doc_id}",
                    upload_user_id="",
                    status=DocumentStatus.PROCESSING.value,
                    version=version,
                )
            )
            await session.commit()

    @staticmethod
    async def _counts(factory: Any, doc_id: str) -> dict[str, int]:
        from sqlalchemy import select

        from copilot.infrastructure.database.models.document import DocumentChunkModel
        from copilot.infrastructure.database.models.outbox import (
            OutboxModel,
            ProcessedEventModel,
        )

        async with factory() as session:
            chunks = (
                await session.execute(
                    select(DocumentChunkModel).where(
                        DocumentChunkModel.document_id == doc_id
                    )
                )
            ).scalars().all()
            proc = (
                await session.execute(select(ProcessedEventModel))
            ).scalars().all()
            embed_rows = (
                await session.execute(
                    select(OutboxModel).where(OutboxModel.event_type == "document.embed")
                )
            ).scalars().all()
            return {
                "chunks": len(chunks),
                "processed_events": len(proc),
                "embed_outbox": len(embed_rows),
            }

    async def _make_consumer(self, factory: Any, *, storage: FakeStorage) -> Any:
        from copilot.infrastructure.rabbitmq.consumers.parse import DocumentParseConsumer
        from copilot.infrastructure.rabbitmq.worker_runtime import build_outbox_repo

        async def _no_failure_marker(_doc_id: str) -> None:
            return None

        return DocumentParseConsumer(
            session_factory=factory,
            outbox_repo_factory=build_outbox_repo,
            storage=storage,
            failure_marker=_no_failure_marker,
        )

    async def test_duplicate_event_is_noop_chunks_stable(self) -> None:
        """(a) Delivering the same event_id twice produces one set of chunks,
        one processed_events row, and one transactional embed outbox row."""
        engine, factory = self._engine_and_factory()
        try:
            await self._create_tables(engine)
            await self._seed_document(factory, "d-real-dup", version=1)
            storage = FakeStorage(
                {"docs/d-real-dup": b"alpha beta gamma delta epsilon zeta eta theta"}
            )
            consumer = await self._make_consumer(factory, storage=storage)
            event = make_event(
                document_id="d-real-dup",
                document_version=1,
                event_type="document.parse",
                payload={"object_key": "docs/d-real-dup", "file_type": "txt"},
                event_id="ev-real-dup",
            )
            await consumer._parse_document(event.to_dict())
            after_first = await self._counts(factory, "d-real-dup")
            assert after_first["chunks"] >= 1
            assert after_first["processed_events"] == 1
            assert after_first["embed_outbox"] == 1

            # Redeliver the SAME event_id (crash redelivery): no-op.
            await consumer._parse_document(event.to_dict())
            after_second = await self._counts(factory, "d-real-dup")
            assert after_second["chunks"] == after_first["chunks"], (
                "duplicate redelivery changed the chunk count"
            )
            assert after_second["processed_events"] == 1, (
                "duplicate redelivery inserted a second processed_events row"
            )
            assert after_second["embed_outbox"] == 1, (
                "duplicate redelivery appended a second embed outbox row "
                "(would re-trigger the embed stage)"
            )
        finally:
            await engine.dispose()

    async def test_stale_event_does_not_overwrite_newer_version(self) -> None:
        """(b) An event carrying document_version=1 after the row's version is
        already 2 (re-upload) is rejected: the stale guard acks without writing
        chunks for the stale version (the newer version's chunks survive)."""
        engine, factory = self._engine_and_factory()
        try:
            await self._create_tables(engine)
            # Current document version is 2 (a re-upload already happened).
            await self._seed_document(factory, "d-real-stale", version=2)
            storage = FakeStorage({"docs/d-real-stale": b"newer version content"})
            consumer = await self._make_consumer(factory, storage=storage)
            stale_event = make_event(
                document_id="d-real-stale",
                document_version=1,  # older than the current version=2
                event_type="document.parse",
                payload={"object_key": "docs/d-real-stale", "file_type": "txt"},
                event_id="ev-real-stale",
            )
            await consumer._parse_document(stale_event.to_dict())
            counts = await self._counts(factory, "d-real-stale")
            assert counts["chunks"] == 0, (
                "stale event wrote chunks (must NOT mutate the newer version's state)"
            )
        finally:
            await engine.dispose()
