"""Unit tests for the idempotent, version-guarded parse/embed/index consumers.

These tests exercise the *handler* logic directly (no live RabbitMQ, no
MinIO/Redis/Milvus, no BGE model server) by injecting fakes for every
infrastructure dependency the consumers depend on:

* ``FakeRepo``    - in-memory document/chunk repository standing in for
  :class:`DocumentRepository`.
* ``FakeStorage`` - object-storage fake (``download``).
* ``FakeEmbedder`` - deterministic BGE replacement (``aembed_documents``).
* ``FakeCache``   - Redis embedding-cache fake.
* ``FakeIngestor`` - Milvus/LlamaIndex ingest fake recording delete + ingest.
* ``FakeOutbox``  - outbox repo recording ``record_processed_event`` /
  ``is_stale_event`` / ``append`` (the canonical port surface; completion is
  signaled by the ``record_processed_event`` insert, not a separate
  ``mark_completed``) and returning the dedup + stale results the tests need.

The consumers are constructed with these fakes and driven via their plain
``_parse_document`` / ``_generate_embeddings`` / ``_build_index`` methods -
exactly the surface the phase-3 ``t6`` idempotency regression tests target.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest

from copilot.infrastructure.rabbitmq.consumers.embedding import EmbeddingConsumer
from copilot.infrastructure.rabbitmq.consumers.index import IndexConsumer
from copilot.infrastructure.rabbitmq.consumers.knowledge_gap import (
    KnowledgeGapReevaluationConsumer,
)
from copilot.infrastructure.rabbitmq.consumers.parse import DocumentParseConsumer
from copilot.infrastructure.rabbitmq.worker_runtime import (
    bounded_backoff_delay,
    parse_envelope,
)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
class FakeChunk:
    def __init__(self, chunk_id: str, document_id: str, index: int, text: str) -> None:
        self.id = chunk_id
        self.document_id = document_id
        self.chunk_index = index
        self.chunk_text = text
        import hashlib

        self.chunk_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()


class FakeRepo:
    """In-memory DocumentRepository stand-in.

    Records every mutating call so tests can assert idempotent convergence
    (delete + re-insert yields the same chunk set) and guarded transitions.
    """

    def __init__(self) -> None:
        self.status: str = "PROCESSING"
        self.version: int = 1
        self.chunks: list[FakeChunk] = []
        self.transitions: list[tuple[str, str]] = []
        self.deleted_calls: list[str] = []
        self.doc_present: bool = True

    async def delete_chunks(self, document_id: str) -> None:
        self.deleted_calls.append(document_id)
        self.chunks = []

    async def add_chunks(self, chunks: list[Any]) -> None:
        self.chunks.extend(chunks)

    async def get_chunks(self, document_id: str) -> list[Any]:
        return list(self.chunks)

    async def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[Any]:
        return [c for c in self.chunks if str(c.id) in set(chunk_ids)]

    async def get_by_id_with_acl(self, document_id: str) -> Any:
        if not self.doc_present:
            return None

        # Return a simple object exposing the attrs ingest needs.
        class _Doc:
            def __init__(self, did: str) -> None:
                self.id = did
                self.title = "t"
                self.tenant_id = "default"

        return _Doc(document_id)

    async def update_status_transitioned(self, document_id: str, target: Any) -> None:
        target_val = target.value if hasattr(target, "value") else str(target)
        self.transitions.append((self.status, target_val))
        self.status = target_val


class VersionedRepo(FakeRepo):
    """Pending/active version fake matching the version repository contract."""

    def __init__(self, *, pending_version: int | None = 2, active_version: int = 1) -> None:
        super().__init__()
        self.pending_version = pending_version
        self.active_version = active_version
        self.version_status = "PROCESSING"
        self.version_errors: list[str | None] = []
        self.activated: list[int] = []

    async def is_version_processable(self, document_id: str, version: int) -> bool:
        return self.pending_version == version and self.version_status not in {
            "FAILED",
            "CANCELLED",
        }

    async def delete_chunks(
        self, document_id: str, document_version: int | None = None
    ) -> None:
        assert document_version is not None
        self.deleted_calls.append(f"{document_id}:v{document_version}")
        self.chunks = [
            chunk
            for chunk in self.chunks
            if int(getattr(chunk, "document_version", 1)) != document_version
        ]

    async def get_chunks_for_version(
        self, document_id: str, version: int
    ) -> list[Any]:
        return [
            chunk
            for chunk in self.chunks
            if chunk.document_id == document_id
            and int(getattr(chunk, "document_version", 1)) == version
        ]

    async def update_version_status(
        self,
        document_id: str,
        version: int,
        status: Any,
        *,
        error: str | None = None,
    ) -> None:
        assert self.pending_version == version
        value = status.value if hasattr(status, "value") else str(status)
        self.version_status = value
        self.version_errors.append(error)

    async def activate_version(self, document_id: str, version: int) -> None:
        assert self.pending_version == version
        assert self.version_status == "INDEXED"
        self.active_version = version
        self.pending_version = None
        self.version_status = "INDEXED"
        self.activated.append(version)


class FakeStorage:
    def __init__(self, data: bytes = b"hello world") -> None:
        self.data = data
        self.download_calls: list[str] = []

    async def download(self, object_key: str) -> bytes:
        self.download_calls.append(object_key)
        return self.data


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def __call__(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        # Deterministic embedding: a length-3 vector per text.
        return [[float(len(t)), float(sum(ord(c) for c in t)), 0.0] for t in texts]


class FakeCache:
    def __init__(self) -> None:
        self.store: dict[str, list[float]] = {}

    async def get_embedding(self, chunk_hash: str) -> list[float] | None:
        return self.store.get(chunk_hash)

    async def set_embedding(self, chunk_hash: str, embedding: list[float]) -> None:
        self.store[chunk_hash] = embedding


class FakeIngestor:
    def __init__(self) -> None:
        self.deleted: list[str] = []
        self.ingested: list[Any] = []
        self.parent_deleted: list[tuple[str, int]] = []
        self.parents_ingested: list[Any] = []

    async def delete_document_from_stores(self, document_id: str) -> None:
        self.deleted.append(document_id)

    async def delete_parent_document_version(
        self, document_id: str, document_version: int
    ) -> None:
        self.parent_deleted.append((document_id, document_version))

    @staticmethod
    def parent_mean_embeddings(
        chunks: list[Any], embeddings: dict[str, list[float]]
    ) -> dict[str, list[float]]:
        from copilot.infrastructure.llamaindex.ingest import parent_mean_embeddings

        return parent_mean_embeddings(chunks, embeddings)

    def build_text_nodes(self, chunks: list[Any], document: Any, embeddings: dict[str, list[float]]) -> list[Any]:
        return [(str(c.id), embeddings.get(str(c.id))) for c in chunks]

    def build_parent_text_nodes(
        self,
        parent_chunks: list[Any],
        document: Any,
        parent_embeddings: dict[str, list[float]],
    ) -> list[Any]:
        return [(str(c.id), parent_embeddings.get(str(c.id))) for c in parent_chunks]

    async def ingest_nodes(self, nodes: list[Any]) -> None:
        self.ingested.extend(nodes)

    async def ingest_parent_nodes(self, nodes: list[Any]) -> None:
        self.parents_ingested.extend(nodes)


class VersionedIngestor(FakeIngestor):
    def __init__(self) -> None:
        super().__init__()
        self.deleted_versions: list[tuple[str, int]] = []

    async def delete_document_version_from_stores(
        self, document_id: str, document_version: int
    ) -> None:
        self.deleted_versions.append((document_id, document_version))


class FakeEsPipeline:
    """Lexical-leg (ES) double: records writes/deletes, never touches network."""

    def __init__(self) -> None:
        self.indexed: list[Any] = []
        self.deleted_versions: list[tuple[str, int]] = []

    async def es_index_nodes(self, nodes: list[Any]) -> None:
        self.indexed.extend(nodes)

    async def es_delete_document_version(
        self, document_id: str, document_version: int
    ) -> None:
        self.deleted_versions.append((document_id, document_version))


class FakeOutbox:
    """Fake outbox repo: controllable dedup + stale results + call log.

    Reconciled to the canonical phase-3 outbox contract (planner shared
    contracts + t1/t4/t6): a COMPLETED event is signaled by the
    ``record_processed_event`` insert (the processed_events row), NOT by a
    separate ``mark_completed`` method - the port deliberately does not expose
    one. Completion is therefore observed via ``recorded`` (the
    record_processed_event call log), and the terminal index stage does NOT
    append a next-stage event. ``mark_completed`` is kept as a no-op shim so
    any stray older call site is tolerated, but no consumer calls it.
    """

    def __init__(self, *, stale: bool = False) -> None:
        self._stale = stale
        self._processed: set[str] = set()
        self.appended: list[Any] = []
        self.recorded: list[tuple[str, str, str]] = []
        # Kept for backward compatibility with older draft call sites; the
        # canonical contract never appends to it.
        self.completed: list[str] = []

    async def append(self, event: Any) -> None:
        self.appended.append(event)

    async def record_processed_event(self, event_id: str, document_id: str, event_type: str) -> bool:
        if event_id in self._processed:
            return False
        self._processed.add(event_id)
        self.recorded.append((event_id, document_id, event_type))
        return True

    async def is_stale_event(self, document_id: str, event_version: int) -> bool:
        return self._stale

    async def mark_completed(self, event_id: str) -> None:
        # No-op: the canonical contract signals completion via the
        # record_processed_event insert above, not a separate transition.
        return None


class FakeSessionFactory:
    """Yields a fake session whose repo/outbox are shared for one txn."""

    def __init__(self, repo: FakeRepo, outbox: FakeOutbox) -> None:
        self.repo = repo
        self.outbox = outbox
        self.commits = 0
        self.rollbacks = 0

    def __call__(self) -> Any:
        outer = self

        class _Session:
            async def __aenter__(self) -> Any:  # noqa: N805
                return self

            async def __aexit__(self, *exc: Any) -> None:  # noqa: N805
                return None

            async def commit(self) -> None:  # noqa: N805
                outer.commits += 1

            async def rollback(self) -> None:  # noqa: N805
                outer.rollbacks += 1

        return _Session()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _envelope(
    *,
    event_id: str | None = None,
    document_id: str = "doc-1",
    document_version: int = 1,
    event_type: str = "document.parse",
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "event_id": event_id or str(uuid4()),
        "document_id": document_id,
        "document_version": document_version,
        "event_type": event_type,
        "occurred_at": "2026-07-16T00:00:00+00:00",
        "correlation_id": "corr-1",
        "payload": payload or {},
    }


def _versioned_chunk(
    chunk_id: str, document_id: str, version: int, index: int, text: str
) -> FakeChunk:
    chunk = FakeChunk(chunk_id, document_id, index, text)
    chunk.document_version = version
    return chunk


def _make_parse_consumer(
    repo: FakeRepo,
    outbox: FakeOutbox,
    storage: FakeStorage,
    failure_marker: Any | None = None,
) -> DocumentParseConsumer:
    factory = FakeSessionFactory(repo, outbox)
    if failure_marker is None:

        async def _default_marker(document_id: str) -> None:
            await repo.update_status_transitioned(document_id, "FAILED")

        failure_marker = _default_marker
    return DocumentParseConsumer(
        session_factory=factory,
        outbox_repo_factory=lambda session: outbox,
        document_repo_factory=lambda session: repo,
        storage=storage,
        failure_marker=failure_marker,
    )


def _make_embed_consumer(
    repo: FakeRepo,
    outbox: FakeOutbox,
    embedder: FakeEmbedder,
    cache: FakeCache,
    failure_marker: Any | None = None,
) -> EmbeddingConsumer:
    factory = FakeSessionFactory(repo, outbox)
    if failure_marker is None:

        async def _default_marker(document_id: str) -> None:
            await repo.update_status_transitioned(document_id, "FAILED")

        failure_marker = _default_marker
    return EmbeddingConsumer(
        session_factory=factory,
        outbox_repo_factory=lambda session: outbox,
        document_repo_factory=lambda session: repo,
        embedder=embedder,
        cache=cache,
        failure_marker=failure_marker,
    )


def _make_index_consumer(
    repo: FakeRepo,
    outbox: FakeOutbox,
    embedder: FakeEmbedder,
    cache: FakeCache,
    ingestor: FakeIngestor,
    failure_marker: Any | None = None,
    gap_repo: Any | None = None,
) -> IndexConsumer:
    factory = FakeSessionFactory(repo, outbox)

    class _NoWaitingGaps:
        async def waiting_for_document(self, document_id: str, document_version: int) -> list[Any]:
            return []

    resolved_gap_repo = gap_repo or _NoWaitingGaps()
    if failure_marker is None:

        async def _default_marker(document_id: str) -> None:
            await repo.update_status_transitioned(document_id, "FAILED")

        failure_marker = _default_marker
    return IndexConsumer(
        session_factory=factory,
        outbox_repo_factory=lambda session: outbox,
        document_repo_factory=lambda session: repo,
        gap_repo_factory=lambda session: resolved_gap_repo,
        embedder=embedder,
        cache=cache,
        ingestor=ingestor,
        es_pipeline=FakeEsPipeline(),
        failure_marker=failure_marker,
    )


# ---------------------------------------------------------------------------
# parse_envelope helper
# ---------------------------------------------------------------------------
def test_parse_envelope_accepts_dict() -> None:
    env = _envelope()
    parsed = parse_envelope(env)
    assert parsed["event_id"] == env["event_id"]
    assert parsed["document_version"] == 1


def test_parse_envelope_rejects_missing_fields() -> None:
    with pytest.raises(ValueError, match="missing required fields"):
        parse_envelope({"event_id": "x"})


def test_parse_envelope_accepts_to_dict_object() -> None:
    class DocEvent:
        def to_dict(self) -> dict[str, Any]:
            return _envelope(event_id="from-obj")

    parsed = parse_envelope(DocEvent())
    assert parsed["event_id"] == "from-obj"


def test_bounded_backoff_is_monotonic_and_capped() -> None:
    # base=1.0, cap=30.0 in defaults.
    delays = [bounded_backoff_delay(i) for i in range(10)]
    assert delays[0] == 1.0
    assert all(delays[i] <= delays[i + 1] + 1e-9 for i in range(len(delays) - 1))
    assert all(d <= 30.0 for d in delays)


# ---------------------------------------------------------------------------
# Parse consumer
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_parse_inserts_chunks_and_appends_embed_outbox_event() -> None:
    repo = FakeRepo()
    outbox = FakeOutbox()
    storage = FakeStorage(b"line one. line two.")
    consumer = _make_parse_consumer(repo, outbox, storage)

    env = _envelope(
        payload={"object_key": "obj-1", "file_type": "txt"},
    )
    await consumer._parse_document(env)

    # Idempotent delete + re-insert happened once.
    assert repo.deleted_calls == ["doc-1"]
    assert len(repo.chunks) >= 1
    # Next stage appended to the outbox (NOT published directly).
    assert len(outbox.appended) == 1
    appended = outbox.appended[0]
    # The appended event carries the canonical next-stage type + chunk_ids.
    # It may be a DocumentEvent (if t1 landed) or a dict fallback.
    payload = appended if isinstance(appended, dict) else appended.to_dict()
    assert payload["event_type"] == "document.embed"
    assert payload["document_version"] == 1
    assert "chunk_ids" in payload["payload"]
    # Parents ride along so the index stage can index them (embed skips them).
    assert payload["payload"]["chunk_ids"] == [str(c.id) for c in repo.chunks]
    assert any(c.chunk_type == "parent" for c in repo.chunks)


@pytest.mark.asyncio
async def test_parse_duplicate_event_is_noop() -> None:
    repo = FakeRepo()
    outbox = FakeOutbox()
    storage = FakeStorage(b"hello")
    consumer = _make_parse_consumer(repo, outbox, storage)

    env = _envelope(event_id="dup-1", payload={"object_key": "o", "file_type": "txt"})
    await consumer._parse_document(env)
    first_chunk_count = len(repo.chunks)

    # Second delivery of the same event_id -> dedup no-op.
    await consumer._parse_document(env)

    # No new delete/download/insert/outbox-append on the duplicate.
    assert repo.deleted_calls == ["doc-1"]  # only the first run
    assert len(repo.chunks) == first_chunk_count
    assert storage.download_calls == ["o"]
    assert len(outbox.appended) == 1


@pytest.mark.asyncio
async def test_parse_stale_event_acks_without_mutation() -> None:
    repo = FakeRepo()
    outbox = FakeOutbox(stale=True)
    storage = FakeStorage(b"hello")
    consumer = _make_parse_consumer(repo, outbox, storage)

    env = _envelope(document_version=1, payload={"object_key": "o", "file_type": "txt"})
    await consumer._parse_document(env)

    # Stale -> no parse work, no outbox append, no chunks.
    assert repo.deleted_calls == []
    assert repo.chunks == []
    assert outbox.appended == []
    # The event WAS recorded as processed (dedup) before the stale check.
    assert len(outbox.recorded) == 1


@pytest.mark.asyncio
async def test_parse_redelivery_converges_on_same_chunks() -> None:
    """A re-delivery of a NEW event_id (after a crash) re-inserts the same
    chunk set: delete + re-insert is idempotent w.r.t. the chunk index set."""
    repo = FakeRepo()
    outbox = FakeOutbox()
    storage = FakeStorage(b"alpha. beta. gamma.")
    consumer = _make_parse_consumer(repo, outbox, storage)

    env1 = _envelope(event_id="e-1", payload={"object_key": "o", "file_type": "txt"})
    await consumer._parse_document(env1)
    # Simulate a crash: pretend the first run did not persist processed_events
    # so the same document is re-parsed under a new event_id.
    outbox._processed.discard("e-1")
    env2 = _envelope(event_id="e-2", payload={"object_key": "o", "file_type": "txt"})
    await consumer._parse_document(env2)

    # Two delete + two insert cycles, but the final chunk count equals one run
    # (delete clears before re-insert each time).
    assert repo.deleted_calls == ["doc-1", "doc-1"]
    # The final chunk set has the same indices as a single run would.
    indices = sorted(c.chunk_index for c in repo.chunks)
    assert indices == list(range(len(indices)))


@pytest.mark.asyncio
async def test_parse_v2_replaces_only_pending_chunks_and_preserves_active_v1() -> None:
    repo = VersionedRepo()
    active_chunk = _versioned_chunk("active-c1", "doc-1", 1, 0, "active")
    obsolete_pending = _versioned_chunk("pending-c1", "doc-1", 2, 0, "obsolete")
    repo.chunks = [active_chunk, obsolete_pending]
    outbox = FakeOutbox()
    consumer = _make_parse_consumer(repo, outbox, FakeStorage(b"replacement text"))

    await consumer._parse_document(
        _envelope(
            event_id="parse-v2",
            document_version=2,
            payload={"object_key": "v2", "file_type": "txt"},
        )
    )

    assert repo.deleted_calls == ["doc-1:v2"]
    assert active_chunk in repo.chunks
    assert obsolete_pending not in repo.chunks
    assert all(
        int(getattr(chunk, "document_version", 0)) == 2
        for chunk in repo.chunks
        if chunk is not active_chunk
    )


# ---------------------------------------------------------------------------
# Embed consumer
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_embed_caches_embeddings_and_appends_index_outbox_event() -> None:
    repo = FakeRepo()
    repo.chunks = [FakeChunk("c1", "doc-1", 0, "hello"), FakeChunk("c2", "doc-1", 1, "world")]
    outbox = FakeOutbox()
    embedder = FakeEmbedder()
    cache = FakeCache()
    consumer = _make_embed_consumer(repo, outbox, embedder, cache)

    env = _envelope(
        event_id="emb-1",
        event_type="document.embed",
        payload={"chunk_ids": ["c1", "c2"]},
    )
    await consumer._generate_embeddings(env)

    assert embedder.calls == [["hello", "world"]]
    assert set(cache.store.keys()) == {repo.chunks[0].chunk_hash, repo.chunks[1].chunk_hash}
    assert len(outbox.appended) == 1
    appended = outbox.appended[0]
    payload = appended if isinstance(appended, dict) else appended.to_dict()
    assert payload["event_type"] == "document.index"
    assert payload["payload"]["chunk_ids"] == ["c1", "c2"]


@pytest.mark.asyncio
async def test_embed_duplicate_event_is_noop() -> None:
    repo = FakeRepo()
    repo.chunks = [FakeChunk("c1", "doc-1", 0, "hello")]
    outbox = FakeOutbox()
    embedder = FakeEmbedder()
    cache = FakeCache()
    consumer = _make_embed_consumer(repo, outbox, embedder, cache)

    env = _envelope(
        event_id="emb-dup",
        event_type="document.embed",
        payload={"chunk_ids": ["c1"]},
    )
    await consumer._generate_embeddings(env)
    await consumer._generate_embeddings(env)  # duplicate

    # Embedder ran once; one outbox append; one cache write.
    assert len(embedder.calls) == 1
    assert len(outbox.appended) == 1


@pytest.mark.asyncio
async def test_embed_stale_event_acks_without_work() -> None:
    repo = FakeRepo()
    repo.chunks = [FakeChunk("c1", "doc-1", 0, "hello")]
    outbox = FakeOutbox(stale=True)
    embedder = FakeEmbedder()
    cache = FakeCache()
    consumer = _make_embed_consumer(repo, outbox, embedder, cache)

    env = _envelope(
        event_id="emb-stale",
        event_type="document.embed",
        payload={"chunk_ids": ["c1"]},
    )
    await consumer._generate_embeddings(env)

    assert embedder.calls == []
    assert outbox.appended == []
    assert cache.store == {}


@pytest.mark.asyncio
async def test_embed_rerun_rewrites_same_cached_embeddings() -> None:
    """Idempotency: re-running embed over the same chunk_ids rewrites the same
    cached embeddings (keyed by chunk_hash). No duplicate vectors because
    the index consumer delete-then-inserts."""
    repo = FakeRepo()
    repo.chunks = [FakeChunk("c1", "doc-1", 0, "hello")]
    outbox_a = FakeOutbox()
    embedder = FakeEmbedder()
    cache = FakeCache()
    consumer = _make_embed_consumer(repo, outbox_a, embedder, cache)

    env1 = _envelope(event_id="e1", event_type="document.embed", payload={"chunk_ids": ["c1"]})
    await consumer._generate_embeddings(env1)
    cached_first = dict(cache.store)

    # New event_id (e.g. after a crash) re-runs embed.
    outbox_b = FakeOutbox()
    consumer2 = _make_embed_consumer(repo, outbox_b, embedder, cache)
    env2 = _envelope(event_id="e2", event_type="document.embed", payload={"chunk_ids": ["c1"]})
    await consumer2._generate_embeddings(env2)

    # Same embeddings keyed by chunk_hash (idempotent cache overwrite).
    assert cache.store == cached_first


@pytest.mark.asyncio
async def test_embed_rejects_chunk_from_another_version() -> None:
    repo = VersionedRepo()
    repo.chunks = [_versioned_chunk("v1-c1", "doc-1", 1, 0, "old")]
    outbox = FakeOutbox()
    embedder = FakeEmbedder()
    factory = FakeSessionFactory(repo, outbox)
    consumer = EmbeddingConsumer(
        session_factory=factory,
        outbox_repo_factory=lambda session: outbox,
        document_repo_factory=lambda session: repo,
        embedder=embedder,
        cache=FakeCache(),
    )

    with pytest.raises(ValueError, match="belongs to version 1, not 2"):
        await consumer._generate_embeddings(
            _envelope(
                event_id="embed-cross-version",
                document_version=2,
                event_type="document.embed",
                payload={"chunk_ids": ["v1-c1"]},
            )
        )

    assert embedder.calls == []
    assert outbox.appended == []
    assert repo.active_version == 1
    assert repo.version_status == "FAILED"


# ---------------------------------------------------------------------------
# Index consumer
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_index_transitions_to_indexed_and_marks_completed() -> None:
    repo = FakeRepo()
    repo.chunks = [FakeChunk("c1", "doc-1", 0, "hello")]
    outbox = FakeOutbox()
    embedder = FakeEmbedder()
    cache = FakeCache()
    ingestor = FakeIngestor()
    consumer = _make_index_consumer(repo, outbox, embedder, cache, ingestor)

    env = _envelope(
        event_id="idx-1",
        event_type="document.index",
        payload={"chunk_ids": ["c1"]},
    )
    await consumer._build_index(env)

    # Guarded transitions: PROCESSING -> INDEXING -> INDEXED.
    assert repo.transitions == [("PROCESSING", "INDEXING"), ("INDEXING", "INDEXED")]
    # Idempotent vector write: delete then ingest.
    assert ingestor.deleted == ["doc-1"]
    assert len(ingestor.ingested) == 1
    # Terminal stage: no next-stage publish; completion is the
    # record_processed_event insert (processed_events row), not a separate
    # outbox transition.
    assert outbox.recorded == [("idx-1", "doc-1", "document.index")]
    assert outbox.appended == []


@pytest.mark.asyncio
async def test_index_completion_enqueues_waiting_gap_regression() -> None:
    repo = FakeRepo()
    repo.chunks = [FakeChunk("c1", "doc-1", 0, "hello")]
    outbox = FakeOutbox()

    class _Gap:
        id = "gap-1"
        verification_requested_by = "operator-1"

    class _WaitingGapRepo:
        def __init__(self) -> None:
            self.queued: list[str] = []

        async def waiting_for_document(self, document_id: str, document_version: int) -> list[Any]:
            assert (document_id, document_version) == ("doc-1", 1)
            return [_Gap()]

        async def mark_reevaluation_queued(self, gap: Any, document_version: int) -> None:
            assert document_version == 1
            self.queued.append(gap.id)

    gap_repo = _WaitingGapRepo()
    consumer = _make_index_consumer(
        repo,
        outbox,
        FakeEmbedder(),
        FakeCache(),
        FakeIngestor(),
        gap_repo=gap_repo,
    )
    await consumer._build_index(
        _envelope(
            event_id="idx-gap",
            event_type="document.index",
            payload={"chunk_ids": ["c1"]},
        )
    )

    assert gap_repo.queued == ["gap-1"]
    assert len(outbox.appended) == 1
    event = outbox.appended[0]
    assert event.event_type == "knowledge_gap.reverify"
    assert event.payload == {
        "gap_id": "gap-1",
        "requested_by": "operator-1",
    }


@pytest.mark.asyncio
async def test_index_duplicate_event_is_noop() -> None:
    repo = FakeRepo()
    repo.chunks = [FakeChunk("c1", "doc-1", 0, "hello")]
    outbox = FakeOutbox()
    embedder = FakeEmbedder()
    cache = FakeCache()
    ingestor = FakeIngestor()
    consumer = _make_index_consumer(repo, outbox, embedder, cache, ingestor)

    env = _envelope(
        event_id="idx-dup",
        event_type="document.index",
        payload={"chunk_ids": ["c1"]},
    )
    await consumer._build_index(env)
    await consumer._build_index(env)  # duplicate

    assert ingestor.deleted == ["doc-1"]  # only first run
    # Completion signaled exactly once by record_processed_event.
    assert outbox.recorded == [("idx-dup", "doc-1", "document.index")]
    assert repo.transitions == [
        ("PROCESSING", "INDEXING"),
        ("INDEXING", "INDEXED"),
    ]


@pytest.mark.asyncio
async def test_index_stale_event_acks_without_mutation() -> None:
    repo = FakeRepo()
    repo.chunks = [FakeChunk("c1", "doc-1", 0, "hello")]
    outbox = FakeOutbox(stale=True)
    embedder = FakeEmbedder()
    cache = FakeCache()
    ingestor = FakeIngestor()
    consumer = _make_index_consumer(repo, outbox, embedder, cache, ingestor)

    env = _envelope(
        event_id="idx-stale",
        event_type="document.index",
        payload={"chunk_ids": ["c1"]},
    )
    await consumer._build_index(env)

    assert ingestor.deleted == []
    assert ingestor.ingested == []
    # Dedup fence records the event before the stale check (so a redelivery
    # is still a no-op), but a stale event performs no state mutation and no
    # guarded transitions.
    assert outbox.recorded == [("idx-stale", "doc-1", "document.index")]
    assert repo.transitions == []


@pytest.mark.asyncio
async def test_index_no_chunks_advances_and_completes() -> None:
    repo = FakeRepo()
    repo.chunks = []  # nothing to index
    outbox = FakeOutbox()
    embedder = FakeEmbedder()
    cache = FakeCache()
    ingestor = FakeIngestor()
    consumer = _make_index_consumer(repo, outbox, embedder, cache, ingestor)

    env = _envelope(
        event_id="idx-empty",
        event_type="document.index",
        payload={"chunk_ids": []},
    )
    await consumer._build_index(env)

    # No vector write but still advances INDEXING -> INDEXED and completes
    # (completion = the record_processed_event insert).
    assert repo.transitions == [("PROCESSING", "INDEXING"), ("INDEXING", "INDEXED")]
    assert outbox.recorded == [("idx-empty", "doc-1", "document.index")]
    assert ingestor.ingested == []


@pytest.mark.asyncio
async def test_index_v2_replaces_only_v2_vectors_then_atomically_activates() -> None:
    repo = VersionedRepo()
    repo.chunks = [_versioned_chunk("v2-c1", "doc-1", 2, 0, "new")]
    outbox = FakeOutbox()
    ingestor = VersionedIngestor()
    consumer = _make_index_consumer(
        repo, outbox, FakeEmbedder(), FakeCache(), ingestor
    )

    await consumer._build_index(
        _envelope(
            event_id="index-v2",
            document_version=2,
            event_type="document.index",
            payload={"chunk_ids": ["v2-c1"]},
        )
    )

    assert ingestor.deleted_versions == [("doc-1", 2)]
    assert ingestor.deleted == []
    assert repo.activated == [2]
    assert repo.active_version == 2
    assert repo.pending_version is None


@pytest.mark.asyncio
async def test_cancelled_pending_version_ignores_late_events() -> None:
    repo = VersionedRepo(pending_version=None, active_version=1)
    repo.chunks = [_versioned_chunk("active-c1", "doc-1", 1, 0, "active")]
    outbox = FakeOutbox()
    storage = FakeStorage(b"late")
    consumer = _make_parse_consumer(repo, outbox, storage)

    await consumer._parse_document(
        _envelope(
            event_id="late-v2",
            document_version=2,
            payload={"object_key": "late", "file_type": "txt"},
        )
    )

    assert storage.download_calls == []
    assert repo.deleted_calls == []
    assert repo.active_version == 1


@pytest.mark.asyncio
async def test_gap_regression_consumer_is_idempotent() -> None:
    repo = FakeRepo()
    outbox = FakeOutbox()
    session_factory = FakeSessionFactory(repo, outbox)

    class _Service:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def automatically_verify_remediation(self, **kwargs: Any) -> None:
            self.calls.append(kwargs)

    service = _Service()
    consumer = KnowledgeGapReevaluationConsumer(
        session_factory=session_factory,
        outbox_repo_factory=lambda session: outbox,
        service_factory=lambda session: service,
    )
    event = _envelope(
        event_id="gap-regression-1",
        event_type="knowledge_gap.reverify",
        document_id="doc-1",
        document_version=2,
        payload={"gap_id": "gap-1", "requested_by": "operator-1"},
    )
    await consumer._on_message(event)
    await consumer._on_message(event)

    assert service.calls == [
        {
            "gap_id": "gap-1",
            "document_id": "doc-1",
            "document_version": 2,
            "requested_by": "operator-1",
        }
    ]
    assert outbox.recorded == [("gap-regression-1", "doc-1", "knowledge_gap.reverify")]
    assert session_factory.commits == 2


# ---------------------------------------------------------------------------
# Failure path: handler raises -> status FAILED on a fresh session
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_parse_failure_marks_failed_and_reraises() -> None:
    repo = FakeRepo()
    outbox = FakeOutbox()
    storage = FakeStorage()

    # Make download blow up to trigger the failure path.
    async def _boom(_key: str) -> bytes:
        raise RuntimeError("storage down")

    storage.download = _boom  # type: ignore[assignment]
    consumer = _make_parse_consumer(repo, outbox, storage)

    env = _envelope(payload={"object_key": "o", "file_type": "txt"})
    with pytest.raises(RuntimeError, match="storage down"):
        await consumer._parse_document(env)

    # The fresh-session failure marker transitioned to FAILED.
    assert repo.transitions[-1][1] == "FAILED"
