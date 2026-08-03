"""Shared hermetic fakes for phase-3 reliable-pipeline regression tests.

Owned by the t6-tests-and-observability subtask. These fakes live HERE (not in
the synthesis-owned ``tests/conftest.py``) so the phase-3 test files are fully
self-contained and do not depend on any shared fixture wiring.

Each fake mirrors the CONTRACT shape defined in the phase-3 shared contracts
(shipped by sibling subtasks t1-t5):

* :class:`DocumentEvent`        - canonical event envelope produced by
  ``copilot.infrastructure.messaging.events.DocumentEvent.to_dict()``.
* :class:`OutboxRow`             - the dispatcher's view of a PENDING row
  (``copilot.infrastructure.repositories.outbox.OutboxRow``).
* :class:`FakeOutboxRepository`  - in-memory ``OutboxRepositoryPort`` with a
  UNIQUE(event_id) dedup table and a stale-version guard, so idempotency /
  ordering tests do not need the real Postgres adapter.
* :class:`FakeBrokerPublisher`   - ``PublishPort`` recording publishes with
  configurable flakiness (fail the first N then succeed).
* :class:`FakeAioPikaChannel`   - records declares + ack/nack/requeue and a
  DLQ exchange sink, for the worker-topology poison-message test.
* :class:`FakeStorage`           - ``StoragePort`` backed by in-memory bytes.
* :class:`FakeMilvusVectorStore` - records ingest/delete keyed by document id.
* :class:`FakeRedisClient`       - in-memory embedding cache.

These fakes are structural: they implement the method shapes the contracts
mandate. If a sibling lands a different (but contract-equivalent) concrete
class, the tests that import the real class instead of the fake will switch
over; until then the tests exercise the contract behavior through these fakes.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections import deque
from typing import Any
from uuid import uuid4

# The outbox domain types (OutboxStatus, StaleEventError) and the canonical
# DocumentEvent envelope HAVE landed (copilot.domain.document.outbox,
# copilot.infrastructure.messaging.events). Re-use the REAL envelope so the
# fakes produce exactly the on-the-wire shape consumers read, instead of a
# divergent local copy.
from copilot.domain.document.exceptions import PublishError
from copilot.domain.document.outbox import OutboxStatus
from copilot.infrastructure.messaging.events import (
    EVENT_TYPE_EMBED,
    EVENT_TYPE_INDEX,
    EVENT_TYPE_PARSE,
    DocumentEvent,
)

__all__ = [
    "DocumentEvent",
    "OutboxRow",
    "FakeOutboxRepository",
    "FakeBrokerPublisher",
    "FakeAioPikaChannel",
    "FakeIncomingMessage",
    "FakeStorage",
    "FakeMilvusVectorStore",
    "FakeRedisClient",
    "FakeConsumer",
    "FakeDispatcher",
    "make_event",
]


# DocumentEvent is the REAL canonical envelope re-exported from
# copilot.infrastructure.messaging.events (no local duplicate) so every fake
# produces exactly the on-the-wire shape consumers read.


def make_event(
    *,
    document_id: str,
    document_version: int = 1,
    event_type: str = "document.parse",
    payload: dict[str, Any] | None = None,
    event_id: str | None = None,
    correlation_id: str | None = None,
) -> DocumentEvent:
    """Construct a contract envelope with a sensible default payload per type.

    Uses the REAL :class:`DocumentEvent` so the produced envelope validates
    (valid event_type, version >= 1) and serialises exactly as consumers read
    it. ``correlation_id`` defaults to a fresh uuid4 (the real class requires
    one; it does not default).
    """
    if payload is None:
        if event_type == EVENT_TYPE_PARSE:
            payload = {"object_key": f"docs/{document_id}", "file_type": "txt"}
        elif event_type in (EVENT_TYPE_EMBED, EVENT_TYPE_INDEX):
            payload = {"chunk_ids": []}
        else:
            payload = {}
    kwargs: dict[str, Any] = {
        "document_id": document_id,
        "document_version": document_version,
        "event_type": event_type,
        "payload": payload,
        "correlation_id": correlation_id or str(uuid4()),
    }
    # Only pass event_id / occurred_at when supplied: the real DocumentEvent
    # uses a default factory for absent kwargs but rejects an explicit None.
    if event_id is not None:
        kwargs["event_id"] = event_id
    return DocumentEvent(**kwargs)


# ---------------------------------------------------------------------------
# Outbox row + in-memory OutboxRepositoryPort
# ---------------------------------------------------------------------------
class OutboxRow:
    """Dispatcher's view of an outbox row.

    Mirrors ``copilot.infrastructure.repositories.outbox.OutboxRow``. The
    dispatcher mutates ``status`` / ``attempts`` / ``last_attempted_at`` via
    the repository's ``mark_dispatched`` / ``mark_failed`` methods, never
    directly on the row in production; the fake exposes the same fields for
    assertions.
    """

    def __init__(self, event: DocumentEvent, tenant_id: str = "default") -> None:
        self.event_id: str = event.event_id
        self.document_id: str = event.document_id
        self.event_type: str = event.event_type
        self.document_version: int = event.document_version
        self.occurred_at: str = event.occurred_at
        self.correlation_id: str = event.correlation_id
        self.payload: dict[str, Any] = event.payload
        self.tenant_id: str = tenant_id
        self.status: str = OutboxStatus.PENDING.value
        self.attempts: int = 0
        self.last_attempted_at: float | None = None
        self.envelope: dict[str, Any] = event.to_dict()


class FakeOutboxRepository:
    """In-memory ``OutboxRepositoryPort`` with dedup + stale-version guard.

    Implements every method the dispatcher and consumers call:
    ``append``, ``claim_pending``, ``mark_dispatched``, ``mark_failed``,
    ``record_processed_event`` (UNIQUE(event_id) dedup), ``is_stale_event``.

    The dedup table mirrors the real ``processed_events`` UNIQUE(event_id)
    constraint: a second ``record_processed_event`` for the same event_id
    returns ``False`` (already processed) and the consumer acks without
    redoing work.
    """

    def __init__(self) -> None:
        self._rows: dict[str, OutboxRow] = {}  # event_id -> row
        self._processed: set[str] = set()  # event_id dedup
        # The "current version" of each document, so the stale guard can be
        # exercised without a real DB. In production this is read from
        # DocumentModel.version at handle time.
        self.document_versions: dict[str, int] = {}

    # -- append (inside the domain-change transaction) --------------------
    async def append(self, event: DocumentEvent) -> None:
        if event.event_id in self._rows:
            # Idempotent append: a re-issued append for the same event is a
            # no-op (the row already exists from the same transaction).
            return
        self._rows[event.event_id] = OutboxRow(event)
        # Track the document version the event carries so is_stale_event can
        # compare against a later bump.
        self.document_versions.setdefault(event.document_id, event.document_version)

    async def claim_pending(self, limit: int = 50) -> list[OutboxRow]:
        pending = [
            row for row in self._rows.values() if row.status == OutboxStatus.PENDING.value
        ]
        return pending[:limit]

    async def mark_dispatched(self, event_id: str) -> None:
        row = self._rows[event_id]
        row.status = OutboxStatus.DISPATCHED.value
        row.attempts += 1
        row.last_attempted_at = time.time()

    async def mark_failed(self, event_id: str) -> None:
        row = self._rows[event_id]
        row.status = OutboxStatus.FAILED.value
        row.attempts += 1
        row.last_attempted_at = time.time()

    async def record_processed_event(
        self, event_id: str, document_id: str, event_type: str
    ) -> bool:
        """Return True if newly recorded, False if duplicate (already processed).

        Mirrors the real UNIQUE(event_id) constraint: the FIRST record for an
        event_id wins; a redelivery returns False so the consumer acks without
        redoing work.
        """
        if event_id in self._processed:
            return False
        self._processed.add(event_id)
        return True

    async def is_stale_event(self, document_id: str, event_version: int) -> bool:
        """True if ``event_version`` < the document's current version.

        A stale event is rejected (acked, not processed) per the dedup
        contract. The dispatcher/consumer compares the envelope's
        ``document_version`` against the live ``DocumentModel.version``.
        """
        current = self.document_versions.get(document_id, event_version)
        return event_version < current

    # -- test helpers ------------------------------------------------------
    def all_rows(self) -> list[OutboxRow]:
        return list(self._rows.values())

    def get(self, event_id: str) -> OutboxRow | None:
        return self._rows.get(event_id)

    def bump_document_version(self, document_id: str, new_version: int) -> None:
        """Simulate a re-upload advancing DocumentModel.version past an event."""
        self.document_versions[document_id] = new_version


# ---------------------------------------------------------------------------
# FakeBrokerPublisher (PublishPort)
# ---------------------------------------------------------------------------
class FakeBrokerPublisher:
    """``PublishPort`` recording publishes, with configurable flakiness.

    Structurally satisfies :class:`PublishPort` (same ``publish`` signature)
    without inheriting it - the dispatcher's ``publisher`` parameter accepts
    this fake because the production ``PublishPort`` is an ABC and the
    dispatcher calls ``.publish`` duck-typed.

    ``fail_first_n`` makes the first N ``publish`` calls raise ``PublishError``
    then succeed. ``published`` records (routing_key, envelope) tuples in call
    order so tests can assert exactly-once publishing. ``dlq_published``
    records messages routed to the DLQ routing key.
    """

    def __init__(self, fail_first_n: int = 0) -> None:
        self.fail_first_n: int = fail_first_n
        self.calls: int = 0
        self.published: list[tuple[str, dict[str, Any]]] = []
        self.dlq_published: list[tuple[str, dict[str, Any]]] = []

    async def publish(self, routing_key: str, message: dict[str, Any]) -> None:
        self.calls += 1
        if self.calls <= self.fail_first_n:
            raise PublishError(
                f"fake broker publish failure #{self.calls} to {routing_key}",
                retryable=True,
                cause=RuntimeError("fake broker down"),
            )
        # DLQ routing keys follow the contract: '{queue}.dlq' under the DLX.
        if routing_key.endswith(".dlq"):
            self.dlq_published.append((routing_key, message))
        else:
            self.published.append((routing_key, message))

    async def close(self) -> None:  # pragma: no cover - trivial
        pass


# ---------------------------------------------------------------------------
# FakeAioPikaChannel + FakeIncomingMessage (worker-topology fake)
# ---------------------------------------------------------------------------
class FakeIncomingMessage:
    """A consumable message recording ack/nack/requeue decisions.

    Mirrors the ``aio_pika`` IncomingMessage surface the consumer uses inside
    ``async with message.process():`` and the explicit ``ack``/``nack`` calls
    the bounded-retry wrapper makes.
    """

    def __init__(self, body: bytes, *, delivery_tag: int = 1) -> None:
        self.body: bytes = body
        self.delivery_tag: int = delivery_tag
        self.acked: bool = False
        self.nacked: bool = False
        self.requeued: bool = False
        self.nack_requeue: bool | None = None

    async def ack(self) -> None:
        self.acked = True

    async def nack(self, requeue: bool = False) -> None:
        self.nacked = True
        self.nack_requeue = requeue
        if requeue:
            self.requeued = True

    class _ProcessCtx:
        """Stand-in for ``async with message.process()``."""

        def __init__(self, msg: FakeIncomingMessage) -> None:
            self._msg = msg

        async def __aenter__(self) -> FakeIncomingMessage:
            return self._msg

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            # On exception, aio-pika's process() requeues unless told not to.
            # The bounded-retry wrapper calls nack explicitly, so this context
            # only auto-acks on a clean exit.
            if exc_type is None and not self._msg.nacked:
                self._msg.acked = True
            # Suppress so the test handler's exception does not propagate out
            # of the `async with` (the wrapper owns the retry decision).
            return True

    def process(self) -> FakeIncomingMessage._ProcessCtx:
        return FakeIncomingMessage._ProcessCtx(self)


class FakeAioPikaChannel:
    """Records declare_exchange/declare_queue + prefetch + ack/nack.

    The worker-topology test drives a consumer's bounded-retry wrapper against
    this channel: it records the prefetch count, the declared durable queues
    with their dead-letter args, and the messages routed to the DLQ exchange
    so the test can assert a poison message reached ``{queue}.dlq`` after
    ``MAX_CONSUMER_ATTEMPTS``.
    """

    def __init__(self, prefetch_count: int = 1) -> None:
        self.prefetch_count: int | None = prefetch_count
        self.queues: dict[str, dict[str, Any]] = {}
        self.exchanges: dict[str, dict[str, Any]] = {}
        # Messages published to the DLX (dead-lettered). Keyed by routing key.
        self.dlx_routes: list[tuple[str, dict[str, Any]]] = []
        self.set_prefetch_calls: int = 0

    async def set_qos(self, prefetch_count: int = 1) -> None:
        self.prefetch_count = prefetch_count
        self.set_prefetch_calls += 1

    # aio-pika uses set_qos on the channel; some versions expose prefetch_count
    # as a property setter. Cover both.
    def set_prefetch(self, count: int) -> None:
        self.prefetch_count = count

    def declare_exchange(
        self, name: str, type: Any = None, *, durable: bool = False
    ) -> FakeExchange:
        ex = FakeExchange(name, type, durable, self)
        self.exchanges[name] = {"type": type, "durable": durable, "exchange": ex}
        return ex

    def declare_queue(
        self, name: str, *, durable: bool = False, arguments: dict[str, Any] | None = None
    ) -> FakeQueue:
        q = FakeQueue(name, durable, arguments or {}, self)
        self.queues[name] = {"durable": durable, "arguments": arguments or {}, "queue": q}
        return q

    def record_dead_letter(self, routing_key: str, message: dict[str, Any]) -> None:
        """Called by a dead-lettered queue's args when a message is nacked out."""
        self.dlx_routes.append((routing_key, message))


class FakeExchange:
    """Records queue bindings + publish calls."""

    def __init__(
        self,
        name: str,
        type: Any,
        durable: bool,
        channel: FakeAioPikaChannel,
    ) -> None:
        self.name: str = name
        self.type: Any = type
        self.durable: bool = durable
        self._channel: FakeAioPikaChannel = channel
        self.bindings: list[tuple[str, str]] = []  # (queue_name, routing_key)
        self.published: list[tuple[str, dict[str, Any]]] = []

    async def bind(self, queue: FakeQueue, routing_key: str) -> None:
        self.bindings.append((queue.name, routing_key))

    async def publish(
        self, message: Any, routing_key: str
    ) -> None:  # pragma: no cover - simple
        self.published.append((routing_key, {"body": getattr(message, "body", b"")}))


class FakeQueue:
    """A durable queue with dead-letter args + an iterator the test drains."""

    def __init__(
        self,
        name: str,
        durable: bool,
        arguments: dict[str, Any],
        channel: FakeAioPikaChannel,
    ) -> None:
        self.name: str = name
        self.durable: bool = durable
        self.arguments: dict[str, Any] = dict(arguments)
        self._channel: FakeAioPikaChannel = channel
        # Messages delivered to this queue, in order.
        self._delivered: deque[FakeIncomingMessage] = deque()

    async def bind(self, exchange: FakeExchange, routing_key: str) -> None:
        await exchange.bind(self, routing_key)

    def deliver(self, message: FakeIncomingMessage) -> None:
        """Test helper: enqueue a message for the consumer to receive."""
        self._delivered.append(message)

    def iterator(self) -> FakeQueueIterator:
        return FakeQueueIterator(self, self._channel)


class FakeQueueIterator:
    """Async iterator yielding delivered messages, then stopping.

    Mirrors ``async with queue.iterator() as q: async for msg in q:``. Each
    yielded message is the test-injected :class:`FakeIncomingMessage`. When a
    message is nacked with ``requeue=True`` the test can re-deliver it by
    calling :meth:`requeue` (the bounded-retry wrapper does this in
    production via the broker; the fake models it explicitly).
    """

    def __init__(self, queue: FakeQueue, channel: FakeAioPikaChannel) -> None:
        self._queue: FakeQueue = queue
        self._channel: FakeAioPikaChannel = channel

    async def __aenter__(self) -> FakeQueueIterator:
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        return True

    def __aiter__(self) -> FakeQueueIterator:
        return self

    async def __anext__(self) -> FakeIncomingMessage:
        if not self._queue._delivered:
            raise StopAsyncIteration
        return self._queue._delivered.popleft()


# ---------------------------------------------------------------------------
# FakeStorage (StoragePort)
# ---------------------------------------------------------------------------
class FakeStorage:
    """``StoragePort`` backed by an in-memory byte map.

    Implements put/get/delete/head. ``get_object`` raises ``StorageError`` for
    a missing key (mirroring the real adapter) so the parse consumer's failure
    path is exercised honestly.
    """

    def __init__(self, objects: dict[str, bytes] | None = None) -> None:
        self._objects: dict[str, bytes] = dict(objects or {})

    async def put_object(
        self,
        object_key: str,
        stream: Any,
        length: int,
        content_type: str,
    ) -> None:
        self._objects[object_key] = stream.read(length)

    async def get_object(self, object_key: str) -> bytes:
        if object_key not in self._objects:
            from copilot.domain.document.exceptions import StorageError

            raise StorageError(f"object not found: {object_key}", cause=KeyError(object_key))
        return self._objects[object_key]

    async def download(self, object_key: str) -> bytes:
        """Fetch object bytes by key.

        The parse consumer calls ``storage.download(object_key)``; this mirrors
        the real MinIO adapter's ``download`` surface so the consumer reads
        the uploaded bytes through the same indirection in tests.
        """
        return await self.get_object(object_key)

    async def delete_object(self, object_key: str) -> None:
        self._objects.pop(object_key, None)

    async def head_object(self, object_key: str) -> dict[str, Any]:
        if object_key in self._objects:
            return {"exists": True, "size": len(self._objects[object_key])}
        return {"exists": False, "size": 0}


# ---------------------------------------------------------------------------
# FakeMilvusVectorStore
# ---------------------------------------------------------------------------
class FakeMilvusVectorStore:
    """Records ingest/delete keyed by document id, so idempotency is checkable.

    Mirrors the LlamaIndex Milvus write surface the index consumer uses
    (``delete_document_from_stores`` + ``ingest_nodes``). Each document's
    inserted vectors are tracked as a list so a duplicate ingest is detectable.
    """

    def __init__(self) -> None:
        # document_id -> list of node dicts (each with chunk_id + vector len)
        self.vectors: dict[str, list[dict[str, Any]]] = {}
        self.delete_calls: list[str] = []
        self.ingest_calls: list[str] = []

    async def delete_document(self, document_id: str) -> None:
        self.delete_calls.append(document_id)
        # Idempotent delete: drop-and-replace is the consumer's contract.
        self.vectors.pop(document_id, None)

    async def ingest(self, document_id: str, nodes: list[dict[str, Any]]) -> None:
        self.ingest_calls.append(document_id)
        # delete-then-insert is the consumer's idempotent contract; the fake
        # models the same: a re-ingest for the same doc replaces, not appends.
        self.vectors[document_id] = list(nodes)

    def vector_count(self, document_id: str) -> int:
        return len(self.vectors.get(document_id, []))


# ---------------------------------------------------------------------------
# FakeRedisClient (embedding cache)
# ---------------------------------------------------------------------------
class FakeRedisClient:
    """In-memory embedding cache mirroring the redis_client surface used by
    the embed/index consumers: ``get_embedding`` / ``set_embedding``."""

    def __init__(self) -> None:
        self._cache: dict[str, list[float]] = {}

    async def get_embedding(self, chunk_hash: str) -> list[float] | None:
        return self._cache.get(chunk_hash)

    async def set_embedding(self, chunk_hash: str, embedding: list[float]) -> None:
        self._cache[chunk_hash] = list(embedding)

    def hash_text(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# FakeConsumer + FakeDispatcher: drive the real worker entrypoints with fakes.
# ---------------------------------------------------------------------------
# copilot.workers.consumer_worker.run(stop_event, consumers=[...]) accepts a
# sequence of objects each exposing ``async start()`` (long-lived, blocks until
# shutdown) and ``request_stop()``. copilot.workers.dispatcher_worker.run(
# stop_event, dispatcher=...) accepts an object exposing
# ``async dispatch_once()`` and ``async loop(stop_event)``. These fakes satisfy
# those seams so the worker-lifecycle test drives the REAL ``run`` functions
# without any live RabbitMQ / Postgres.


class FakeConsumer:
    """A consumer stand-in the real ``consumer_worker.run`` accepts.

    ``start()`` blocks until ``request_stop()`` flips the internal event (the
    real ConsumerRunner.run consume loop blocks the same way). Records the
    lifecycle so the test asserts graceful drain + clean close.
    """

    def __init__(self, name: str = "fake") -> None:
        self.name: str = name
        self._stop = asyncio.Event()
        self.started: bool = False
        self.stopped: bool = False
        self.closed: bool = False
        self.in_flight_handled: bool = False

    async def start(self) -> None:
        self.started = True
        # A real consumer blocks here consuming until shutdown; we wait on the
        # stop event so run()'s drain path exercises request_stop + close.
        await self._stop.wait()

    def request_stop(self) -> None:
        self.stopped = True
        self._stop.set()

    async def close(self) -> None:
        self.closed = True


class FakeDispatcher:
    """A dispatcher stand-in the real ``dispatcher_worker.run`` accepts.

    Exposes ``dispatch_once()`` (one poll cycle) and ``loop(stop_event)``
    (steady loop until stop). The real ``OutboxDispatcher`` exposes the same
    surface, so injecting this fake exercises ``dispatcher_worker.run``'s
    readiness-flip + graceful-drain wiring with no live broker.
    """

    def __init__(self) -> None:
        self.dispatch_once_calls: int = 0
        self.loop_cycles: int = 0

    async def dispatch_once(self) -> int:
        self.dispatch_once_calls += 1
        return 0

    async def loop(self, stop_event: asyncio.Event) -> None:
        # Mirror the real OutboxDispatcher.loop: poll until stop_event is set,
        # backing off between cycles. Use a tiny sleep so the loop is not a
        # hot spin and stop_event interrupts promptly.
        while not stop_event.is_set():
            self.loop_cycles += 1
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=0.01)
            except TimeoutError:
                pass
            except asyncio.CancelledError:
                raise
