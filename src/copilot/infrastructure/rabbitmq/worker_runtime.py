"""Shared RabbitMQ consumer runtime.

This module is the SINGLE home for the at-least-once delivery, bounded-retry,
and DLQ policy that the parse/embed/index consumers share. The three consumer
classes (in ``consumers/{parse,embedding,index}.py``) delegate their message
*handling* to a :class:`ConsumerRunner` instance owned per-consumer so the
retry/DLQ/topology logic lives in ONE place - exactly what the phase-3
``t6`` poison-message-to-DLQ test drives.

Contract compliance (see AGENTS.md / CLAUDE.md phase-3 shared contracts):

* **Topology**: declared via the shared
  :func:`copilot.infrastructure.rabbitmq.topology.declare_topology` (owned by
  the broker-hardening subtask) so exchange/queue/DLX/DLQ names come from ONE
  source. We do NOT redeclare ad-hoc queue strings here.
* **Prefetch**: each consumer channel sets ``prefetch_count`` to the bounded
  config value ``RABBITMQ_PREFETCH_COUNT`` (default 1) - no unbounded prefetch.
* **Bounded retry**: on a handler exception the message is requeued with a
  bounded exponential backoff ``min(base * 2 ** attempt, cap)`` until
  ``MAX_CONSUMER_ATTEMPTS`` (default 3); on the next failure it is
  ``nack(requeue=False)`` so the queue's dead-letter args route it to the DLQ.
  There is NO infinite hot retry loop.
* **Graceful shutdown**: an :class:`asyncio.Event` stops the consume loop and
  lets in-flight messages finish before the channel/connection close on
  SIGINT/SIGTERM.
* **Transactional outbox**: the consumers NEVER publish the next pipeline stage
  directly to the broker. They append an :class:`OutboxRepository` row inside
  the SAME DB transaction as the chunk/vector/status write so there is no
  DB/message dual-write gap. The dispatcher worker (owned separately) drains
  PENDING rows and publishes them.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable
from uuid import uuid4

import aio_pika
from aio_pika.abc import AbstractIncomingMessage

from copilot.config import settings

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config (read defensively - the canonical attributes are owned by config.py
# which the synthesis agent may extend. We never edit config.py, so getattr
# with sane defaults keeps the workers runnable before synthesis lands.)
# ---------------------------------------------------------------------------
def _prefetch_count() -> int:
    return int(getattr(settings, "RABBITMQ_PREFETCH_COUNT", 1))


def _max_consumer_attempts() -> int:
    return int(getattr(settings, "MAX_CONSUMER_ATTEMPTS", 3))


def _consumer_retry_base_delay() -> float:
    return float(getattr(settings, "CONSUMER_RETRY_BASE_DELAY", 1.0))


def _consumer_retry_cap_delay() -> float:
    return float(getattr(settings, "CONSUMER_RETRY_CAP_DELAY", 30.0))


@runtime_checkable
class MessageHandler(Protocol):
    """A consumer's plain async handler taking the decoded envelope dict.

    Handlers are intentionally signature-stable so ``t6`` can drive
    ``_parse_document`` / ``_generate_embeddings`` / ``_build_index`` directly
    with a :class:`FakeBrokerPublisher` + :class:`FakeOutboxRepository` and
    assert idempotency without a live broker.
    """

    async def __call__(self, envelope: dict[str, Any]) -> None: ...


@runtime_checkable
class OutboxRepositoryPort(Protocol):
    """Structural port the consumers program against.

    The concrete adapter is :class:`copilot.infrastructure.repositories.outbox.OutboxRepository`
    (owned by the outbox subtask). Importing it here as a Protocol (structural)
    keeps the runtime decoupled: any object exposing these methods satisfies
    the consumer, which is what the fakes in ``t6`` rely on.

    This mirrors :class:`copilot.application.ports.OutboxRepositoryPort` exactly
    (the method set consumers actually call). It deliberately does NOT declare
    a ``mark_completed`` method: per the outbox state-machine contract a
    COMPLETED event is signaled by the ``record_processed_event`` insert (the
    processed_events row), not a separate outbox-status transition. Adding a
    method not on the concrete repo would raise ``AttributeError`` at runtime.
    """

    async def append(self, event: Any) -> None: ...

    async def record_processed_event(
        self, event_id: str, document_id: str, event_type: str
    ) -> bool: ...

    async def is_stale_event(self, document_id: str, event_version: int) -> bool: ...


async def record_processed_event(
    outbox: OutboxRepositoryPort,
    event_id: str,
    document_id: str,
    event_type: str,
    document_version: int,
) -> bool:
    """Record the dedup fence, preserving the version when the adapter can."""
    versioned = getattr(outbox, "record_processed_event_with_version", None)
    if versioned is not None:
        return bool(await versioned(event_id, document_id, event_type, document_version))
    return bool(await outbox.record_processed_event(event_id, document_id, event_type))


async def is_version_processable(
    repo: Any,
    outbox: OutboxRepositoryPort,
    document_id: str,
    document_version: int,
) -> bool:
    """Return whether an event still owns the document's pending version.

    The legacy stale-event check is retained only for the original v1 schema.
    A later version must never fall back to document-wide operations.
    """
    processable = getattr(repo, "is_version_processable", None)
    if processable is not None:
        if not await processable(document_id, document_version):
            return False
        get_version = getattr(repo, "get_version", None)
        if get_version is not None:
            version = await get_version(document_id, document_version)
            if version is None:
                return False
            status = str(getattr(version, "status", "")).upper()
            if status in {"FAILED", "CANCELLED", "INDEXED", "READY", "DELETED"}:
                return False
        return True
    if int(document_version) != 1:
        return False
    return not await outbox.is_stale_event(document_id, document_version)


async def delete_chunks_for_version(repo: Any, document_id: str, document_version: int) -> None:
    """Delete only one pending version's chunks, with a v1 compatibility path."""
    delete_chunks = repo.delete_chunks
    try:
        await delete_chunks(document_id, document_version=document_version)
    except TypeError as exc:
        if int(document_version) != 1 or "document_version" not in str(exc):
            raise
        await delete_chunks(document_id)


def validate_version_chunks(
    chunks: list[Any], document_id: str, document_version: int
) -> list[Any]:
    """Fail closed when an event names another document/version's chunks."""
    for chunk in chunks:
        if str(getattr(chunk, "document_id", "")) != str(document_id):
            raise ValueError(
                f"chunk {getattr(chunk, 'id', '<unknown>')} does not belong to document {document_id}"
            )
        chunk_version = getattr(chunk, "document_version", getattr(chunk, "version", None))
        if chunk_version is None:
            if int(document_version) == 1:
                continue
            raise ValueError(f"chunk {getattr(chunk, 'id', '<unknown>')} has no document version")
        if int(chunk_version) != int(document_version):
            raise ValueError(
                f"chunk {getattr(chunk, 'id', '<unknown>')} belongs to version {chunk_version}, "
                f"not {document_version}"
            )
    return chunks


async def get_chunks_for_version(
    repo: Any,
    document_id: str,
    document_version: int,
    chunk_ids: list[str],
) -> list[Any]:
    """Load and verify the exact chunk set carried by a pipeline event."""
    if chunk_ids:
        chunks = list(await repo.get_chunks_by_ids(chunk_ids))
        if len(chunks) != len(set(chunk_ids)):
            raise ValueError("event chunk_ids do not resolve to one complete chunk set")
    else:
        versioned = getattr(repo, "get_chunks_for_version", None)
        if versioned is not None:
            chunks = list(await versioned(document_id, document_version))
        elif int(document_version) == 1:
            chunks = list(await repo.get_chunks(document_id))
        else:
            raise RuntimeError("repository does not support version-scoped chunk reads")
    return validate_version_chunks(chunks, document_id, document_version)


async def update_version_status(
    repo: Any,
    document_id: str,
    document_version: int,
    status: Any,
    *,
    error: str | None = None,
) -> None:
    """Update a pending version, never the active document, when supported."""
    versioned = getattr(repo, "update_version_status", None)
    if versioned is None:
        # Repository releases prior to the port rename exposed the identical
        # operation as ``set_version_status``.
        versioned = getattr(repo, "set_version_status", None)
    if versioned is not None:
        await versioned(document_id, document_version, status, error=error)
        return
    if int(document_version) != 1:
        raise RuntimeError("repository does not support version-scoped status updates")
    await repo.update_status_transitioned(document_id, status)


async def activate_version(repo: Any, document_id: str, document_version: int) -> None:
    """Atomically activate an indexed version, with initial-v1 compatibility."""
    activate = getattr(repo, "activate_version", None)
    if activate is not None:
        # Activation copies snapshot status to the document projection. Keep
        # this status write and the pointer swap in the consumer transaction.
        await update_version_status(repo, document_id, document_version, "INDEXED")
        await activate(document_id, document_version)
        return
    if int(document_version) != 1:
        raise RuntimeError("repository does not support atomic version activation")
    await repo.update_status_transitioned(document_id, "INDEXED")


async def mark_pending_version_failed(
    session_factory: Any,
    document_repo_factory: Any,
    document_id: str,
    document_version: int,
    error: str | None = None,
) -> None:
    """Durably fail only the still-current pending version on a fresh session."""
    try:
        async with session_factory() as session:
            repo = document_repo_factory(session)
            processable = getattr(repo, "is_version_processable", None)
            if processable is not None:
                if not await processable(document_id, document_version):
                    await session.commit()
                    return
                await update_version_status(
                    repo, document_id, document_version, "FAILED", error=error
                )
            elif int(document_version) == 1:
                await repo.update_status_transitioned(document_id, "FAILED")
            await session.commit()
    except Exception:  # noqa: BLE001 - failure marking must not mask the cause
        logger.warning(
            "could not mark pending document %s version %s FAILED",
            document_id,
            document_version,
        )


async def call_failure_marker(
    marker: Any,
    document_id: str,
    document_version: int,
    error: BaseException,
) -> None:
    """Invoke a version-aware marker or an old one-argument test fake."""
    import inspect

    parameters = inspect.signature(marker).parameters
    if len(parameters) >= 3:
        await marker(document_id, document_version, str(error))
    elif len(parameters) >= 2:
        await marker(document_id, document_version)
    else:
        await marker(document_id)


def build_outbox_repo(session: AsyncSession) -> OutboxRepositoryPort:
    """Construct the concrete :class:`OutboxRepository` bound to ``session``.

    Imported lazily so this module imports cleanly even before the outbox
    subtask lands its repository. The consumers call this inside their
    transaction to obtain an outbox repo scoped to the SAME session - the
    dedup write and the chunk/vector/status write share one transaction.
    """
    from copilot.infrastructure.repositories.outbox import OutboxRepository

    return OutboxRepository(session)


def declare_topology(channel: aio_pika.abc.AbstractChannel) -> Any:
    """Declare the durable exchange + queues + DLX/DLQ bindings.

    Delegates to the single source of truth in
    :mod:`copilot.infrastructure.rabbitmq.topology` (owned by the
    broker-hardening subtask). Returns the topology handle (exchange + named
    queues) the runner consumes from.
    """
    from copilot.infrastructure.rabbitmq.topology import declare_topology as _declare

    return _declare(channel)


# ---------------------------------------------------------------------------
# Envelope helpers (shared by parse/embed/index consumers)
# ---------------------------------------------------------------------------
def parse_envelope(envelope: Any) -> dict[str, Any]:
    """Coerce a raw envelope (dict or ``DocumentEvent``) to the canonical fields.

    Accepts either a pre-decoded envelope (already produced by
    ``DocumentEvent.to_dict()``) or a ``DocumentEvent`` instance exposing
    ``to_dict``. The canonical DocumentEvent port (t1) is the source of truth;
    we read fields defensively so a partially-shaped envelope in a unit test
    still surfaces a clear error.
    """
    if isinstance(envelope, dict):
        data = envelope
    elif hasattr(envelope, "to_dict"):
        data = envelope.to_dict()
    else:
        raise TypeError(f"unsupported envelope type: {type(envelope)!r}")

    required = ("event_id", "document_id", "document_version")
    missing = [k for k in required if k not in data or data[k] is None]
    if missing:
        raise ValueError(f"envelope missing required fields: {missing}")
    return data


def utcnow_iso() -> str:
    """ISO8601 UTC timestamp for ``occurred_at`` (source of truth for staleness)."""
    return datetime.now(UTC).isoformat()


def build_next_event(
    *,
    document_id: str,
    document_version: int,
    event_type: str,
    correlation_id: str | None,
    payload: dict[str, Any],
) -> Any:
    """Build a typed next-stage ``DocumentEvent`` if t1 is present, else a dict.

    The outbox ``append`` port accepts a ``DocumentEvent``; when t1 has landed
    we construct one via its constructor so ``to_dict()`` yields the canonical
    envelope shape. If t1 has not landed yet we emit a dict matching the
    canonical envelope contract so the outbox row is still writable.
    """
    try:
        from copilot.infrastructure.messaging.events import DocumentEvent
    except ImportError:
        return {
            "event_id": str(uuid4()),
            "document_id": document_id,
            "document_version": document_version,
            "event_type": event_type,
            "occurred_at": utcnow_iso(),
            "correlation_id": correlation_id or str(uuid4()),
            "payload": payload,
        }
    return DocumentEvent(
        document_id=document_id,
        document_version=document_version,
        event_type=event_type,
        correlation_id=correlation_id or str(uuid4()),
        payload=payload,
    )


def bounded_backoff_delay(attempt: int) -> float:
    """Bounded exponential backoff for a 0-indexed ``attempt``.

    ``min(base * 2 ** attempt, cap)``. ``attempt`` is the number of failures
    already observed for the current message, so the first retry sleeps
    ``base``, the second ``base * 2``, etc., capped.
    """
    base = _consumer_retry_base_delay()
    cap = _consumer_retry_cap_delay()
    return float(min(base * (2 ** max(attempt, 0)), cap))


async def sleep_backoff(attempt: int) -> None:
    """Await the bounded backoff, cancelling promptly on shutdown."""
    await asyncio.sleep(bounded_backoff_delay(attempt))


class ConsumerRunner:
    """Owns the broker lifecycle + retry/DLQ policy for one queue.

    A consumer creates a runner bound to its queue name + handler and calls
    :meth:`run` (the long-lived consume loop) or :meth:`handle_message` (for
    direct unit-driving by ``t6`` with a real :class:`aio_pika.Message`-shaped
    object or a raw envelope dict).

    The runner is deliberately broker-aware but handler-agnostic: it owns
    *connect*, *declare_topology*, *prefetch*, the bounded-backoff nack helper,
    the DLQ-on-max-attempts logic, and graceful shutdown via an
    :class:`asyncio.Event`. Poison-message-to-DLQ behavior (the ``t6`` test
    target) is encoded here, once.
    """

    def __init__(
        self,
        *,
        queue_name: str,
        handler: MessageHandler,
        prefetch_count: int | None = None,
        max_attempts: int | None = None,
        connection_factory: Any = None,
    ) -> None:
        self.queue_name = queue_name
        self.handler = handler
        self._prefetch = prefetch_count if prefetch_count is not None else _prefetch_count()
        self._max_attempts = max_attempts if max_attempts is not None else _max_consumer_attempts()
        # Injectable connection factory so tests can supply a fake broker.
        # Default: connect_robust(settings.RABBITMQ_URL).
        self._connection_factory = connection_factory
        self._stop_event = asyncio.Event()
        self._connection: aio_pika.abc.AbstractConnection | None = None
        self._channel: aio_pika.abc.AbstractChannel | None = None
        self._queue: aio_pika.abc.AbstractQueue | None = None
        # Attempt tracking per delivery tag, so a redelivered message that
        # already exhausted attempts once does not loop forever.
        self._attempts: dict[Any, int] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def request_stop(self) -> None:
        """Signal the consume loop to stop after in-flight messages finish."""
        self._stop_event.set()

    # Alias for callers that prefer ``stop()`` (e.g. signal handlers).
    def stop(self) -> None:
        self._stop_event.set()

    @property
    def stop_event(self) -> asyncio.Event:
        """Expose the internal stop event for worker-lifecycle wiring."""
        return self._stop_event

    def is_ready(self) -> bool:
        """Lightweight readiness flag for the worker health probe."""
        return self._channel is not None and not self._stop_event.is_set()

    async def close(self) -> None:
        """Public best-effort close. Never raises (shutdown safety)."""
        await self._close()

    async def _connect(self) -> aio_pika.abc.AbstractRobustConnection:
        if self._connection_factory is not None:
            conn = await self._connection_factory()
        else:
            conn = await aio_pika.connect_robust(settings.RABBITMQ_URL)
        self._connection = conn
        self._channel = await conn.channel()
        assert self._channel is not None
        await self._channel.set_qos(prefetch_count=self._prefetch)
        # declare_topology declares the durable exchange + DLX/DLQ-backed work
        # queues as a SIDE EFFECT and returns None (owned by the
        # broker-hardening subtask). We then fetch the named work queue back by
        # name rather than relying on a return-handle shape the sibling module
        # does not provide, so this stays coupled only to the queue NAMES (the
        # single source of truth in topology.WORK_QUEUE_NAMES).
        await declare_topology(self._channel)
        self._queue = await self._get_queue(self._channel, self.queue_name)
        return cast("aio_pika.abc.AbstractRobustConnection", conn)

    @staticmethod
    async def _get_queue(
        channel: aio_pika.abc.AbstractChannel, queue_name: str
    ) -> aio_pika.abc.AbstractQueue:
        """Fetch a declared work queue by name.

        ``declare_topology`` has already (re)declared the queue idempotently, so
        ``ensure=True`` asserts the queue exists with the expected args. We use
        the channel's ``get_queue`` instead of re-declaring here so the queue
        args (DLX bindings) remain the single source of truth in topology.py.
        """
        return await channel.get_queue(queue_name, ensure=True)

    async def run(self) -> None:
        """Long-lived consume loop with graceful shutdown.

        Reconnects on connection loss (aio_pika robust connection handles this
        transparently), but stops cleanly when :meth:`request_stop` is set.
        """
        await self._connect()
        assert self._channel is not None and self._queue is not None
        await self._consume()

    async def _consume(self) -> None:
        assert self._queue is not None
        async with self._queue.iterator() as queue_iter:
            async for message in queue_iter:
                # Graceful shutdown: stop accepting new messages but let the
                # current in-flight handler finish before breaking out.
                if self._stop_event.is_set():
                    await message.nack(requeue=True)
                    break
                await self._dispatch(message)
        await self._close()

    async def _close(self) -> None:
        if self._channel is not None:
            with contextlib.suppress(Exception):  # close must never mask handler errors
                await self._channel.close()
            self._channel = None
        if self._connection is not None:
            with contextlib.suppress(Exception):  # close must never mask handler errors
                await self._connection.close()
            self._connection = None

    # ------------------------------------------------------------------
    # Dispatch + retry/DLQ policy
    # ------------------------------------------------------------------
    async def _dispatch(self, message: AbstractIncomingMessage) -> None:
        """Run the handler with bounded retry; DLQ on exhaustion.

        Decision tree (the poison-message-to-DLQ contract):

        * handler raises -> increment attempt count for this delivery tag
        * attempts < MAX_CONSUMER_ATTEMPTS -> ``nack(requeue=True)`` after a
          bounded exponential backoff sleep
        * attempts >= MAX_CONSUMER_ATTEMPTS -> ``nack(requeue=False)`` so the
          queue's dead-letter args route the message to ``{queue}.dlq`` and a
          terminal_failure counter increments
        * handler succeeds -> ``ack`` and forget the delivery tag

        We do NOT broad-``except: pass`` over handler errors: the handler owns
        typed translation; the runner owns only retry vs DLQ.
        """
        tag = getattr(message, "delivery_tag", id(message))
        try:
            envelope = self._decode(message)
        except Exception:  # noqa: BLE001 - poison body, never retryable
            logger.exception(
                "queue=%s failed to decode message body; routing to DLQ",
                self.queue_name,
            )
            self._increment_terminal_failure(reason="decode_error")
            await message.nack(requeue=False)
            return

        try:
            await self.handler(envelope)
        except Exception:  # noqa: BLE001 - handler error: retry or DLQ
            attempts = self._attempts.get(tag, 0) + 1
            self._attempts[tag] = attempts
            logger.warning(
                "queue=%s handler failed attempt=%d/%d for event_id=%s",
                self.queue_name,
                attempts,
                self._max_attempts,
                envelope.get("event_id"),
                exc_info=True,
            )
            if attempts >= self._max_attempts:
                self._increment_terminal_failure(reason="max_attempts_exhausted")
                # DLQ: requeue=False routes via x-dead-letter-exchange.
                await message.nack(requeue=False)
                self._attempts.pop(tag, None)
                return
            await sleep_backoff(attempts - 1)
            await message.nack(requeue=True)
            return

        self._attempts.pop(tag, None)
        await message.ack()

    async def handle_envelope(self, envelope: dict[str, Any]) -> None:
        """Drive the handler directly with a decoded envelope (no broker).

        Used by ``t6`` to exercise the *handler* logic (dedup / stale guard /
        idempotent work) without a live RabbitMQ. This does NOT apply the
        retry/DLQ policy - that is the broker-layer concern exercised via
        :meth:`_dispatch`. Re-raises so the test sees the typed error.
        """
        await self.handler(envelope)

    @staticmethod
    def _decode(message: AbstractIncomingMessage) -> dict[str, Any]:
        import json

        body = message.body
        if isinstance(body, (bytes, bytearray)):
            decoded: dict[str, Any] = json.loads(body)
            return decoded
        if isinstance(body, str):
            return json.loads(body)
        if isinstance(body, dict):
            return body
        # aio_pika Message.body is bytes; fall back to JSON for safety.
        return json.loads(bytes(body))

    @staticmethod
    def _increment_terminal_failure(*, reason: str) -> None:
        """Increment the terminal_failure counter for DLQ'd messages.

        Imported lazily so a missing/renamed metric never breaks dispatch.
        """
        try:
            from copilot.infrastructure.monitoring import metrics
        except ImportError:  # pragma: no cover - metrics module is stable
            return
        counter = getattr(metrics, "terminal_failures_total", None)
        if counter is None:
            return
        try:
            counter.labels(reason=reason).inc()
        except Exception:  # noqa: BLE001 - metrics must never break dispatch
            with contextlib.suppress(Exception):  # pragma: no cover
                counter.inc()


__all__ = [
    "ConsumerRunner",
    "MessageHandler",
    "OutboxRepositoryPort",
    "activate_version",
    "bounded_backoff_delay",
    "build_next_event",
    "build_outbox_repo",
    "call_failure_marker",
    "declare_topology",
    "delete_chunks_for_version",
    "get_chunks_for_version",
    "is_version_processable",
    "mark_pending_version_failed",
    "parse_envelope",
    "record_processed_event",
    "sleep_backoff",
    "update_version_status",
    "utcnow_iso",
    "validate_version_chunks",
]
