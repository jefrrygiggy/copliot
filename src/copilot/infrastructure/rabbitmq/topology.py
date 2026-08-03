"""Broker topology: single source of truth for exchange/queue/DLX/DLQ names.

All RabbitMQ name strings live here so the publisher, consumers, and the outbox
dispatcher import them from ONE place. Re-declaring these strings ad-hoc is a
contract violation.

Topology::

    exchange 'copilot' (topic, durable)
        |
        +-- queue 'document.parse' (durable, DLX -> 'copilot.dlx' / rk 'document.parse.dlq')
        +-- queue 'document.embed' (durable, DLX -> 'copilot.dlx' / rk 'document.embed.dlq')
        +-- queue 'document.index' (durable, DLX -> 'copilot.dlx' / rk 'document.index.dlq')
        +-- queue 'knowledge_gap.reverify' (durable, DLX -> 'copilot.dlx')

    dead-letter exchange 'copilot.dlx' (direct, durable)
        |
        +-- queue 'document.parse.dlq' (durable) bound with rk 'document.parse.dlq'
        +-- queue 'document.embed.dlq' (durable) bound with rk 'document.embed.dlq'
        +-- queue 'document.index.dlq' (durable) bound with rk 'document.index.dlq'

A consumer that nacks with ``requeue=False`` (after exhausting
``MAX_CONSUMER_ATTEMPTS``) routes the message to ``{queue}.dlq`` via the queue's
``x-dead-letter-exchange``/``x-dead-letter-routing-key`` args. There is no
infinite hot retry loop: the retry/backoff policy is the consumer's
responsibility (subtask t4) and the bounded-dispatch policy is the outbox
dispatcher's (subtask t5); this module owns ONLY the topology.

``declare_topology`` is idempotent: declaring an already-existing durable
exchange/queue with the same args is a no-op on the broker, so it is safe to
call from the publisher (connect-on-publish), every consumer start, and the
dispatcher startup. It accepts any aio-pika channel-like object exposing
``declare_exchange``/``declare_queue`` with the aio-pika signatures so tests
can pass a ``FakeAioPikaChannel`` (subtask t6) without a live broker.
"""

from __future__ import annotations

import aio_pika
from aio_pika.abc import AbstractChannel, AbstractExchange, AbstractQueue, FieldValue

#: Main topic exchange every event is published to.
EXCHANGE_NAME: str = "copilot"

#: Dead-letter exchange (direct). Work queues point here via
#: ``x-dead-letter-exchange`` so a nack(requeue=False) lands in a DLQ.
DLX_NAME: str = "copilot.dlx"

#: Durable document-pipeline and knowledge-governance work queues.
WORK_QUEUE_NAMES: tuple[str, ...] = (
    "document.parse",
    "document.embed",
    "document.index",
    "knowledge_gap.reverify",
)

#: The routing keys equal the queue names (topic exchange, exact-match key).
ROUTING_KEYS: tuple[str, ...] = WORK_QUEUE_NAMES


#: DLQ name helper. ``document.parse`` -> ``document.parse.dlq``.
def dlq_name(queue_name: str) -> str:
    """Return the DLQ name for a work queue (``{queue}.dlq``)."""
    return f"{queue_name}.dlq"


def work_queue_args(queue_name: str) -> dict[str, FieldValue]:
    """Return the ``x-*`` queue arguments binding a work queue to the DLX.

    These args are passed to ``channel.declare_queue(..., arguments=...)`` so a
    nack(requeue=False) routes the message to ``copilot.dlx`` with routing key
    ``{queue}.dlq``.
    """
    return {
        "x-dead-letter-exchange": DLX_NAME,
        "x-dead-letter-routing-key": dlq_name(queue_name),
    }


async def declare_topology(channel: AbstractChannel) -> None:
    """Idempotently declare the durable exchange, queues, DLX, and DLQs.

    Declares in dependency order:

    1. the main topic exchange ``copilot`` (durable),
    2. the dead-letter direct exchange ``copilot.dlx`` (durable),
    3. each durable DLQ bound to the DLX with its exact routing key,
    4. each durable work queue (with DLX args) bound to the main exchange.

    Declaring an existing durable entity with identical args is a broker no-op,
    so this is safe to call on every connect/start. It is the ONLY place that
    declares the topology; the publisher's ``connect`` calls this instead of
    inlining declares.

    ``channel`` is an aio-pika channel (or a compatible fake exposing
    ``declare_exchange``/``declare_queue``/``queue.bind``) so unit tests can
    drive topology wiring without a live RabbitMQ broker.
    """
    exchange: AbstractExchange = await channel.declare_exchange(
        EXCHANGE_NAME,
        aio_pika.ExchangeType.TOPIC,
        durable=True,
    )

    dlx: AbstractExchange = await channel.declare_exchange(
        DLX_NAME,
        aio_pika.ExchangeType.DIRECT,
        durable=True,
    )

    # DLQs first: they must exist before work queues reference the DLX routing.
    for queue_name in WORK_QUEUE_NAMES:
        dead_letter_queue: AbstractQueue = await channel.declare_queue(
            dlq_name(queue_name),
            durable=True,
        )
        await dead_letter_queue.bind(dlx, routing_key=dlq_name(queue_name))

    # Work queues with DLX args, bound to the main topic exchange.
    for queue_name in WORK_QUEUE_NAMES:
        queue: AbstractQueue = await channel.declare_queue(
            queue_name,
            durable=True,
            arguments=work_queue_args(queue_name),
        )
        await queue.bind(exchange, routing_key=queue_name)


__all__ = [
    "DLX_NAME",
    "EXCHANGE_NAME",
    "ROUTING_KEYS",
    "WORK_QUEUE_NAMES",
    "declare_topology",
    "dlq_name",
    "work_queue_args",
]
