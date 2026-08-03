"""RabbitMQ publisher adapter implementing :class:`PublishPort`.

The publisher never swallows failures: any connection, channel, or
exchange-publish error surfaces as
:class:`copilot.domain.document.exceptions.PublishError` (retryable=True) so
the transaction owner can mark the document FAILED with a recoverable job and
let the retry path republish without re-uploading bytes.

Connect-on-publish is permitted (``publish`` lazily connects when no channel is
open), but a connect failure raises :class:`PublishError` rather than being
hidden behind silent retry loops.

DURABILITY / CONFIRMS CONTRACT (subtask t2-broker-hardening):

* every published message has ``delivery_mode=PERSISTENT`` so it survives a
  broker restart,
* the channel is opened with ``publisher_confirms=True`` (the aio-pika
  default, but set explicitly so the contract is not load-bearing on a future
  aio-pika version flipping the default),
* ``publish`` awaits the publisher confirm before returning: it inspects the
  returned Ack/Nack/Reject frame and raises :class:`PublishError`
  (retryable=True) on a nack/reject or a confirm timeout. The outbox
  dispatcher relies on this synchronous-on-confirm guarantee - a returned
  ``PublishError`` means the message was NOT confirmed and the outbox row
  stays PENDING for retry,
* topology (durable exchange + durable DLX/DLQ-backed work queues) is declared
  via :func:`copilot.infrastructure.rabbitmq.topology.declare_topology` so the
  publisher, consumers, and dispatcher share one source of truth.
"""

from __future__ import annotations

import json
from typing import Any

import aio_pika
from aio_pika.abc import AbstractChannel, AbstractConnection, AbstractExchange

from copilot.config import settings
from copilot.domain.document.exceptions import PublishError
from copilot.infrastructure.messaging.ports import PublishPort, _publish_error
from copilot.infrastructure.rabbitmq.topology import declare_topology

#: How long (seconds) to wait for the broker publisher-confirm. ``None`` would
#: wait forever; a bounded timeout lets the outbox dispatcher treat a stalled
#: confirm as a NOT-published event (PublishError) and retry the row instead of
#: hanging the dispatch loop.
_PUBLISHER_CONFIRM_TIMEOUT: float = 30.0


def _build_publish_error(message: str, *, cause: Exception | None) -> PublishError:
    """Build a retryable :class:`PublishError` with the cause chained.

    Uses the enriched ``PublishError(message, retryable=True, cause=cause)``
    constructor. The cause is also chained via ``__cause__`` so tracebacks
    survive regardless of how a caller inspects the error.
    """
    err = PublishError(message, retryable=True, cause=cause)
    if cause is not None:
        err.__cause__ = cause
    return err


class RabbitMQPublisher(PublishPort):
    """Concrete aio-pika publisher implementing :class:`PublishPort`."""

    def __init__(self) -> None:
        self._connection: AbstractConnection | None = None
        self._channel: AbstractChannel | None = None
        self._exchange: AbstractExchange | None = None

    async def connect(self) -> None:
        """Open the robust connection, a publisher-confirms channel, and topology.

        Failures here MUST NOT be hidden by the caller: ``connect`` lets the
        original aio-pika exception propagate so ``publish`` can translate it
        into :class:`PublishError`. We deliberately do not loop-retry here -
        ``connect_robust`` already handles reconnects once a connection exists;
        a first-time connect failure is a real, surfacable error.

        Publisher confirms are enabled explicitly on the channel so a
        ``publish`` await blocks until the broker acks/nacks. Topology is
        declared via the shared :func:`declare_topology` helper rather than
        inlined here, so consumers/dispatcher declare the identical durable
        exchange + DLX/DLQ-backed queues.
        """
        self._connection = await aio_pika.connect_robust(settings.RABBITMQ_URL)
        assert self._connection is not None
        self._channel = await self._connection.channel(
            publisher_confirms=True,
        )
        assert self._channel is not None
        # Idempotent: declares the durable exchange, durable DLX, durable DLQs,
        # and durable work queues with x-dead-letter-exchange args bound to the
        # DLX. Re-declaring existing durable entities with the same args is a
        # broker no-op, so calling this on every connect is safe.
        await declare_topology(self._channel)
        self._exchange = await self._channel.get_exchange(
            "copilot",
            ensure=False,
        )

    async def publish(self, routing_key: str, message: dict[str, Any]) -> None:
        """Publish ``message`` under ``routing_key``, awaiting the confirm.

        Lazily connects when no channel/exchange is open. The message is sent
        with ``delivery_mode=PERSISTENT`` and publisher confirms enabled, so
        this call blocks until the broker confirms delivery. Any failure -
        including a connect failure, a confirm nack/reject, or a confirm
        timeout - raises :class:`PublishError` (retryable=True) with the
        original cause chained. A returned ``PublishError`` means the message
        was NOT confirmed; the outbox dispatcher MUST treat this as 'row stays
        PENDING, retry'.

        The publish() signature is unchanged.
        """
        if not self._channel or not self._exchange:
            try:
                await self.connect()
            except PublishError:
                raise
            except Exception as exc:  # noqa: BLE001 - connect failure -> PublishError
                raise _build_publish_error(
                    f"Failed to connect to broker for routing key '{routing_key}'",
                    cause=exc,
                ) from exc
        assert self._exchange is not None
        try:
            from pamqp.commands import Basic

            confirmation = await self._exchange.publish(
                aio_pika.Message(
                    body=json.dumps(message).encode(),
                    delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                ),
                routing_key=routing_key,
                timeout=_PUBLISHER_CONFIRM_TIMEOUT,
            )
        except PublishError:
            # Already a typed PublishError from a confirmed failure surfaced by
            # aio-pika (e.g. DeliveryError on mandatory routing). Re-raise as
            # is so the cause/fields survive.
            raise
        except Exception as exc:  # noqa: BLE001 - translate to typed PublishError
            raise _publish_error(
                f"Failed to publish message to routing key '{routing_key}'",
                cause=exc,
            ) from exc

        # publisher_confirms=True makes publish() await the confirm frame.
        # An explicit Nack/Reject (broker could not route/accept the message)
        # is a NOT-published outcome: surface it as PublishError so the outbox
        # row stays PENDING for retry. An Ack (or None on brokers without
        # confirms) is success.
        if confirmation is not None and not isinstance(confirmation, Basic.Ack):
            raise _build_publish_error(
                f"Broker nacked/rejected message for routing key "
                f"'{routing_key}' (confirm={type(confirmation).__name__})",
                cause=None,
            )

    async def close(self) -> None:
        """Close the connection if open. Best-effort: never raises on close."""
        if self._connection:
            try:
                await self._connection.close()
            except Exception:  # noqa: BLE001 - close must not mask publish errors
                pass
            finally:
                self._connection = None
                self._channel = None
                self._exchange = None


rabbitmq_publisher = RabbitMQPublisher()
