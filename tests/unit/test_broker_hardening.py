"""Unit tests for broker hardening (subtask t2-broker-hardening).

Verifies the contract guarantees owned by the broker-hardening subtask:

* topology: ``declare_topology`` declares the durable exchange 'copilot', the
  durable DLX 'copilot.dlx', the durable DLQs bound to the DLX with exact
  routing keys, and the durable work queues with ``x-dead-letter-exchange`` /
  ``x-dead-letter-routing-key`` args bound to the main exchange - all
  idempotently and in dependency order,
* persistence: every published message carries
  ``delivery_mode=PERSISTENT``,
* publisher confirms: ``connect`` opens the channel with
  ``publisher_confirms=True``; ``publish`` awaits the confirm and raises
  ``PublishError`` (retryable=True) on an explicit Nack/Reject frame or a
  publish exception (timeout/DeliveryError),
* single source of truth: publisher.connect delegates to
  ``topology.declare_topology`` instead of inline declares,
* connect failure surfaces as PublishError (never swallowed, no infinite retry).

External infra (RabbitMQ) is faked via a ``FakeAioPikaChannel`` modeling the
aio-pika channel-like surface that ``declare_topology`` and the publisher
expect (``declare_exchange``/``declare_queue``/``queue.bind``/``publish``).
This is the same fake shape t6 coordinates against.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pamqp.commands import Basic

from copilot.domain.document.exceptions import PublishError
from copilot.infrastructure.rabbitmq import topology
from copilot.infrastructure.rabbitmq.publisher import RabbitMQPublisher


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
class FakeQueue:
    """Records binds so tests can assert DLQ/work-queue wiring."""

    def __init__(self, name: str, args: dict[str, Any] | None = None) -> None:
        self.name = name
        self.arguments = args or {}
        self.binds: list[tuple[Any, str]] = []

    async def bind(self, exchange: Any, routing_key: str) -> None:
        self.binds.append((exchange, routing_key))


class FakeExchange:
    def __init__(self, name: str, exchange_type: Any, durable: bool) -> None:
        self.name = name
        self.exchange_type = exchange_type
        self.durable = durable
        # Default: an ack confirm. Tests override for nack/exception cases.
        self.next_publish_return: Any = Basic.Ack()
        self.publish_side_effect: Exception | None = None
        self.published: list[tuple[Any, str]] = []

    async def publish(self, message: Any, routing_key: str, *, timeout: float | None = None) -> Any:
        self.published.append((message, routing_key))
        if self.publish_side_effect is not None:
            raise self.publish_side_effect
        return self.next_publish_return


class FakeChannel:
    """Minimal aio-pika channel-like object.

    Exposes ``declare_exchange`` / ``declare_queue`` / ``queue.bind`` (via the
    returned FakeQueue) and ``get_exchange``. Records every declaration so
    tests assert topology wiring and dependency order without a live broker.
    """

    def __init__(self) -> None:
        self.exchanges: dict[str, FakeExchange] = {}
        self.queues: dict[str, FakeQueue] = {}
        self.declare_order: list[str] = []

    async def declare_exchange(self, name: str, exchange_type: Any = None, durable: bool = False) -> FakeExchange:
        self.declare_order.append(f"exchange:{name}")
        if name in self.exchanges:
            # Idempotent re-declare returns the same object (broker no-op).
            return self.exchanges[name]
        ex = FakeExchange(name, exchange_type, durable)
        self.exchanges[name] = ex
        return ex

    async def declare_queue(
        self,
        name: str,
        durable: bool = False,
        arguments: dict[str, Any] | None = None,
    ) -> FakeQueue:
        self.declare_order.append(f"queue:{name}")
        if name in self.queues:
            return self.queues[name]
        q = FakeQueue(name, arguments)
        self.queues[name] = q
        return q

    async def get_exchange(self, name: str, *, ensure: bool = True) -> FakeExchange:
        return self.exchanges[name]


# ---------------------------------------------------------------------------
# Topology
# ---------------------------------------------------------------------------
class TestTopology:
    async def test_declare_topology_creates_exchange_dlx_queues_dlqs(self) -> None:
        channel = FakeChannel()
        await topology.declare_topology(channel)

        # Main topic exchange (durable).
        assert topology.EXCHANGE_NAME in channel.exchanges
        main = channel.exchanges[topology.EXCHANGE_NAME]
        assert main.durable is True

        # Dead-letter direct exchange (durable).
        assert topology.DLX_NAME in channel.exchanges
        dlx = channel.exchanges[topology.DLX_NAME]
        assert dlx.durable is True

    async def test_declare_topology_declares_each_dlq_bound_to_dlx(self) -> None:
        channel = FakeChannel()
        await topology.declare_topology(channel)

        for q in topology.WORK_QUEUE_NAMES:
            dlq = channel.queues[topology.dlq_name(q)]
            # The DLQ is bound to the DLX with its exact routing key.
            assert (dlx_ref := channel.exchanges[topology.DLX_NAME]) in [ex for ex, _ in dlq.binds]
            assert (dlx_ref, topology.dlq_name(q)) in dlq.binds

    async def test_declare_topology_work_queues_have_dlx_args(self) -> None:
        channel = FakeChannel()
        await topology.declare_topology(channel)

        for q in topology.WORK_QUEUE_NAMES:
            queue = channel.queues[q]
            assert queue.arguments["x-dead-letter-exchange"] == topology.DLX_NAME
            assert queue.arguments["x-dead-letter-routing-key"] == topology.dlq_name(q)
            # Bound to the main topic exchange with the queue name as rk.
            main = channel.exchanges[topology.EXCHANGE_NAME]
            assert (main, q) in queue.binds

    async def test_declare_topology_dlq_before_work_queue(self) -> None:
        """DLQs are declared before their work queue so DLX routing exists."""
        channel = FakeChannel()
        await topology.declare_topology(channel)

        # For each queue, the DLQ declaration precedes the work-queue declaration.
        for q in topology.WORK_QUEUE_NAMES:
            dlq_idx = channel.declare_order.index(f"queue:{topology.dlq_name(q)}")
            wq_idx = channel.declare_order.index(f"queue:{q}")
            assert dlq_idx < wq_idx

    async def test_declare_topology_is_idempotent(self) -> None:
        channel = FakeChannel()
        await topology.declare_topology(channel)
        # Second call returns the same objects; no duplication.
        main_before = channel.exchanges[topology.EXCHANGE_NAME]
        await topology.declare_topology(channel)
        assert channel.exchanges[topology.EXCHANGE_NAME] is main_before
        assert len(channel.queues) == len(topology.WORK_QUEUE_NAMES) * 2

    async def test_routing_keys_equal_queue_names(self) -> None:
        assert tuple(topology.ROUTING_KEYS) == topology.WORK_QUEUE_NAMES
        assert set(topology.WORK_QUEUE_NAMES) == {
            "document.parse",
            "document.embed",
            "document.index",
            "knowledge_gap.reverify",
        }

    def test_dlq_name_helper(self) -> None:
        assert topology.dlq_name("document.parse") == "document.parse.dlq"
        assert topology.dlq_name("document.embed") == "document.embed.dlq"

    def test_work_queue_args(self) -> None:
        args = topology.work_queue_args("document.index")
        assert args == {
            "x-dead-letter-exchange": topology.DLX_NAME,
            "x-dead-letter-routing-key": "document.index.dlq",
        }


# ---------------------------------------------------------------------------
# Publisher confirms + persistence
# ---------------------------------------------------------------------------
def _publisher_with_channel() -> tuple[RabbitMQPublisher, FakeChannel, FakeExchange]:
    pub = RabbitMQPublisher()
    channel = FakeChannel()
    exchange = channel.exchanges[topology.EXCHANGE_NAME] = FakeExchange(topology.EXCHANGE_NAME, None, durable=True)
    pub._channel = channel  # type: ignore[assignment]
    pub._exchange = exchange  # type: ignore[assignment]
    return pub, channel, exchange


class TestPublisherConfirmsAndPersistence:
    async def test_publish_sets_persistent_delivery_mode(self) -> None:
        pub, _channel, exchange = _publisher_with_channel()
        await pub.publish("document.parse", {"document_id": "1"})
        assert exchange.published, "publish was not called"
        message, routing_key = exchange.published[0]
        assert routing_key == "document.parse"
        import aio_pika

        assert message.delivery_mode == aio_pika.DeliveryMode.PERSISTENT
        # Body is JSON-encoded.
        assert json.loads(message.body) == {"document_id": "1"}

    async def test_publish_awaits_ack_confirm_and_returns(self) -> None:
        pub, _channel, exchange = _publisher_with_channel()
        exchange.next_publish_return = Basic.Ack()
        # Must not raise on ack.
        await pub.publish("document.embed", {"document_id": "9"})

    async def test_publish_none_confirm_is_success(self) -> None:
        """Brokers without confirms return None; that is a published success."""
        pub, _channel, exchange = _publisher_with_channel()
        exchange.next_publish_return = None
        await pub.publish("document.index", {"document_id": "2"})

    async def test_publish_nack_raises_publish_error(self) -> None:
        pub, _channel, exchange = _publisher_with_channel()
        exchange.next_publish_return = Basic.Nack()
        with pytest.raises(PublishError) as exc_info:
            await pub.publish("document.parse", {"document_id": "3"})
        assert exc_info.value.retryable is True

    async def test_publish_reject_raises_publish_error(self) -> None:
        pub, _channel, exchange = _publisher_with_channel()
        exchange.next_publish_return = Basic.Reject()
        with pytest.raises(PublishError):
            await pub.publish("document.parse", {"document_id": "4"})

    async def test_publish_exception_raises_retryable_publish_error(self) -> None:
        """A DeliveryError / timeout from publish surfaces as PublishError."""
        pub, _channel, exchange = _publisher_with_channel()
        exchange.publish_side_effect = RuntimeError("confirm timeout")
        with pytest.raises(PublishError) as exc_info:
            await pub.publish("document.parse", {"document_id": "5"})
        assert exc_info.value.retryable is True
        assert exc_info.value.cause is not None


class TestPublisherConnectUsesTopology:
    async def test_connect_opens_publisher_confirms_channel_and_declares_topology(
        self,
    ) -> None:
        """connect() must open channel(publisher_confirms=True) and call
        declare_topology instead of inline declares."""
        pub = RabbitMQPublisher()
        fake_conn = MagicMock()
        fake_channel = MagicMock()
        fake_channel.channel = MagicMock()  # not used
        fake_conn.channel = AsyncMock(return_value=fake_channel)
        fake_conn.close = AsyncMock()

        # channel(publisher_confirms=True) -> fake_channel with get_exchange.
        async def channel_factory(publisher_confirms: bool = True, **_: Any) -> Any:
            assert publisher_confirms is True, "publisher confirms must be enabled"
            return fake_channel

        fake_conn.channel = channel_factory  # type: ignore[assignment]
        fake_channel.get_exchange = AsyncMock(return_value=MagicMock())

        with (
            patch(
                "copilot.infrastructure.rabbitmq.publisher.declare_topology",
                new=AsyncMock(),
            ) as declare_mock,
            patch(
                "copilot.infrastructure.rabbitmq.publisher.aio_pika.connect_robust",
                new=AsyncMock(return_value=fake_conn),
            ),
        ):
            await pub.connect()

        declare_mock.assert_awaited_once_with(fake_channel)

    async def test_connect_failure_surfaces_as_publish_error(self) -> None:
        """A connect failure during publish() is translated to PublishError."""
        pub = RabbitMQPublisher()
        with (
            patch.object(pub, "connect", new=AsyncMock(side_effect=RuntimeError("amqp refused"))),
            pytest.raises(PublishError) as exc_info,
        ):
            await pub.publish("document.parse", {"document_id": "1"})
        assert exc_info.value.retryable is True
        assert exc_info.value.cause is not None


class TestPublisherClose:
    async def test_close_resets_state(self) -> None:
        pub = RabbitMQPublisher()
        conn = MagicMock()
        conn.close = AsyncMock()
        pub._connection = conn  # type: ignore[assignment]
        await pub.close()
        assert pub._connection is None
        assert pub._channel is None
        assert pub._exchange is None

    async def test_close_swallows_failure(self) -> None:
        pub = RabbitMQPublisher()
        conn = MagicMock()
        conn.close = AsyncMock(side_effect=RuntimeError("already closed"))
        pub._connection = conn  # type: ignore[assignment]
        await pub.close()  # must not raise
        assert pub._connection is None
