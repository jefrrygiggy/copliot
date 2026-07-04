import json

import aio_pika

from copilot.config import settings


class RabbitMQPublisher:
    def __init__(self) -> None:
        self._connection: aio_pika.RobustConnection | None = None
        self._channel: aio_pika.RobustChannel | None = None
        self._exchange: aio_pika.RobustExchange | None = None

    async def connect(self) -> None:
        self._connection = await aio_pika.connect_robust(settings.RABBITMQ_URL)
        self._channel = await self._connection.channel()
        self._exchange = await self._channel.declare_exchange(
            "copilot", aio_pika.ExchangeType.TOPIC, durable=True
        )
        for queue_name in ["document.parse", "document.embed", "document.index"]:
            queue = await self._channel.declare_queue(queue_name, durable=True)
            await queue.bind(self._exchange, routing_key=queue_name)

    async def publish(self, routing_key: str, message: dict) -> None:
        if not self._channel or not self._exchange:
            await self.connect()
        assert self._exchange is not None
        await self._exchange.publish(
            aio_pika.Message(body=json.dumps(message).encode()),
            routing_key=routing_key,
        )

    async def close(self) -> None:
        if self._connection:
            await self._connection.close()


rabbitmq_publisher = RabbitMQPublisher()
