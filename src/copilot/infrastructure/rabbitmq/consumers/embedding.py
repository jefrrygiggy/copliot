"""Embedding consumer — receives chunks, generates BGE embeddings, publishes index message."""

from __future__ import annotations

import json
import logging

import aio_pika

from copilot.config import settings
from copilot.infrastructure.database.connection import async_session_factory
from copilot.infrastructure.repositories.document import DocumentRepository

logger = logging.getLogger(__name__)


class EmbeddingConsumer:
    async def start(self) -> None:
        connection = await aio_pika.connect_robust(settings.RABBITMQ_URL)
        channel = await connection.channel()
        queue = await channel.declare_queue("document.embed", durable=True)

        async with queue.iterator() as queue_iter:
            async for message in queue_iter:
                async with message.process():
                    data = json.loads(message.body)
                    await self._generate_embeddings(data)

    async def _generate_embeddings(self, data: dict) -> None:
        document_id = data["document_id"]
        chunk_ids = data.get("chunk_ids") or []
        logger.info("Generating embeddings for document %s", document_id)

        async with async_session_factory() as session:
            repo = DocumentRepository(session)
            try:
                await repo.update_status(document_id, "EMBEDDING")
                chunks = (
                    await repo.get_chunks_by_ids(chunk_ids)
                    if chunk_ids
                    else await repo.get_chunks(document_id)
                )

                cached_embeddings: dict[str, list[float]] = {}
                missing_chunks = []
                try:
                    from copilot.infrastructure.redis.client import redis_client

                    for chunk in chunks:
                        cached = await redis_client.get_embedding(chunk.chunk_hash)
                        if cached is None:
                            missing_chunks.append(chunk)
                        else:
                            cached_embeddings[str(chunk.id)] = cached
                except Exception:
                    missing_chunks = list(chunks)

                if missing_chunks:
                    from copilot.infrastructure.langchain.embeddings import aembed_documents

                    embeddings = await aembed_documents([chunk.chunk_text for chunk in missing_chunks])
                    for chunk, embedding in zip(missing_chunks, embeddings, strict=False):
                        cached_embeddings[str(chunk.id)] = embedding
                        try:
                            from copilot.infrastructure.redis.client import redis_client

                            await redis_client.set_embedding(chunk.chunk_hash, embedding)
                        except Exception:
                            pass

                await repo.update_status(document_id, "EMBEDDED")
                await session.commit()

                from copilot.infrastructure.rabbitmq.publisher import rabbitmq_publisher

                await rabbitmq_publisher.publish(
                    "document.index",
                    {"document_id": document_id, "chunk_ids": [str(chunk.id) for chunk in chunks]},
                )
            except Exception:
                logger.exception("Failed to generate embeddings for document %s", document_id)
                await session.rollback()
                await repo.update_status(document_id, "FAILED")
                await session.commit()
                raise
