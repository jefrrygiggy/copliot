"""Document parse consumer — receives parse messages, extracts text, chunks it."""

from __future__ import annotations

import hashlib
import json
import logging
from uuid import uuid4

import aio_pika

from copilot.application.document.chunker import split_text
from copilot.application.document.parsers import extract_text
from copilot.config import settings
from copilot.infrastructure.database.connection import async_session_factory
from copilot.infrastructure.database.models.document import DocumentChunkModel
from copilot.infrastructure.repositories.document import DocumentRepository

logger = logging.getLogger(__name__)


class DocumentParseConsumer:
    async def start(self) -> None:
        connection = await aio_pika.connect_robust(settings.RABBITMQ_URL)
        channel = await connection.channel()
        queue = await channel.declare_queue("document.parse", durable=True)

        async with queue.iterator() as queue_iter:
            async for message in queue_iter:
                async with message.process():
                    data = json.loads(message.body)
                    await self._parse_document(data)

    async def _parse_document(self, data: dict) -> None:
        document_id = data["document_id"]
        object_key = data["object_key"]
        file_type = data["file_type"]
        logger.info("Parsing document %s (type=%s)", document_id, file_type)

        async with async_session_factory() as session:
            repo = DocumentRepository(session)
            try:
                await repo.update_status(document_id, "PARSING")
                await repo.delete_chunks(document_id)

                from copilot.infrastructure.minio.client import minio_client

                file_bytes = await minio_client.download(object_key)
                text = await extract_text(file_bytes, file_type)
                chunks_text = split_text(text)

                chunks = [
                    DocumentChunkModel(
                        id=str(uuid4()),
                        document_id=document_id,
                        chunk_index=index,
                        chunk_text=chunk_text,
                        chunk_hash=hashlib.sha256(chunk_text.encode("utf-8")).hexdigest(),
                    )
                    for index, chunk_text in enumerate(chunks_text)
                ]
                if chunks:
                    await repo.add_chunks(chunks)

                await repo.update_status(document_id, "PARSED")
                await session.commit()

                from copilot.infrastructure.rabbitmq.publisher import rabbitmq_publisher

                await rabbitmq_publisher.publish(
                    "document.embed",
                    {"document_id": document_id, "chunk_ids": [str(chunk.id) for chunk in chunks]},
                )
            except Exception:
                logger.exception("Failed to parse document %s", document_id)
                await session.rollback()
                await repo.update_status(document_id, "FAILED")
                await session.commit()
                raise
