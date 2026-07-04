"""Index consumer — receives embeddings, writes to Milvus + Elasticsearch, marks document indexed."""

from __future__ import annotations

import json
import logging

import aio_pika

from copilot.config import settings
from copilot.infrastructure.database.connection import async_session_factory
from copilot.infrastructure.repositories.document import DocumentRepository

logger = logging.getLogger(__name__)


class IndexConsumer:
    async def start(self) -> None:
        connection = await aio_pika.connect_robust(settings.RABBITMQ_URL)
        channel = await connection.channel()
        queue = await channel.declare_queue("document.index", durable=True)

        async with queue.iterator() as queue_iter:
            async for message in queue_iter:
                async with message.process():
                    data = json.loads(message.body)
                    await self._build_index(data)

    async def _build_index(self, data: dict) -> None:
        document_id = data["document_id"]
        chunk_ids = data.get("chunk_ids") or []
        logger.info("Building index for document %s", document_id)

        async with async_session_factory() as session:
            repo = DocumentRepository(session)
            try:
                await repo.update_status(document_id, "INDEXING")
                document = await repo.get_by_id_with_acl(document_id)
                if document is None:
                    raise ValueError(f"Document {document_id} not found")

                chunks = (
                    await repo.get_chunks_by_ids(chunk_ids)
                    if chunk_ids
                    else await repo.get_chunks(document_id)
                )
                department_ids = [acl.department_id for acl in document.acl_entries if acl.department_id]
                role_ids = [acl.role_id for acl in document.acl_entries if acl.role_id]

                from copilot.infrastructure.elasticsearch.client import es_client
                from copilot.infrastructure.milvus.client import milvus_client

                await es_client.ensure_index()
                await milvus_client.ensure_collection()
                await es_client.delete_by_document(document_id)
                await milvus_client.delete_by_document(document_id)

                milvus_rows = []
                for chunk in chunks:
                    embedding = None
                    try:
                        from copilot.infrastructure.redis.client import redis_client

                        embedding = await redis_client.get_embedding(chunk.chunk_hash)
                    except Exception:
                        embedding = None
                    if embedding is None:
                        from copilot.infrastructure.langchain.embeddings import aembed_documents

                        embedding = (await aembed_documents([chunk.chunk_text]))[0]

                    milvus_rows.append(
                        {
                            "id": str(chunk.id),
                            "document_id": document_id,
                            "vector": embedding,
                            "content": chunk.chunk_text,
                            "department_ids": ",".join(department_ids),
                            "role_ids": ",".join(role_ids),
                        }
                    )
                    await es_client.index_chunk(
                        str(chunk.id),
                        {
                            "document_id": document_id,
                            "chunk_text": chunk.chunk_text,
                            "chunk_hash": chunk.chunk_hash,
                            "department_ids": department_ids,
                            "role_ids": role_ids,
                            "title": document.title,
                            "filename": document.filename,
                            "chunk_index": chunk.chunk_index,
                        },
                    )

                if milvus_rows:
                    await milvus_client.insert(milvus_rows)

                await repo.update_status(document_id, "INDEXED")
                await session.commit()
            except Exception:
                logger.exception("Failed to build index for document %s", document_id)
                await session.rollback()
                await repo.update_status(document_id, "FAILED")
                await session.commit()
                raise
