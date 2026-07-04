"""Elasticsearch client with lazy initialization."""

from typing import Any

from copilot.config import settings


class ElasticsearchClient:
    def __init__(self) -> None:
        self._client: Any = None
        self.index_name = "document_chunks"

    @property
    def client(self) -> Any:
        if self._client is None:
            from elasticsearch import AsyncElasticsearch

            self._client = AsyncElasticsearch(settings.ELASTICSEARCH_URL)
        return self._client

    async def ensure_index(self) -> None:
        # ES 8.x's indices.exists() can return a 400 in some setups; treat any
        # error as "unknown, try to create". If creation hits resource_already
        # exists, the index is already there — swallow and move on.
        try:
            exists = await self.client.indices.exists(index=self.index_name)
        except Exception:
            exists = False
        if exists:
            return
        try:
            await self.client.indices.create(
                index=self.index_name,
                mappings={
                    "properties": {
                        "document_id": {"type": "keyword"},
                        "chunk_text": {"type": "text"},
                        "chunk_hash": {"type": "keyword"},
                        "department_ids": {"type": "keyword"},
                        "role_ids": {"type": "keyword"},
                        "title": {"type": "text"},
                        "filename": {"type": "keyword"},
                        "chunk_index": {"type": "integer"},
                    }
                },
            )
        except Exception as e:
            # resource_already_exists_exception -> fine, index is ready.
            if "resource_already_exists" not in str(e).lower():
                raise

    async def search(
        self,
        query: str,
        top_k: int = 20,
        user_id: str = "",
        document_ids: list[str] | None = None,
    ) -> list[dict]:
        """Full-text search with optional document-id ACL filtering."""
        try:
            es_query: dict[str, Any] = {"match": {"chunk_text": {"query": query}}}
            if document_ids is not None:
                if not document_ids:
                    return []
                es_query = {
                    "bool": {
                        "must": [es_query],
                        "filter": [{"terms": {"document_id": document_ids}}],
                    }
                }

            result = await self.client.search(
                index=self.index_name,
                query=es_query,
                size=top_k,
            )
            hits = result["hits"]["hits"]
            return [
                {
                    "id": hit["_id"],
                    "content": hit["_source"].get("chunk_text", ""),
                    "score": hit["_score"] or 0.0,
                    "source": hit["_source"].get("document_id", ""),
                    "document_id": hit["_source"].get("document_id", ""),
                    "department_ids": hit["_source"].get("department_ids", []),
                    "role_ids": hit["_source"].get("role_ids", []),
                    "title": hit["_source"].get("title", ""),
                    "filename": hit["_source"].get("filename", ""),
                }
                for hit in hits
            ]
        except Exception:
            return []

    async def index_chunk(self, chunk_id: str, data: dict) -> None:
        try:
            await self.client.index(index=self.index_name, id=chunk_id, document=data)
        except Exception:
            pass

    async def delete_by_document(self, document_id: str) -> None:
        try:
            await self.client.delete_by_query(
                index=self.index_name,
                query={"term": {"document_id": document_id}},
            )
        except Exception:
            pass

    async def close(self) -> None:
        if self._client:
            await self._client.close()


es_client = ElasticsearchClient()
