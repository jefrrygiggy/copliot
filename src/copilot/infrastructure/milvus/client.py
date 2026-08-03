"""Milvus client with lazy initialization."""

from contextlib import suppress
from typing import Any

from copilot.config import settings


def _doc_filter(document_ids: list[str] | None = None) -> str | None:
    if not document_ids:
        return None
    quoted = ", ".join(f'"{doc_id}"' for doc_id in document_ids)
    return f"document_id in [{quoted}]"


class MilvusClientWrapper:
    def __init__(self) -> None:
        self._client: Any = None
        self.collection_name = settings.MILVUS_COLLECTION

    @property
    def client(self) -> Any:
        if self._client is None:
            from pymilvus import MilvusClient

            self._client = MilvusClient(
                uri=f"http://{settings.MILVUS_HOST}:{settings.MILVUS_PORT}"
            )
        return self._client

    async def ensure_collection(self) -> None:
        try:
            if not self.client.has_collection(self.collection_name):
                from pymilvus import CollectionSchema, DataType, FieldSchema
                from pymilvus.milvus_client.index import IndexParams

                schema = CollectionSchema(
                    [
                        FieldSchema("id", DataType.VARCHAR, max_length=36, is_primary=True),
                        FieldSchema("document_id", DataType.VARCHAR, max_length=36),
                        FieldSchema("vector", DataType.FLOAT_VECTOR, dim=settings.EMBEDDING_DIMENSION),
                        FieldSchema("content", DataType.VARCHAR, max_length=65535),
                        FieldSchema("department_ids", DataType.VARCHAR, max_length=2048),
                        FieldSchema("role_ids", DataType.VARCHAR, max_length=2048),
                    ]
                )
                self.client.create_collection(
                    collection_name=self.collection_name,
                    schema=schema,
                )
                index_params = IndexParams()
                index_params.add_index(
                    field_name="vector",
                    index_type="IVF_FLAT",
                    metric_type="COSINE",
                    params={"nlist": 128},
                )
                self.client.create_index(
                    collection_name=self.collection_name,
                    index_params=index_params,
                )
            # Ensure collection is loaded into memory for search
            self.client.load_collection(self.collection_name)
        except Exception:
            pass

    async def search(
        self,
        query_vector: list[float],
        top_k: int = 20,
        user_id: str = "",
        document_ids: list[str] | None = None,
    ) -> list[dict]:
        """Vector search with optional document-id ACL filtering."""
        try:
            kwargs: dict[str, Any] = {
                "collection_name": self.collection_name,
                "data": [query_vector],
                "limit": top_k,
                "output_fields": ["document_id", "content", "department_ids", "role_ids"],
            }
            expr = _doc_filter(document_ids)
            if expr:
                kwargs["filter"] = expr
            results = self.client.search(**kwargs)
            docs: list[dict] = []
            for hits in results:
                for hit in hits:
                    entity = hit.get("entity", {})
                    docs.append(
                        {
                            "id": hit.get("id", ""),
                            "content": entity.get("content", ""),
                            "score": 1.0 - float(hit.get("distance", 1.0)),
                            "source": entity.get("document_id", ""),
                            "document_id": entity.get("document_id", ""),
                            "department_ids": entity.get("department_ids", ""),
                            "role_ids": entity.get("role_ids", ""),
                        }
                    )
            return docs
        except Exception:
            return []

    async def insert(self, data: list[dict]) -> None:
        try:
            self.client.insert(collection_name=self.collection_name, data=data)
            self.client.flush(self.collection_name)
            # Reload collection so new data is searchable
            self.client.load_collection(self.collection_name)
        except Exception:
            pass

    async def delete_by_document(self, document_id: str) -> None:
        with suppress(Exception):
            self.client.delete(
                collection_name=self.collection_name,
                filter=f'document_id == "{document_id}"',
            )


milvus_client = MilvusClientWrapper()
