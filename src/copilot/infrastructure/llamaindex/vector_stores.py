"""LlamaIndex-native Milvus vector store for the document-access layer.

This owns the *dense* leg of hybrid retrieval (the lexical leg is served by
Elasticsearch, see :mod:`copilot.infrastructure.elasticsearch`). It writes
into a dedicated ``_v2`` collection whose schema is owned by LlamaIndex, so
the legacy ``document_chunks`` data is left intact and migratable.

ACL metadata (``document_id``, ``department_ids``, ``role_ids``) is stored as
first-class scalar fields so retrieval can push an ``IN`` filter down to the
storage layer (pre-filter) instead of post-fetching and filtering in Python.

The store is a lazy singleton: heavy client construction happens on first
use, mirroring the existing client pattern so app startup stays cheap.
"""

from __future__ import annotations

import logging
from typing import Any

from copilot.config import settings

logger = logging.getLogger(__name__)

_milvus_store: Any = None


def _milvus_scalar_fields() -> tuple[list[str], list[str]]:
    """Names and pymilvus DataTypes for ACL + provenance scalar columns.

    ``document_id`` is intentionally absent here: it is created by
    ``doc_id_field="document_id"`` in ``get_milvus_vector_store`` and populated
    from ``node.ref_doc_id`` (see ``ingest.build_text_nodes``). Listing it again
    would make ``_add_fields_to_schema`` call ``add_field("document_id")`` twice.

    ``department_ids``/``role_ids`` are comma-joined lists kept as VARCHAR so
    they survive Milvus' scalar filter (no array-equality on VARCHAR lists).
    ``chunk_hash`` is deliberately NOT a scalar field - it rides in Milvus'
    dynamic ``$meta`` JSON (LlamaIndex enables ``enable_dynamic_field=True``);
    ES still gets it as a first-class keyword via ``metadata_mappings``.
    """
    from pymilvus import DataType

    names = [
        "department_ids",
        "role_ids",
        "title",
        "filename",
        "chunk_index",
        "document_version",
    ]
    types = [
        DataType.VARCHAR,  # department_ids  (comma-joined)
        DataType.VARCHAR,  # role_ids        (comma-joined)
        DataType.VARCHAR,  # title
        DataType.VARCHAR,  # filename
        DataType.INT64,    # chunk_index
        DataType.INT64,    # document_version (active-version isolation)
    ]
    return names, types


def get_milvus_vector_store() -> Any:
    """Return the singleton LlamaIndex MilvusVectorStore.

    COSINE metric matches the legacy collection. ``dim`` is read from settings
    so a BGE model swap (1024 -> other) just needs an env change + reindex.
    """
    global _milvus_store
    if _milvus_store is not None:
        return _milvus_store

    from llama_index.vector_stores.milvus import MilvusVectorStore

    names, types = _milvus_scalar_fields()
    _milvus_store = MilvusVectorStore(
        uri=f"http://{settings.MILVUS_HOST}:{settings.MILVUS_PORT}",
        collection_name=settings.LLAMAINDEX_MILVUS_COLLECTION,
        dim=settings.EMBEDDING_DIMENSION,
        similarity_metric="COSINE",
        doc_id_field="document_id",  # auto-creates `document_id` VARCHAR col; adelete filters on it
        text_key="text",  # MUST be 'text' (matches TextNode.dict()['text']); 'content' would KeyError
        scalar_field_names=names,
        scalar_field_types=types,
        overwrite=False,
        use_async_client=True,
        consistency_level="Bounded",
    )
    logger.info(
        "MilvusVectorStore ready (collection=%s, dim=%d, cosine)",
        settings.LLAMAINDEX_MILVUS_COLLECTION,
        settings.EMBEDDING_DIMENSION,
    )
    return _milvus_store


_parent_milvus_store: Any = None


def get_milvus_parent_vector_store() -> Any:
    """Return the singleton Milvus store for parent (section-level) chunks.

    Parents live in a dedicated collection with the same schema so the dense
    leg can run a separate parent query (``chunk_type`` filtering inside the
    serving child collection would require a schema migration). Parent vectors
    are the normalized mean of their children's embeddings — BGE's 512-token
    window cannot embed a 1000-token parent directly.
    """
    global _parent_milvus_store
    if _parent_milvus_store is not None:
        return _parent_milvus_store

    from llama_index.vector_stores.milvus import MilvusVectorStore

    names, types = _milvus_scalar_fields()
    _parent_milvus_store = MilvusVectorStore(
        uri=f"http://{settings.MILVUS_HOST}:{settings.MILVUS_PORT}",
        collection_name=settings.LLAMAINDEX_MILVUS_PARENT_COLLECTION,
        dim=settings.EMBEDDING_DIMENSION,
        similarity_metric="COSINE",
        doc_id_field="document_id",
        text_key="text",
        scalar_field_names=names,
        scalar_field_types=types,
        overwrite=False,
        use_async_client=True,
        consistency_level="Bounded",
    )
    logger.info(
        "MilvusVectorStore ready (parent collection=%s, dim=%d, cosine)",
        settings.LLAMAINDEX_MILVUS_PARENT_COLLECTION,
        settings.EMBEDDING_DIMENSION,
    )
    return _parent_milvus_store
