"""LlamaIndex-native ingestion for the v2 document-access layer.

Embeddings are pre-computed upstream (Redis cache or ``aembed_documents`` in
the embedding consumer) and attached to ``TextNode``\\ s; an
``IngestionPipeline`` with *empty* transformations forwards them straight to
``MilvusVectorStore.async_add`` (``arun`` writes only nodes whose
``embedding`` is non-None). The BM25 leg of retrieval no longer has its own
index - it scores the chunk corpus directly from MySQL
(:func:`copilot.infrastructure.llamaindex.bm25.bm25_aretrieve`) - so there is
no ES double-write to keep in sync.

ACL provenance (``department_ids``/``role_ids`` comma-joined, ``title``,
``filename``, ``chunk_index``) is stored as first-class scalar fields so
retrieval can push an ``IN`` filter down to the storage layer (pre-filter)
instead of post-fetching and filtering in Python.

``document_id`` is set via the ``NodeRelationship.SOURCE`` relationship - the
LlamaIndex idiom - because ``ref_doc_id`` is a read-only property derived from
``relationships[SOURCE]`` and NOT a ``TextNode`` constructor kwarg (passing it
is silently ignored). ``node_to_metadata_dict`` then writes
``metadata['document_id'] = metadata['doc_id'] = node.ref_doc_id`` from that
SOURCE relationship, regardless of what is in ``node.metadata``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.schema import (
    NodeRelationship,
    RelatedNodeInfo,
    TextNode,
)

from copilot.infrastructure.database.models.document import (
    DocumentChunkModel,
    DocumentModel,
)
from copilot.infrastructure.llamaindex.vector_stores import get_milvus_vector_store

logger = logging.getLogger(__name__)


def build_text_nodes(
    chunks: Sequence[DocumentChunkModel],
    document: DocumentModel,
    embeddings: dict[str, list[float]],
) -> list[TextNode]:
    """Build LlamaIndex ``TextNode``\\ s from DB chunk rows + pre-computed embeddings.

    ``embeddings`` is keyed by chunk id (str). A chunk whose embedding is missing
    is still built (embedding=None); the pipeline will skip writing it - callers
    should ensure every chunk has an embedding before calling ``ingest_nodes``.
    """
    department_ids = [acl.department_id for acl in document.acl_entries if acl.department_id]
    role_ids = [acl.role_id for acl in document.acl_entries if acl.role_id]
    doc_id = str(document.id)

    nodes: list[TextNode] = []
    for chunk in chunks:
        # Parent rows are context containers, not retrieval candidates. Their
        # children carry precise embeddings/BM25 terms and reference them.
        if getattr(chunk, "chunk_type", "child") == "parent":
            continue
        node = TextNode(
            id_=str(chunk.id),
            text=chunk.chunk_text,
            embedding=embeddings.get(str(chunk.id)),
            # ref_doc_id is a READ-ONLY property derived from
            # relationships[NodeRelationship.SOURCE]; passing ref_doc_id=... to
            # __init__ is silently ignored (it is not a TextNode field, just
            # swallowed by **kwargs). Setting the SOURCE relationship is the
            # ONLY way to populate the `document_id` column - node_to_metadata_dict
            # then writes metadata['document_id'] = metadata['doc_id'] =
            # node.ref_doc_id, which MilvusVectorStore.adelete filters on.
            relationships={
                NodeRelationship.SOURCE: RelatedNodeInfo(node_id=doc_id),
            },
            metadata={
                "department_ids": ",".join(department_ids),
                "role_ids": ",".join(role_ids),
                "title": document.title,
                "filename": document.filename,
                "chunk_index": chunk.chunk_index,
                "chunk_hash": chunk.chunk_hash,
                "chunk_type": getattr(chunk, "chunk_type", "child"),
                "parent_chunk_id": getattr(chunk, "parent_chunk_id", None) or "",
                "chunk_strategy": getattr(chunk, "chunk_strategy", "fixed_window"),
                "section_title": (getattr(chunk, "chunk_metadata", {}) or {}).get("section_title", ""),
            },
        )
        nodes.append(node)
    return nodes


async def ingest_nodes(nodes: list[TextNode]) -> None:
    """Write nodes to the Milvus v2 collection.

    The Milvus collection is created at ``MilvusVectorStore`` construction
    (synchronous, guarded by ``_collection_initialized``). BM25 retrieval
    reads its corpus from MySQL, so there is no second store to write
    here - the chunk rows are already in the DB (written by the parse/embed
    pipeline before indexing).
    """
    if not nodes:
        return

    milvus_vs = get_milvus_vector_store()

    # Empty transformations: embeddings are already attached, so we only want
    # the pipeline's vector-store write step (nodes-with-embeddings -> async_add).
    pipeline = IngestionPipeline(transformations=[], vector_store=milvus_vs)
    await pipeline.arun(nodes=nodes)


async def delete_document_from_stores(document_id: str) -> None:
    """Idempotent pre-index cleanup: drop a document's nodes from the v2 store.

    Only Milvus is touched - BM25 reads from the DB ``document_chunks`` table,
    which is managed by the parse/delete pipeline (not here). A failed delete
    must not abort the (re)insert; re-insert with the same ``id_`` upserts in
    place, so a lingering stale node simply gets overwritten rather than
    duplicated.
    """
    milvus_vs = get_milvus_vector_store()
    try:
        await milvus_vs.adelete(ref_doc_id=document_id)
    except Exception:
        logger.warning("Milvus delete failed for doc %s", document_id, exc_info=True)
