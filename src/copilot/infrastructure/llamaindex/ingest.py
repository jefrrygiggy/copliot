"""LlamaIndex-native ingestion for the v2 document-access layer.

Embeddings are pre-computed upstream (Redis cache or ``aembed_documents`` in
the embedding consumer) and attached to ``TextNode``\\ s; an
``IngestionPipeline`` with *empty* transformations forwards them straight to
``MilvusVectorStore.async_add`` (``arun`` writes only nodes whose
``embedding`` is non-None). Child nodes go to the main collection; parent
(section-level) nodes — whose vectors are the normalized mean of their
children's — go to the dedicated parent collection
(:func:`ingest_parent_nodes`). The lexical leg is served by Elasticsearch,
dual-written from the index consumer
(:mod:`copilot.infrastructure.elasticsearch.pipeline`).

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

import json
import logging
import math
from collections.abc import Sequence
from typing import Any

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
from copilot.infrastructure.llamaindex.vector_stores import (
    get_milvus_parent_vector_store,
    get_milvus_vector_store,
)

logger = logging.getLogger(__name__)


def parent_mean_embeddings(
    chunks: Sequence[DocumentChunkModel],
    child_embeddings: dict[str, list[float]],
) -> dict[str, list[float]]:
    """Derive normalized parent vectors from each parent's embedded children.

    Keeping this calculation next to the node builders gives the asynchronous
    consumer, demo seed, and manual reindex command one identical dual-index
    contract.  Parents without an embedded child remain available to the
    Elasticsearch lexical leg but are intentionally omitted from Milvus.
    """
    groups: dict[str, list[list[float]]] = {}
    for chunk in chunks:
        if getattr(chunk, "chunk_type", "child") != "child":
            continue
        parent_id = getattr(chunk, "parent_chunk_id", None)
        vector = child_embeddings.get(str(chunk.id))
        if not parent_id or not vector:
            continue
        groups.setdefault(str(parent_id), []).append(vector)

    result: dict[str, list[float]] = {}
    for parent_id, vectors in groups.items():
        dimension = len(vectors[0])
        mean = [
            sum(vector[index] for vector in vectors) / len(vectors)
            for index in range(dimension)
        ]
        norm = math.sqrt(sum(component * component for component in mean)) or 1.0
        result[parent_id] = [component / norm for component in mean]
    return result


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
        chunk_metadata = getattr(chunk, "chunk_metadata", {}) or {}
        # The chunk row is authoritative here: while a replacement version is
        # being indexed, ``document.active_version`` still points at the old
        # serving version. Falling back keeps legacy fixtures/schema usable
        # during the rolling migration, but persisted rows always supply the
        # explicit chunk version.
        document_version = int(
            getattr(chunk, "document_version", None)
            or getattr(document, "active_version", None)
            or getattr(document, "version", 1)
        )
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
                "document_version": document_version,
                "chunk_hash": chunk.chunk_hash,
                "chunk_type": getattr(chunk, "chunk_type", "child"),
                "parent_chunk_id": getattr(chunk, "parent_chunk_id", None) or "",
                "chunk_strategy": getattr(chunk, "chunk_strategy", "fixed_window"),
                "section_title": chunk_metadata.get("section_title", ""),
                "heading_path": chunk_metadata.get("heading_path", []),
                "element_ids": chunk_metadata.get("element_ids", []),
                "element_types": chunk_metadata.get("element_types", []),
                "page_start": chunk_metadata.get("page_start"),
                "page_end": chunk_metadata.get("page_end"),
                "token_count": chunk_metadata.get("token_count", 0),
                "parser": chunk_metadata.get("parser", ""),
            },
        )
        nodes.append(node)
    return nodes


def build_parent_text_nodes(
    parent_chunks: Sequence[DocumentChunkModel],
    document: DocumentModel,
    parent_embeddings: dict[str, list[float]],
) -> list[TextNode]:
    """Build TextNodes for parent (section-level) chunks from mean-of-children vectors.

    Parents are retrieval candidates for the dual-path dense/lexical legs. A
    parent whose derived vector is missing (e.g. no children embedded) is still
    built with ``embedding=None``; ``ingest_parent_nodes`` skips those. The
    lexical leg always indexes the parent's text via Elasticsearch.
    """
    department_ids = [acl.department_id for acl in document.acl_entries if acl.department_id]
    role_ids = [acl.role_id for acl in document.acl_entries if acl.role_id]
    doc_id = str(document.id)

    nodes: list[TextNode] = []
    for chunk in parent_chunks:
        chunk_metadata = getattr(chunk, "chunk_metadata", {}) or {}
        document_version = int(
            getattr(chunk, "document_version", None)
            or getattr(document, "active_version", None)
            or getattr(document, "version", 1)
        )
        node = TextNode(
            id_=str(chunk.id),
            text=chunk.chunk_text,
            embedding=parent_embeddings.get(str(chunk.id)),
            relationships={
                NodeRelationship.SOURCE: RelatedNodeInfo(node_id=doc_id),
            },
            metadata={
                "department_ids": ",".join(department_ids),
                "role_ids": ",".join(role_ids),
                "title": document.title,
                "filename": document.filename,
                "chunk_index": chunk.chunk_index,
                "document_version": document_version,
                "chunk_hash": chunk.chunk_hash,
                "chunk_type": "parent",
                "parent_chunk_id": "",
                "chunk_strategy": getattr(chunk, "chunk_strategy", "fixed_window"),
                "section_title": chunk_metadata.get("section_title", ""),
                "heading_path": chunk_metadata.get("heading_path", []),
                "element_ids": chunk_metadata.get("element_ids", []),
                "element_types": chunk_metadata.get("element_types", []),
                "page_start": chunk_metadata.get("page_start"),
                "page_end": chunk_metadata.get("page_end"),
                "token_count": chunk_metadata.get("token_count", 0),
                "parser": chunk_metadata.get("parser", ""),
            },
        )
        nodes.append(node)
    return nodes


async def ingest_nodes(nodes: list[TextNode]) -> None:
    """Write nodes to the Milvus v2 collection.

    The Milvus collection is created at ``MilvusVectorStore`` construction.
    Elasticsearch is written separately from the same nodes by the caller so
    failures in either required retrieval leg abort the indexing stage.
    """
    if not nodes:
        return

    milvus_vs = get_milvus_vector_store()

    # Empty transformations: embeddings are already attached, so we only want
    # the pipeline's vector-store write step (nodes-with-embeddings -> async_add).
    pipeline = IngestionPipeline(transformations=[], vector_store=milvus_vs)
    await pipeline.arun(nodes=nodes)


async def ingest_parent_nodes(nodes: list[TextNode]) -> None:
    """Write parent nodes to the dedicated Milvus parent collection.

    Same empty-transformations contract as :func:`ingest_nodes`: nodes carry
    pre-computed embeddings (the normalized mean of their children's vectors)
    and nodes without an embedding are skipped by the pipeline.
    """
    if not nodes:
        return

    parent_vs = get_milvus_parent_vector_store()
    pipeline = IngestionPipeline(transformations=[], vector_store=parent_vs)
    await pipeline.arun(nodes=nodes)


async def delete_document_from_stores(
    document_id: str,
    document_version: int | None = None,
) -> None:
    """Idempotent pre-index cleanup: drop a document's nodes from the v2 store.

    Deletes the CHILD collection (dense leg). The parent collection is cleaned
    by :func:`delete_parent_document_version`, called alongside this from the
    index consumer. A failed delete must not abort the (re)insert; re-insert
    with the same ``id_`` upserts in place, so a lingering stale node simply
    gets overwritten rather than duplicated.
    """
    milvus_vs = get_milvus_vector_store()
    try:
        await _delete_version_from_store(milvus_vs, document_id, document_version)
    except Exception:
        logger.warning(
            "Milvus delete failed for doc %s version %s",
            document_id,
            document_version,
            exc_info=True,
        )


async def delete_parent_document_version(
    document_id: str,
    document_version: int,
) -> None:
    """Drop one document version's parent nodes from the parent collection."""
    parent_vs = get_milvus_parent_vector_store()
    try:
        await _delete_version_from_store(parent_vs, document_id, document_version)
    except Exception:
        logger.warning(
            "Milvus parent delete failed for doc %s version %s",
            document_id,
            document_version,
            exc_info=True,
        )


async def _delete_version_from_store(
    milvus_vs: Any,
    document_id: str,
    document_version: int | None,
) -> None:
    try:
        if document_version is None:
            # Backward-compatible hard-delete / legacy re-index cleanup.
            await milvus_vs.adelete(ref_doc_id=document_id)
        else:
            # ``MilvusVectorStore.adelete`` only accepts a ref_doc_id and would
            # remove every version. Resolve the exact pair to primary keys via
            # the underlying async client, then delete only those rows.
            doc_literal = json.dumps(str(document_id))
            entries = await milvus_vs.aclient.query(
                collection_name=milvus_vs.collection_name,
                filter=(
                    f"document_id == {doc_literal} and "
                    f"document_version == {int(document_version)}"
                ),
                output_fields=["id"],
            )
            ids = [entry["id"] for entry in entries if entry.get("id") is not None]
            if ids:
                await milvus_vs.aclient.delete(
                    collection_name=milvus_vs.collection_name,
                    pks=ids,
                )
    except Exception:
        logger.warning(
            "Milvus delete failed for doc %s version %s",
            document_id,
            document_version,
            exc_info=True,
        )


async def delete_document_version_from_stores(
    document_id: str,
    document_version: int,
) -> None:
    """Delete one indexed document version without disturbing the active one."""
    await delete_document_from_stores(document_id, document_version)
