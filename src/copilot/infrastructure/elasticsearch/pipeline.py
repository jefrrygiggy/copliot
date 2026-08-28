"""Write/delete side of the Elasticsearch ingestion pipeline.

The index consumer builds ``TextNode``s **once** (``ingest.build_text_nodes``)
and writes them to **both** stores: Milvus (dense leg, ``ingest_nodes``) and
Elasticsearch (lexical leg, :func:`es_index_nodes` here). Node metadata is the
single source of the ES document body, so the two legs can never drift on what
a chunk says — only on how it is indexed.

Failure semantics (plan decision 4): an ES write/delete failure raises, and
the index consumer routes that through the same failure path as a Milvus
write failure (rollback → FAILED → retry). ES is now a required leg, not a
best-effort accelerator.
"""

from __future__ import annotations

import logging
from typing import Any

from copilot.config import settings

logger = logging.getLogger(__name__)


def _node_document_id(node: Any) -> str:
    """Recover document_id from a TextNode (SOURCE relationship), like retriever."""
    doc_id = node.ref_doc_id
    if doc_id:
        return str(doc_id)
    from llama_index.core.schema import NodeRelationship

    source = (node.relationships or {}).get(NodeRelationship.SOURCE)
    if source is not None and getattr(source, "node_id", None):
        return str(source.node_id)
    return ""


def _split_csv(value: Any) -> list[str]:
    """Split the comma-joined ACL metadata strings into keyword arrays."""
    if not value:
        return []
    if isinstance(value, list):
        return [str(v) for v in value if v not in (None, "")]
    return [part for part in str(value).split(",") if part]


def _node_to_es_doc(node: Any) -> dict[str, Any]:
    """Map a TextNode to the ES document body (mapping in ``index.py``)."""
    meta = node.metadata or {}
    heading_path = meta.get("heading_path") or []
    return {
        "chunk_id": node.id_,
        "document_id": _node_document_id(node),
        "document_version": meta.get("document_version"),
        "chunk_index": meta.get("chunk_index", 0),
        "chunk_hash": meta.get("chunk_hash", ""),
        "chunk_type": meta.get("chunk_type", "child") or "child",
        "parent_chunk_id": meta.get("parent_chunk_id", "") or "",
        "chunk_strategy": meta.get("chunk_strategy", "fixed_window") or "fixed_window",
        "title": meta.get("title", "") or "",
        "filename": meta.get("filename", "") or "",
        "department_ids": _split_csv(meta.get("department_ids")),
        "role_ids": _split_csv(meta.get("role_ids")),
        "section_title": meta.get("section_title", "") or "",
        "heading_path": [str(p) for p in heading_path],
        "element_ids": [str(e) for e in (meta.get("element_ids") or [])],
        "element_types": [str(e) for e in (meta.get("element_types") or [])],
        "page_start": meta.get("page_start"),
        "page_end": meta.get("page_end"),
        "token_count": meta.get("token_count", 0) or 0,
        "parser": meta.get("parser", "") or "",
        "chunk_text": node.get_content() or "",
    }


async def es_index_nodes(nodes: list[Any]) -> None:
    """Bulk-index TextNodes into the chunk index. Raises on partial failure.

    ``refresh=True`` makes the write immediately searchable — the index stage
    is the last pipeline step and ``activate_version`` follows right after, so
    there is no consumer that could tolerate a stale-index window.
    """
    if not nodes:
        return

    from copilot.infrastructure.elasticsearch.client import get_elasticsearch_client
    from copilot.infrastructure.elasticsearch.index import ensure_chunk_index

    await ensure_chunk_index()
    client = get_elasticsearch_client()
    index_name = settings.ELASTICSEARCH_INDEX

    operations: list[dict[str, Any]] = []
    for node in nodes:
        operations.append(
            {"index": {"_index": index_name, "_id": node.id_}}
        )
        operations.append(_node_to_es_doc(node))

    response = await client.bulk(operations=operations, refresh=True)
    if response.get("errors"):
        failed = [
            item["index"]
            for item in response.get("items", [])
            if item.get("index", {}).get("error")
        ]
        raise RuntimeError(
            f"Elasticsearch bulk indexing failed for {len(failed)}/{len(nodes)} "
            f"nodes: {failed[:3]}"
        )
    logger.info("ES indexed %d chunks (index=%s)", len(nodes), index_name)


async def es_delete_document_version(document_id: str, document_version: int) -> None:
    """Delete all indexed chunks of one document version (delete-before-insert).

    Mirrors Milvus' version-scoped delete so the idempotent re-index of a
    retried ``document.index`` event converges instead of duplicating.
    """
    from copilot.infrastructure.elasticsearch.client import get_elasticsearch_client
    from copilot.infrastructure.elasticsearch.index import ensure_chunk_index

    await ensure_chunk_index()
    client = get_elasticsearch_client()
    response = await client.delete_by_query(
        index=settings.ELASTICSEARCH_INDEX,
        query={
            "bool": {
                "filter": [
                    {"term": {"document_id": document_id}},
                    {"term": {"document_version": document_version}},
                ]
            }
        },
        refresh=True,
    )
    deleted = response.get("deleted", 0)
    logger.info(
        "ES deleted %d chunks (document_id=%s, version=%s)",
        deleted,
        document_id,
        document_version,
    )
