"""Lexical (BM25-scored) retrieval leg over the Elasticsearch chunk index.

Replaces ``llamaindex.bm25.bm25_aretrieve`` behind the same contract::

    async def es_lexical_aretrieve(
        query, top_k, accessible_document_ids, active_document_versions, *,
        chunk_type="child",
    ) -> list[NodeWithScore]

Contract preserved from the in-process fit it replaces:

* **positive-score-only ranking** — a document that matches no query term
  contributes nothing (the former ES-leg semantics the in-process port kept);
* ``accessible_document_ids`` — ``None`` = admin/no ACL filter, ``[]`` is
  short-circuited by the caller, ``[ids]`` becomes an ES ``terms`` filter;
* ``active_document_versions`` — per-doc ``(document_id, document_version)``
  OR-of-pairs filter, mirroring the Milvus leg so a stale-version chunk is
  never recalled even before the retriever's re-validation;
* failures **raise** — the hybrid retriever's ``try/except`` records the
  ``component="elasticsearch"`` degradation event and degrades to dense-only.
  (The in-process leg swallowed failures internally, which silently suppressed
  that counter; propagating is strictly more observable.)

One global index serves every principal: ACL/versions are query-time filters
over the inverted index, not re-fit corpora.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from copilot.config import settings

logger = logging.getLogger(__name__)


def _build_query(
    query: str,
    accessible_document_ids: list[str] | None,
    active_document_versions: Mapping[str, int],
    chunk_type: str,
) -> dict[str, Any]:
    """Build the ES bool query: full-text match + ACL + version-pair filters."""
    filters: list[dict[str, Any]] = [{"term": {"chunk_type": chunk_type}}]

    if accessible_document_ids is not None:
        filters.append(
            {"terms": {"document_id": list(accessible_document_ids)}}
        )

    if active_document_versions:
        # OR-of-pairs: a chunk is recalled only for the doc's ACTIVE version,
        # mirroring the Milvus leg's MetadataFilters OR construction.
        pairs = [
            {
                "bool": {
                    "filter": [
                        {"term": {"document_id": doc_id}},
                        {"term": {"document_version": version}},
                    ]
                }
            }
            for doc_id, version in active_document_versions.items()
        ]
        filters.append({"bool": {"should": pairs, "minimum_should_match": 1}})

    return {
        "bool": {
            "must": [{"match": {"chunk_text": {"query": query}}}],
            "filter": filters,
        }
    }


def _hit_to_node_with_score(hit: dict[str, Any]) -> Any:
    """Rebuild a NodeWithScore from an ES hit (self-contained, no DB hit)."""
    from llama_index.core.schema import NodeRelationship, NodeWithScore, RelatedNodeInfo, TextNode

    source = hit.get("_source") or {}
    doc_id = str(source.get("document_id") or "")
    node = TextNode(
        id_=str(source.get("chunk_id") or hit.get("_id", "")),
        text=str(source.get("chunk_text") or ""),
        metadata={
            "document_version": source.get("document_version"),
            "chunk_hash": source.get("chunk_hash", ""),
            "chunk_type": source.get("chunk_type", "child") or "child",
            "parent_chunk_id": source.get("parent_chunk_id", "") or "",
            "chunk_strategy": source.get("chunk_strategy", "fixed_window") or "fixed_window",
            "title": source.get("title", "") or "",
            "filename": source.get("filename", "") or "",
            # The retriever contract expects comma-joined ACL strings
            # (``_node_to_dict`` splits them); keep the node shape identical
            # to what the Milvus leg returns.
            "department_ids": ",".join(source.get("department_ids") or []),
            "role_ids": ",".join(source.get("role_ids") or []),
            "section_title": source.get("section_title", "") or "",
            "heading_path": source.get("heading_path") or [],
            "element_ids": source.get("element_ids") or [],
            "element_types": source.get("element_types") or [],
            "page_start": source.get("page_start"),
            "page_end": source.get("page_end"),
            "token_count": source.get("token_count", 0) or 0,
            "parser": source.get("parser", "") or "",
        },
    )
    # ``_document_id`` recovers the doc from ref_doc_id / SOURCE relationship —
    # metadata alone is not consulted, so the relationship must be set.
    node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(node_id=doc_id)
    return NodeWithScore(node=node, score=float(hit.get("_score") or 0.0))


async def es_lexical_aretrieve(
    query: str,
    top_k: int,
    accessible_document_ids: list[str] | None,
    active_document_versions: Mapping[str, int] | None = None,
    *,
    chunk_type: str = "child",
) -> list[Any]:
    """BM25-scored lexical retrieval over the ES chunk index.

    See the module docstring for the contract. Raises on ES failure; the
    caller (hybrid retriever seam) owns degradation.
    """
    if not query.strip():
        return []
    if accessible_document_ids is not None and not accessible_document_ids:
        return []

    from copilot.infrastructure.elasticsearch.client import get_elasticsearch_client
    from copilot.infrastructure.elasticsearch.index import ensure_chunk_index

    await ensure_chunk_index()
    client = get_elasticsearch_client()

    response = await client.search(
        index=settings.ELASTICSEARCH_INDEX,
        query=_build_query(
            query,
            accessible_document_ids,
            active_document_versions or {},
            chunk_type,
        ),
        size=top_k,
    )

    hits = (response.get("hits") or {}).get("hits") or []
    nodes = [
        _hit_to_node_with_score(hit) for hit in hits if (hit.get("_score") or 0.0) > 0.0
    ]
    logger.debug(
        "ES lexical retrieval: query=%r chunk_type=%s hits=%d (positive=%d)",
        query[:80],
        chunk_type,
        len(hits),
        len(nodes),
    )
    return nodes
