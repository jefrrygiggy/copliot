"""Index bootstrap + mapping for the ``copilot_chunks`` Elasticsearch index.

The index is created lazily on first write (and probed by the health check),
idempotently — mirroring Milvus' ``ensure_collection`` contract. One index
holds both child and parent chunks (``chunk_type`` keyword); the lexical
retrieval leg filters on it at query time.

Analyzer choice (``settings.ELASTICSEARCH_ANALYZER``):

* ``cjk`` — bundled with ES, bigram CJK tokenizer, zero setup (default).
* ``ik_max_word`` / ``ik_smart`` — better Chinese recall via the analysis-ik
  plugin; requires a custom ES image with the plugin installed.

Field design mirrors the Milvus node metadata (``ingest.build_text_nodes``)
so a hit can be reconstructed into a ``TextNode`` without a DB round-trip:
ACL as keyword arrays (``terms``-filterable), version/chunk identity as
keyword/integer, and only ``chunk_text`` (and the standalone section title)
analyzed as full text — the heading path is already baked into ``chunk_text``
by the chunker's prefix rendering, so it is stored solely as a keyword for
provenance.
"""

from __future__ import annotations

import logging
from typing import Any

from copilot.config import settings

logger = logging.getLogger(__name__)

_es_index_ready: bool = False


def chunk_index_mapping() -> dict[str, Any]:
    """Return the settings + mappings body for the chunk index."""
    analyzer = settings.ELASTICSEARCH_ANALYZER
    return {
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0,  # single-node local/dev stack
        },
        "mappings": {
            "properties": {
                # Full-text: the rendered chunk text (heading prefix included).
                "chunk_text": {"type": "text", "analyzer": analyzer},
                # Identity + filtering.
                "chunk_id": {"type": "keyword"},
                "document_id": {"type": "keyword"},
                "document_version": {"type": "integer"},
                "chunk_index": {"type": "integer"},
                "chunk_hash": {"type": "keyword"},
                "chunk_type": {"type": "keyword"},  # "child" | "parent"
                "parent_chunk_id": {"type": "keyword"},
                "chunk_strategy": {"type": "keyword"},
                # Document context.
                "title": {"type": "keyword"},
                "filename": {"type": "keyword"},
                "department_ids": {"type": "keyword"},
                "role_ids": {"type": "keyword"},
                # Provenance.
                "section_title": {"type": "keyword"},
                "heading_path": {"type": "keyword"},
                "element_ids": {"type": "keyword"},
                "element_types": {"type": "keyword"},
                "page_start": {"type": "integer"},
                "page_end": {"type": "integer"},
                "token_count": {"type": "integer"},
                "parser": {"type": "keyword"},
            }
        },
    }


async def ensure_chunk_index() -> None:
    """Create the chunk index if missing. Idempotent, cached per process."""
    global _es_index_ready
    if _es_index_ready:
        return

    from copilot.infrastructure.elasticsearch.client import get_elasticsearch_client

    client = get_elasticsearch_client()
    index_name = settings.ELASTICSEARCH_INDEX
    if not await client.indices.exists(index=index_name):
        await client.indices.create(index=index_name, **chunk_index_mapping())
        logger.info("Elasticsearch index created (index=%s)", index_name)
    else:
        logger.info("Elasticsearch index exists (index=%s)", index_name)
    _es_index_ready = True


def reset_index_ready_flag() -> None:
    """Test hook: forget the per-process bootstrap so the next write re-checks."""
    global _es_index_ready
    _es_index_ready = False
