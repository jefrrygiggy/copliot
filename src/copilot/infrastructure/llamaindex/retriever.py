"""HybridLlamaRetriever - LlamaIndex hybrid retriever over the v2 stores.

Reads from the project's v2 LlamaIndex dense store
(:func:`get_milvus_vector_store`) plus an **in-process** BM25 scorer
(:mod:`copilot.infrastructure.llamaindex.bm25`) instead of a separate
Elasticsearch index. Dense (Milvus) and BM25 (DB corpus + ``rank_bm25``)
results are fetched from each leg's native path and merged with Reciprocal
Rank Fusion (RRF, k=60) in Python.

Why NOT ``QueryFusionRetriever``?
    ``QueryFusionRetriever._run_async_queries`` calls
    ``asyncio.gather(*tasks)`` *without* ``return_exceptions=True``, so a
    failure in any single sub-retriever (e.g. Milvus down) propagates and
    aborts the whole ``aretrieve()`` call. Contract B *requires* per-retriever
    degradation (Milvus fail -> BM25-only, BM25 fail -> dense-only, both fail ->
    ``[]``). So each leg is called **separately** inside its own ``try/except``
    and the two ``NodeWithScore`` lists are RRF-merged here.

The two legs have **separate failure domains**: dense needs the embedding
service + Milvus; BM25 needs MySQL + ``rank_bm25``. So an embedding
outage still yields BM25-only results (preserves BC-011), and a Milvus
outage still yields BM25-only results - the BM25 leg no longer shares an
external dependency with dense (it used to be Milvus + ES, both infra).

ACL pre-filter (the ``accessible_document_ids`` list):
    * ``None``  -> admin / no filter pushed down.
    * ``[]``    -> the user can see nothing; return ``[]`` immediately.
    * ``[ids]`` -> pushed to *each* leg in the form it accepts:
        - Milvus: ``MetadataFilters(MetadataFilter(key="document_id",
          value=ids, operator=FilterOperator.IN))`` on the
          ``VectorIndexRetriever`` constructor (Milvus supports ``IN``
          natively -> ``document_id in [...]``).
        - BM25: a SQL ``WHERE document_id IN (ids)`` pushed down at the
          repository layer when loading the corpus (see
          :func:`DocumentRepository.list_documents_with_chunks_for_bm25`).
          ACL is a pre-filter on BOTH legs, never a post-fetch filter.

The class still subclasses :class:`BaseRetriever` so the existing
``RetrieverQueryEngine`` factory (``query_engine.py``) keeps working; the
contract-B ``aretrieve`` method is the new public entry point used by
``rag/nodes/retrieval.py``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from llama_index.core.embeddings.mock_embed_model import MockEmbedding
from llama_index.core.indices.vector_store import VectorStoreIndex
from llama_index.core.retrievers import BaseRetriever, VectorIndexRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from llama_index.core.vector_stores.types import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
    VectorStoreQueryMode,
)

from copilot.config import settings
from copilot.infrastructure.langchain.embeddings import aembed_query
from copilot.infrastructure.llamaindex.vector_stores import (
    get_milvus_vector_store,
)
from copilot.infrastructure.monitoring.metrics import (
    degradation_events_total,
    retrieval_hits_total,
)

logger = logging.getLogger(__name__)

# RRF constant - matches QueryFusionRetriever._reciprocal_rerank_fusion.
_RRF_K: float = 60.0

# A throwaway mock embedding so VectorStoreIndex.from_vector_store() does NOT
# try to resolve the default OpenAI embed model (which fails without an API
# key). The dense Milvus path passes a real pre-computed embedding via the
# QueryBundle; the BM25 path never embeds at all.
_MOCK_EMBED: Any = None


def _mock_embed() -> Any:
    global _MOCK_EMBED
    if _MOCK_EMBED is None:
        _MOCK_EMBED = MockEmbedding(embed_dim=settings.EMBEDDING_DIMENSION)
    return _MOCK_EMBED


# ---------------------------------------------------------------------------
# RRF
# ---------------------------------------------------------------------------
def _reciprocal_rank_fusion(
    result_lists: Sequence[list[NodeWithScore]],
    top_k: int,
    k: float = _RRF_K,
) -> list[NodeWithScore]:
    """Fuse multiple NodeWithScore lists with Reciprocal Rank Fusion.

    Each list is ranked by its own ``.score`` (desc); a node's contribution
    from a list is ``1 / (k + rank)``. Nodes appearing in several lists have
    their contributions summed. Dedup is by the stable chunk id
    (``node.id_``), falling back to ``node.hash`` only for legacy nodes that
    do not carry an id.  A duplicate returned twice by the same retrieval leg
    contributes only once.
    """
    fused: dict[str, NodeWithScore] = {}
    for results in result_lists:
        ranked = sorted(results, key=lambda x: x.score or 0.0, reverse=True)
        seen_in_list: set[str] = set()
        for rank, nws in enumerate(ranked):
            chunk_id = str(getattr(nws.node, "id_", "") or nws.node.hash)
            if chunk_id in seen_in_list:
                continue
            seen_in_list.add(chunk_id)
            if chunk_id not in fused:
                fused[chunk_id] = NodeWithScore(node=nws.node, score=0.0)
            fused[chunk_id].score = (
                fused[chunk_id].score or 0.0
            ) + 1.0 / (k + rank)

    out = sorted(fused.values(), key=lambda x: x.score or 0.0, reverse=True)
    for n in out:
        n.score = float(n.score or 0.0)
    return out[:top_k]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _split_csv(value: Any) -> list[str]:
    """Split a comma-joined metadata string into a list (``""`` -> ``[]``)."""
    if not value:
        return []
    if isinstance(value, list):
        return [str(v) for v in value if v not in (None, "")]
    return [part for part in str(value).split(",") if part]


def _document_id(node: Any) -> str:
    """Recover document_id from a retrieved node.

    After retrieval ``document_id`` is NOT in ``node.metadata``; it is only
    reachable via ``node.ref_doc_id`` (== ``relationships[SOURCE].node_id``),
    and only if the SOURCE relationship was set at write time (ingest path).
    """
    doc_id = node.ref_doc_id
    if doc_id:
        return doc_id
    from llama_index.core.schema import NodeRelationship

    rel = node.relationships or {}
    source = rel.get(NodeRelationship.SOURCE)
    if source is not None and getattr(source, "node_id", None):
        return source.node_id
    return ""


def _document_version(node: Any) -> int | None:
    """Return the persisted chunk version, rejecting malformed values."""
    value = (node.metadata or {}).get("document_version")
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _filter_active_nodes(
    nodes: Sequence[NodeWithScore],
    active_document_versions: Mapping[str, int],
) -> list[NodeWithScore]:
    """Fail closed unless both document id and chunk version are active."""
    return [
        nws
        for nws in nodes
        if (
            (doc_id := _document_id(nws.node)) in active_document_versions
            and _document_version(nws.node) == active_document_versions[doc_id]
        )
    ]


async def _load_active_document_versions(
    accessible_document_ids: list[str] | None,
) -> dict[str, int]:
    """Load the request's serving-version snapshot from MySQL.

    Only documents whose active projection is ``INDEXED``/``READY`` enter the
    snapshot. This excludes an initial v1 whose default ``active_version=1``
    is still being parsed, while preserving an already-active old version when
    a later ``pending_version`` is built. Combining the snapshot with the ACL
    id set makes both retrieval legs fail closed.
    """
    from sqlalchemy import select

    from copilot.infrastructure.database.connection import async_session_factory
    from copilot.infrastructure.database.models.document import DocumentModel

    active_version = getattr(DocumentModel, "active_version", None)
    if active_version is None:
        # Rolling-deploy guard: until the persistence migration lands there is
        # no safe way to distinguish active and pending versions.
        logger.warning("DocumentModel.active_version is unavailable; retrieval denied")
        return {}

    stmt = select(DocumentModel.id, active_version).where(
        active_version.is_not(None),
        DocumentModel.status.in_(("INDEXED", "READY")),
    )
    if accessible_document_ids is not None:
        stmt = stmt.where(DocumentModel.id.in_(accessible_document_ids))
    async with async_session_factory() as session:
        rows = (await session.execute(stmt)).all()
    return {str(document_id): int(version) for document_id, version in rows}


def _node_to_dict(nws: NodeWithScore, source_label: str = "") -> dict:
    """Map a NodeWithScore to the contract-B dict shape."""
    node = nws.node
    doc_id = _document_id(node)
    meta = node.metadata or {}
    return {
        "id": node.id_,
        "content": node.get_content(),
        "score": float(nws.score or 0.0),
        "source": source_label or doc_id,
        "document_id": doc_id,
        "document_version": _document_version(node),
        "department_ids": _split_csv(meta.get("department_ids")),
        "role_ids": _split_csv(meta.get("role_ids")),
        "title": meta.get("title", "") or "",
        "filename": meta.get("filename", "") or "",
        "parent_chunk_id": meta.get("parent_chunk_id", "") or "",
        "chunk_type": meta.get("chunk_type", "child") or "child",
        "chunk_strategy": meta.get("chunk_strategy", "fixed_window") or "fixed_window",
        "section_title": meta.get("section_title", "") or "",
        "heading_path": meta.get("heading_path", []) or [],
        "element_ids": meta.get("element_ids", []) or [],
        "element_types": meta.get("element_types", []) or [],
        "page_start": meta.get("page_start"),
        "page_end": meta.get("page_end"),
        "token_count": meta.get("token_count", 0) or 0,
        "parser": meta.get("parser", "") or "",
    }


# ---------------------------------------------------------------------------
# Per-store retrievers
# ---------------------------------------------------------------------------
def _build_milvus_retriever(
    accessible_document_ids: list[str] | None,
    top_k: int,
    active_document_versions: Mapping[str, int] | None = None,
) -> VectorIndexRetriever:
    """Build a dense Milvus retriever with the ACL IN filter pushed down.

    Filters are constructor-only on ``VectorIndexRetriever`` (QueryBundle has
    no ``filters`` field), so a fresh retriever is built per request to honor
    the per-user ACL set. Milvus translates ``FilterOperator.IN`` natively
    into ``document_id in [...]``.
    """
    store = get_milvus_vector_store()
    index = VectorStoreIndex.from_vector_store(store, embed_model=_mock_embed())

    filter_parts: list[MetadataFilter | MetadataFilters] = []
    if accessible_document_ids is not None:
        filter_parts.append(
            MetadataFilter(
                key="document_id",
                value=list(accessible_document_ids),
                operator=FilterOperator.IN,
            )
        )

    if active_document_versions is not None:
        version_pairs = [
            MetadataFilters(
                filters=[
                    MetadataFilter(key="document_id", value=doc_id),
                    MetadataFilter(key="document_version", value=version),
                ],
                condition=FilterCondition.AND,
            )
            for doc_id, version in active_document_versions.items()
        ]
        filter_parts.append(
            MetadataFilters(filters=version_pairs, condition=FilterCondition.OR)
        )

    filters: MetadataFilters | None = None
    if filter_parts:
        filters = MetadataFilters(
            filters=filter_parts,
            condition=FilterCondition.AND,
        )

    return VectorIndexRetriever(
        index=index,
        similarity_top_k=top_k,
        vector_store_query_mode=VectorStoreQueryMode.DEFAULT,
        filters=filters,
        embed_model=None,  # query embedding is pre-computed and passed via QueryBundle
    )


async def _milvus_aretrieve(
    query: str,
    query_vector: list[float],
    top_k: int,
    accessible_document_ids: list[str] | None,
    active_document_versions: Mapping[str, int] | None = None,
) -> list[NodeWithScore]:
    """Dense retrieval from Milvus. Caller handles try/except + degradation."""
    retriever = _build_milvus_retriever(
        accessible_document_ids,
        top_k,
        active_document_versions,
    )
    bundle = QueryBundle(query_str=query, embedding=query_vector)
    return await retriever.aretrieve(bundle)


async def _bm25_aretrieve(
    query: str,
    top_k: int,
    accessible_document_ids: list[str] | None,
    active_document_versions: Mapping[str, int] | None = None,
) -> list[NodeWithScore]:
    """In-process BM25 retrieval over the DB chunk corpus.

    Thin delegate to :func:`copilot.infrastructure.llamaindex.bm25.bm25_aretrieve`
    kept as a module-level seam so unit tests can mock it (the DB/rank_bm25
    internals are exercised separately in ``test_bm25_retriever``). Caller
    handles try/except + degradation.
    """
    from copilot.infrastructure.llamaindex.bm25 import bm25_aretrieve

    return await bm25_aretrieve(
        query,
        top_k,
        accessible_document_ids,
        active_document_versions=active_document_versions,
    )


# ---------------------------------------------------------------------------
# Public retriever
# ---------------------------------------------------------------------------
class HybridLlamaRetriever(BaseRetriever):
    """Hybrid retriever over the v2 LlamaIndex stores with RRF fusion.

    Public entry point (contract B)::

        async def aretrieve(
            self,
            query: str,
            top_k: int = 20,
            *,
            accessible_document_ids: list[str] | None = None,
        ) -> list[dict]

    Returns ``list[dict]`` with keys ``id, content, score, source,
    document_id, department_ids, role_ids, title, filename`` where ``score``
    is the RRF-fused rank score (NOT raw cosine/BM25).

    The class also overrides ``BaseRetriever._aretrieve`` so the existing
    ``RetrieverQueryEngine`` (``query_engine.py``) keeps working; that path
    resolves the ACL from ``user_id`` and reuses the same fusion logic.
    """

    similarity_top_k: int = 20
    user_id: str = ""

    def __init__(self, similarity_top_k: int = 20, user_id: str = "") -> None:
        self.similarity_top_k = similarity_top_k
        self.user_id = user_id
        super().__init__()

    # -- contract B --------------------------------------------------------
    async def aretrieve(  # type: ignore[override]
        self,
        query: str,
        top_k: int = 20,
        *,
        accessible_document_ids: list[str] | None = None,
    ) -> list[dict]:
        """Hybrid Milvus(dense) + in-process BM25 retrieval, RRF-fused, as dicts.

        See module docstring for the degradation + ACL contract.
        """
        # ACL: empty accessible set -> user sees nothing.
        if accessible_document_ids is not None and len(accessible_document_ids) == 0:
            return []

        # Capture one active-version snapshot for both retrieval legs and the
        # final context guard. Any DB/schema failure denies retrieval because
        # falling back to an unversioned corpus could expose pending content.
        try:
            active_document_versions = await _load_active_document_versions(
                accessible_document_ids
            )
        except Exception as e:
            logger.warning("Active document versions unavailable; retrieval denied: %s", e)
            return []
        if not active_document_versions:
            return []

        # Embed query; on failure degrade to BM25-only (BC-011). BM25 needs no
        # vector, so unlike the old ES leg it still yields results here.
        query_vector: list[float] = []
        try:
            query_vector = await aembed_query(query)
        except Exception as e:
            logger.warning("Embedding unavailable, degrading to BM25-only: %s", e)
            degradation_events_total.labels(component="embedding").inc()
            query_vector = []

        milvus_nodes: list[NodeWithScore] = []
        bm25_nodes: list[NodeWithScore] = []

        # Milvus (dense). Skipped entirely when there is no query vector.
        if query_vector:
            try:
                milvus_nodes = await _milvus_aretrieve(
                    query,
                    query_vector,
                    top_k,
                    accessible_document_ids,
                    active_document_versions,
                )
            except Exception as e:
                logger.warning("Milvus unavailable, degrading to BM25-only: %s", e)
                degradation_events_total.labels(component="milvus").inc()
        # else: embedding failure -> BM25-only (the embedding component already
        # recorded its own degradation event above; no separate milvus event).

        # BM25 (in-process, DB corpus). Always attempted so a missing vector
        # still yields results - UNLESS this is a dense-only ablation run
        # (HYBRID_RETRIEVAL_ENABLED false), where the BM25 leg is deliberately
        # skipped to measure the value hybrid+RRF adds over pure vector search.
        hybrid_enabled = settings.HYBRID_RETRIEVAL_ENABLED
        if not hybrid_enabled:
            logger.debug("HYBRID_RETRIEVAL_ENABLED=false -> dense-only (no BM25, no RRF)")
        if hybrid_enabled:
            try:
                bm25_nodes = await _bm25_aretrieve(
                    query,
                    top_k,
                    accessible_document_ids,
                    active_document_versions,
                )
            except Exception as e:
                logger.warning("BM25 unavailable, degrading to Milvus-only: %s", e)
                degradation_events_total.labels(component="bm25").inc()

        # Storage filters are an optimisation/security boundary, not the sole
        # guard: adapters and caches can return stale rows. Revalidate each leg
        # before fusion so an old-version duplicate cannot influence ranking.
        milvus_nodes = _filter_active_nodes(
            milvus_nodes, active_document_versions
        )
        bm25_nodes = _filter_active_nodes(bm25_nodes, active_document_versions)

        if hybrid_enabled:
            # RRF-merge the two lists (k=60), dedup by stable chunk id.
            fused = _reciprocal_rank_fusion([milvus_nodes, bm25_nodes], top_k=top_k)
        else:
            # Dense-only ablation: no fusion, preserve raw cosine ranking.
            fused = sorted(
                milvus_nodes, key=lambda x: x.score or 0.0, reverse=True
            )[:top_k]

        # Deliberately repeat the pair guard on the fused boundary. Besides
        # making the returned-context invariant explicit, this protects future
        # fusion implementations that may manufacture/replace node objects.
        fused = _filter_active_nodes(fused, active_document_versions)

        # Record real per-source hit counts here (where they are known); the
        # retrieval node only sees the fused list and cannot break it apart, so
        # it would otherwise have to record a synthetic 0 and pollute the
        # histogram. Multi-query callers invoke aretrieve once per query, so each
        # call's per-source count is an independent observation (correct).
        retrieval_hits_total.labels(source="milvus").observe(len(milvus_nodes))
        retrieval_hits_total.labels(source="bm25").observe(len(bm25_nodes))

        return [_node_to_dict(n) for n in fused]

    # -- BaseRetriever compatibility (RetrieverQueryEngine path) -----------
    async def _aretrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        """BaseRetriever override: fuse via the public path, return nodes."""
        query_text = query_bundle.query_str
        top_k = self.similarity_top_k

        # Resolve ACL from user_id (kept for RetrieverQueryEngine callers).
        accessible_document_ids: list[str] | None = None
        if self.user_id:
            try:
                from copilot.application.document.acl_service import ACLService
                from copilot.infrastructure.database.connection import (
                    async_session_factory,
                )

                async with async_session_factory() as session:
                    acl_filter = await ACLService(session).build_filter(self.user_id)
                    if not acl_filter.is_admin:
                        accessible_document_ids = acl_filter.accessible_document_ids
            except Exception as e:
                logger.warning("ACL filter unavailable in LlamaIndex retriever: %s", e)
                accessible_document_ids = None

        docs = await self.aretrieve(
            query_text,
            top_k=top_k,
            accessible_document_ids=accessible_document_ids,
        )

        # Rebuild NodeWithScore so RetrieverQueryEngine / BGERerankPostprocessor
        # and llamaindex_engine source extraction keep working (metadata carries
        # document_id + source).
        nodes: list[NodeWithScore] = []
        for doc in docs:
            node = TextNode(
                id_=doc["id"],
                text=doc["content"],
                metadata={
                    "source": doc.get("source", ""),
                    "document_id": doc.get("document_id", ""),
                    "document_version": doc.get("document_version"),
                    "department_ids": doc.get("department_ids", []),
                    "role_ids": doc.get("role_ids", []),
                    "title": doc.get("title", ""),
                    "filename": doc.get("filename", ""),
                    "parent_chunk_id": doc.get("parent_chunk_id", ""),
                    "chunk_type": doc.get("chunk_type", "child"),
                    "chunk_strategy": doc.get("chunk_strategy", "fixed_window"),
                    "section_title": doc.get("section_title", ""),
                    "heading_path": doc.get("heading_path", []),
                    "element_ids": doc.get("element_ids", []),
                    "element_types": doc.get("element_types", []),
                    "page_start": doc.get("page_start"),
                    "page_end": doc.get("page_end"),
                    "token_count": doc.get("token_count", 0),
                    "parser": doc.get("parser", ""),
                },
            )
            nodes.append(NodeWithScore(node=node, score=doc.get("score", 0.0)))
        return nodes

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        """Sync fallback - run the async path in a worker thread."""
        import asyncio

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(asyncio.run, self._aretrieve(query_bundle))
                return future.result(timeout=60)
        return asyncio.run(self._aretrieve(query_bundle))
