"""Retrieval node - Hybrid Search (Milvus + in-process BM25) -> RRF -> Rerank.

Delegates hybrid retrieval to :class:`copilot.infrastructure.llamaindex.retriever.HybridLlamaRetriever`,
which RRF-fuses Milvus vector + in-process BM25 (DB corpus) results.
Using a single fused score (``1/(k+rank)``) instead of raw Milvus cosine /
BM25 makes results from both legs directly comparable (fixes BC-014).
"""

from __future__ import annotations

import logging
from typing import Any

from copilot.infrastructure.langchain.reranker import rerank_documents
from copilot.infrastructure.llamaindex.retriever import HybridLlamaRetriever
from copilot.infrastructure.monitoring.metrics import (
    degradation_events_total,
    retrieval_hits_total,
)
from copilot.rag.security import detect_injection

logger = logging.getLogger(__name__)


def _chunk_key(document: dict[str, Any]) -> str:
    """Return the stable identity used for global chunk deduplication."""
    chunk_id = str(document.get("id") or "")
    if chunk_id:
        return f"id:{chunk_id}"
    # Legacy/fallback records should still deduplicate deterministically, but
    # the document id remains part of the key so equal boilerplate in two
    # different documents is not collapsed.
    return (
        f"legacy:{document.get('document_id') or document.get('source') or ''}:"
        f"{document.get('content') or ''}"
    )


def _deduplicate_chunks(
    documents: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep the highest-ranked occurrence of every Chunk ID."""
    deduplicated: list[dict[str, Any]] = []
    seen: set[str] = set()
    for document in documents:
        key = _chunk_key(document)
        if key in seen:
            continue
        seen.add(key)
        deduplicated.append(document)
    return deduplicated


def _document_key(document: dict[str, Any]) -> str:
    """Return a stable document identity for diversity limiting."""
    value = (
        document.get("document_id")
        or document.get("filename")
        or document.get("source")
        or _chunk_key(document)
    )
    return str(value)


def _apply_document_diversity(
    documents: list[dict[str, Any]],
    *,
    top_k: int,
    max_chunks_per_document: int,
) -> list[dict[str, Any]]:
    """Cap how many chunks each document can occupy.

    Chunk IDs were already deduplicated before reranking. Input order is the
    authoritative reranker order; over-quota chunks are backfilled from
    lower-ranked candidates.
    """
    limit = max(1, min(2, int(max_chunks_per_document)))
    selected: list[dict[str, Any]] = []
    per_document: dict[str, int] = {}
    for document in documents:
        document_key = _document_key(document)
        if per_document.get(document_key, 0) >= limit:
            continue
        selected.append(document)
        per_document[document_key] = per_document.get(document_key, 0) + 1
        if len(selected) >= top_k:
            break
    return selected


class RetrievalNode:
    """Performs hybrid search: vector + full-text, then reranks results."""

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        question = state.get("rewritten_question") or state.get("question", "")
        user_id = state.get("user_id", "")

        # Security: detect prompt injection
        is_injection, _ = detect_injection(question)
        if is_injection:
            return {
                **state,
                "retrieved_docs": [],
                "metadata": {
                    **state.get("metadata", {}),
                    "security_flag": "injection_detected",
                },
            }

        if not question:
            return {**state, "retrieved_docs": []}

        accessible_document_ids: list[str] | None = None
        is_admin = False
        acl_department_id: str | None = None
        acl_role_ids: list[str] = []
        if user_id:
            try:
                from copilot.application.document.acl_service import ACLService
                from copilot.infrastructure.database.connection import async_session_factory

                async with async_session_factory() as session:
                    acl_filter = await ACLService(session).build_filter(user_id)
                    is_admin = acl_filter.is_admin
                    acl_department_id = acl_filter.department_id
                    acl_role_ids = list(acl_filter.role_ids)
                    if not acl_filter.is_admin:
                        # Non-admin: may be [] (access to nothing) or a list of
                        # doc ids. Admin -> None (no filter). aretrieve treats
                        # [] as "return immediately" and None as "no filter".
                        accessible_document_ids = acl_filter.accessible_document_ids
            except Exception as e:
                # FAIL CLOSED: a DB/ACL lookup failure must never widen access.
                # Non-admins whose ACL cannot be resolved get zero results.
                # Admins pass through (no filter), but only when we positively
                # know they are admins; here we do NOT, so treat as no access.
                logger.warning(
                    "ACL filter unavailable, failing closed (no results): %s", e
                )
                return {
                    **state,
                    "retrieved_docs": [],
                    "accessible_document_ids": [],
                    "metadata": {
                        **state.get("metadata", {}),
                        "security_flag": "acl_unavailable_fail_closed",
                    },
                }

        # Stash the resolved ACL snapshot into state metadata so the final
        # source-level check in answer_generation.py can reuse it without a
        # second DB hit. Admins (None) carry a sentinel so the answer node
        # knows no re-filter is required.
        metadata = dict(state.get("metadata", {}))
        retrieval_top_k = max(1, int(metadata.get("top_k", 20)))
        rerank_top_k = max(1, int(metadata.get("top_k_rerank", 8)))
        use_rerank = bool(metadata.get("use_rerank", True))
        max_chunks_per_document = max(
            1, min(2, int(metadata.get("max_chunks_per_document", 2)))
        )
        if is_admin:
            metadata["acl_is_admin"] = True
            metadata["accessible_document_ids"] = None
        else:
            metadata["acl_is_admin"] = False
            metadata["accessible_document_ids"] = list(accessible_document_ids or [])
        metadata["acl_department_id"] = acl_department_id
        metadata["acl_role_ids"] = acl_role_ids
        state = {**state, "metadata": metadata}

        retriever = HybridLlamaRetriever(
            similarity_top_k=retrieval_top_k,
            user_id=user_id,
        )

        # Supervisor decomposition already supplies focused research tasks.
        # Keep retrieval single-query here; one bounded rewrite retry handles
        # weak evidence without a second planning layer inside Research.
        try:
            all_docs = await retriever.aretrieve(
                question,
                top_k=retrieval_top_k,
                accessible_document_ids=accessible_document_ids,
            )
        except Exception as e:
            logger.warning("Hybrid retrieval failed: %s", e)
            all_docs = []

        # Dense and BM25 may surface the same chunk through different legs.
        # Never pay reranker cost for duplicates.
        all_docs = _deduplicate_chunks(all_docs)

        # Record the merged retrieval-hit count. Per-source (milvus/
        # bm25) hit counts are observed inside HybridLlamaRetriever
        # where the pre-fusion lists are known; faking them as 0 here would
        # drag the histogram's average toward 0. Per-source *availability*
        # (up/down) is tracked separately via degradation_events_total.
        retrieval_hits_total.labels(source="merged").observe(len(all_docs))

        # 2. Rerank (BC-010: fallback to merge order all_docs[:20] on failure;
        #    a score-sort would be wrong because the fused scores are already
        #    comparable RRF ranks - but the reranker cross-encoder is still the
        #    authoritative signal when available).
        if all_docs and use_rerank:
            # Ask the reranker for a wider ranked candidate window so the
            # diversity pass can backfill slots dropped by the per-document
            # quota without another retrieval/rerank round trip.
            candidate_top_k = min(
                len(all_docs),
                max(rerank_top_k * 2, rerank_top_k + 4),
            )
            try:
                reranked = await rerank_documents(
                    question,
                    all_docs,
                    top_k=candidate_top_k,
                )
            except Exception as e:
                logger.warning("Reranker unavailable, using unranked results: %s", e)
                degradation_events_total.labels(component="reranker").inc()
                reranked = all_docs[:candidate_top_k]
        elif all_docs:
            reranked = all_docs[: min(
                len(all_docs),
                max(rerank_top_k * 2, rerank_top_k + 4),
            )]
            for document in reranked:
                document.setdefault("rerank_backend", "disabled")
        else:
            reranked = []
        # Child chunks win retrieval precision. Expand parents only after
        # reranking; the final fail-closed Context Guard in answer_generation
        # validates every expanded source immediately before the LLM call.
        reranked = await _expand_parent_context(reranked)
        reranked = _apply_document_diversity(
            reranked,
            top_k=rerank_top_k,
            max_chunks_per_document=max_chunks_per_document,
        )

        # Final ACL Context Guard: a source-level re-filter of the cited docs runs
        # in answer_generation.py (filter_by_acl over graded_docs) before the
        # LLM call, using the ACL snapshot stashed in state metadata above.

        return {
            **state,
            "retrieved_docs": reranked,
            "accessible_document_ids": accessible_document_ids,
        }


async def _expand_parent_context(
    documents: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    # Dual-path recall may surface a parent directly (dense parent collection /
    # ES chunk_type=parent query). The parent supersedes its children: children
    # whose parent is already present are dropped instead of being expanded
    # into a duplicate of that parent.
    direct_parent_ids = {
        str(doc.get("id"))
        for doc in documents
        if doc.get("chunk_type") == "parent" and doc.get("id")
    }

    parent_ids = list(
        dict.fromkeys(
            str(doc.get("parent_chunk_id"))
            for doc in documents
            if doc.get("parent_chunk_id")
            and str(doc.get("parent_chunk_id")) not in direct_parent_ids
        )
    )
    if not parent_ids:
        # No children need DB expansion; keep direct parents (already
        # section-level context) and drop children superseded by their
        # directly-retrieved parent.
        return [
            doc
            for doc in documents
            if doc.get("chunk_type") == "parent"
            or str(doc.get("parent_chunk_id") or "") not in direct_parent_ids
        ]
    try:
        from copilot.infrastructure.database.connection import async_session_factory
        from copilot.infrastructure.repositories.document import DocumentRepository

        async with async_session_factory() as session:
            parents = await DocumentRepository(session).get_chunks_by_ids(parent_ids)
        by_id = {str(parent.id): parent for parent in parents}
    except Exception as exc:
        logger.warning("Parent context expansion failed; using matched children: %s", exc)
        return documents

    expanded: list[dict[str, Any]] = []
    seen_contexts: set[str] = set()
    for doc in documents:
        doc_id = str(doc.get("id", ""))
        if doc_id and doc_id in direct_parent_ids:
            # Directly retrieved parent: already section-level context.
            context_key = doc_id
            candidate = doc
        else:
            parent_id = str(doc.get("parent_chunk_id") or "")
            if parent_id in direct_parent_ids:
                # Parent is already in the fused list; drop the child rather
                # than duplicate the same section text twice.
                continue
            parent = by_id.get(parent_id)
            child_version = doc.get("document_version")
            parent_version = (
                getattr(parent, "document_version", child_version)
                if parent is not None
                else None
            )
            if (
                parent is None
                or str(parent.document_id) != str(doc.get("document_id"))
                or parent_version != child_version
            ):
                context_key = doc_id
                candidate = doc
            else:
                context_key = parent_id
                candidate = {
                    **doc,
                    "matched_chunk_id": doc.get("id", ""),
                    "matched_chunk_content": doc.get("content", ""),
                    "content": parent.chunk_text,
                    "context_expanded": True,
                }
        if context_key and context_key in seen_contexts:
            continue
        if context_key:
            seen_contexts.add(context_key)
        expanded.append(candidate)
    return expanded
