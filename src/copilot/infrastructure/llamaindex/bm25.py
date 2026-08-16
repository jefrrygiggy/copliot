"""In-process BM25 retrieval (replaces Elasticsearch BM25).

The BM25 leg of hybrid retrieval scores the chunk corpus lexically with
``rank_bm25.BM25Okapi``. The corpus is sourced from MySQL
(:func:`DocumentRepository.list_documents_with_chunks_for_bm25`) - the same
``document_chunks`` rows that feed ingestion - so there is a single source of
truth for chunk text and no second index to keep in sync (the former ES
double-write). ACL is a SQL ``IN`` pre-filter pushed down at the repository
level, NOT a post-fetch filter.

Chinese tokenization: ``rank_bm25`` has no built-in tokenizer (it operates on
pre-tokenized lists); the LlamaIndex ``BM25Retriever`` adapter defaults to
nltk English tokenization, which would collapse a space-less Chinese query
into a single token and destroy recall. We tokenize with ``jieba`` (the
standard Chinese word segmenter), lowercasing English and dropping pure
punctuation/whitespace tokens. This is the in-process analogue of ES's
``ik_max_word`` analyzer.

The retriever still subclasses LlamaIndex :class:`BaseRetriever`; only the
BM25 *scoring* moves in-process. RRF fusion + degradation are owned by
:mod:`copilot.infrastructure.llamaindex.retriever`.

Caching: the fitted ``BM25Okapi`` and the built ``TextNode`` corpus are cached
per process, keyed by ``(acl_fingerprint, corpus_fingerprint)``. The ACL
fingerprint (a hash of the sorted accessible_document_ids, or an ``admin`` /
``empty`` sentinel) scopes the cache per principal - the corpus is ACL
pre-filtered, so without it an entry written under principal A would be served
to principal B (a cross-ACL leak). The corpus fingerprint is a lightweight
``(chunk_count, max_document_updated_at)`` probe (:func:`DocumentRepository
.get_corpus_fingerprint`): any ingest / status transition / metadata change
alters it, forcing a reload + refit; a stable fingerprint means the cached
model is reused and the heavy corpus load + ``jieba`` tokenization + ``fit``
are skipped. The probe is a full-table aggregation so it does not scale with
the accessible id IN-list size. Per-process (BM25 is read-only); each worker
warms its own cache. Cache invalidation is data-driven (no ingest-time bump
needed), so multi-process workers converge on reload after the next probe.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING

from llama_index.core.schema import NodeWithScore

from copilot.infrastructure.llamaindex.ingest import build_text_nodes

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

# A token is kept iff it contains at least one ASCII letter/digit or CJK
# ideograph. Drops pure punctuation/whitespace tokens that jieba may emit.
_KEEP = re.compile(r"[A-Za-z0-9一-鿿]")

# Process-local BM25 cache. See module docstring for the keying + invalidation
# rationale. ``nodes`` (the built TextNode corpus, no scores) and ``bm25`` (the
# fitted BM25Okapi) are reused across queries; only ``get_scores(query)`` is
# per-request. ``dict`` (not LRU) is fine: the ACL dimension is bounded by the
# (department, role-set) cardinality, not by the number of users.
_BM25_CACHE: dict[tuple, tuple[list, object]] = {}
_cache_lock = asyncio.Lock()


def _tokenize(text: str) -> list[str]:
    """Segment text for BM25: jieba words, lowercased, punctuation dropped.

    ``jieba.lcut`` does Chinese (and mixed) word segmentation; the first call
    lazily loads the default dictionary (~1 s one-time cost, then fast).
    """
    if not text:
        return []
    import jieba  # imported lazily so module import never blocks on the dict

    return [t.lower() for t in jieba.lcut(text) if _KEEP.search(t)]


def _acl_fingerprint(accessible_document_ids: list[str] | None) -> str:
    """Stable hash of the ACL pre-filter set.

    ``None`` is admin (no ACL subsetting -> every doc); ``[]`` is the
    sees-nothing principal (short-circuited by the caller before caching).
    Sorting before hashing makes the fingerprint order-independent so two
    callers with the same accessible set (in any order) share a cache entry.
    """
    if accessible_document_ids is None:
        return "admin"
    if not accessible_document_ids:
        return "empty"
    return hashlib.sha1(
        "\x1f".join(sorted(accessible_document_ids)).encode("utf-8")
    ).hexdigest()


async def bm25_aretrieve(
    query: str,
    top_k: int,
    accessible_document_ids: list[str] | None,
    *,
    active_document_versions: Mapping[str, int] | None = None,
) -> list[NodeWithScore]:
    """BM25 retrieval over the DB-sourced chunk corpus. Returns ranked nodes.

    ACL pre-filter is applied by the repository (SQL ``IN`` on
    ``document_ids``). ``accessible_document_ids is None`` -> admin (all docs);
    the ``[]`` (sees-nothing) case is short-circuited up front. The fitted
    BM25Okapi + corpus are cached per ``(ACL fingerprint, corpus fingerprint)``;
    a cache hit skips the corpus load + tokenization + ``BM25Okapi`` fit and
    only runs ``get_scores`` for the query.

    Mirrors the former ES BM25 leg's contract: returns up to ``top_k`` nodes
    ranked by BM25 score, **only docs with a positive score** (a non-matching
    doc scored 0 is excluded, matching ES which only returned hits). On any
    failure (DB down, empty corpus, all-zero scores) returns ``[]`` so the
    hybrid retriever degrades to dense-only.
    """
    # Sees-nothing principal: no corpus to search. (None means admin -> all.)
    if accessible_document_ids is not None and not accessible_document_ids:
        return []

    # Short-circuit on a query with no usable lexical terms before touching the
    # cache or the DB (all-punctuation queries, etc.).
    tokenized_query = _tokenize(query)
    if not tokenized_query:
        return []

    from rank_bm25 import BM25Okapi

    from copilot.infrastructure.database.connection import async_session_factory
    from copilot.infrastructure.repositories.document import DocumentRepository

    try:
        acl_fp = _acl_fingerprint(accessible_document_ids)

        # Probe the lightweight corpus fingerprint in its own short session so
        # the cache check happens before the (heavier) ACL-filtered load.
        async with async_session_factory() as session:
            repo = DocumentRepository(session)
            chunk_count, max_doc_updated = await repo.get_corpus_fingerprint()
        version_fp = tuple(sorted((active_document_versions or {}).items()))
        cache_key = (acl_fp, version_fp, chunk_count, max_doc_updated)

        # Hold the lock across the miss path (load + fit) so concurrent callers
        # for the same key share one fit rather than racing to rebuild. Hits
        # (the common case) return immediately. The lock spans DB awaits, but
        # only the cold-cache miss path is affected; warm hits never block.
        async with _cache_lock:
            cached = _BM25_CACHE.get(cache_key)
            if cached is not None:
                nodes, bm25 = cached
            else:
                async with async_session_factory() as session:
                    repo = DocumentRepository(session)
                    documents = await repo.list_documents_with_chunks_for_bm25(
                        accessible_document_ids
                    )
                nodes: list = []
                for doc in documents:
                    if (
                        getattr(doc, "status", "INDEXED") not in {"INDEXED", "READY"}
                        or not doc.chunks
                    ):
                        continue
                    doc_id = str(doc.id)
                    active_version = (
                        active_document_versions.get(doc_id)
                        if active_document_versions is not None
                        else getattr(doc, "active_version", None)
                    )
                    # Under versioned persistence, NULL means the document has
                    # not been activated. Legacy rows/fixtures without either
                    # version attribute retain the old corpus behaviour.
                    versioned = (
                        active_document_versions is not None
                        or hasattr(doc, "active_version")
                    )
                    if versioned and active_version is None:
                        continue
                    active_chunks = [
                        chunk
                        for chunk in doc.chunks
                        if (
                            not versioned
                            or int(getattr(chunk, "document_version", active_version))
                            == int(active_version)
                        )
                    ]
                    nodes.extend(build_text_nodes(active_chunks, doc, {}))
                if not nodes:
                    # Empty corpus (no accessible docs indexed yet). Nothing to
                    # fit (BM25Okapi([]) is degenerate); return [] and let the
                    # next caller re-probe once chunks land.
                    return []
                tokenized_corpus = [_tokenize(n.get_content()) for n in nodes]
                bm25 = BM25Okapi(tokenized_corpus)
                _BM25_CACHE[cache_key] = (nodes, bm25)

        scores = bm25.get_scores(tokenized_query)
    except Exception as e:
        # DB down, degenerate corpus (e.g. all-empty token lists -> zero
        # average doc length), or any other failure -> degrade to [] so the
        # hybrid retriever falls back to dense-only.
        logger.warning("BM25 retrieval failed, returning []: %s", e)
        return []

    # Rank by score desc, keep only positive scores (ES semantics), top_k.
    ranked = sorted(
        ((n, float(s)) for n, s in zip(nodes, scores, strict=False) if float(s) > 0.0),
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]
    return [NodeWithScore(node=n, score=s) for n, s in ranked]


def bm25_score_topk(
    query: str, nodes: Sequence, top_k: int
) -> list[NodeWithScore]:
    """Synchronous BM25 scoring over an already-loaded node list.

    Used by the experiment endpoint (``/evaluation/experiment``) to score its
    ``bm25_only`` strategy against the same corpus the retriever would build,
    without re-fetching from the DB. Returns top_k nodes with positive scores.
    """
    from rank_bm25 import BM25Okapi

    if not nodes:
        return []
    tokenized_corpus = [_tokenize(n.get_content()) for n in nodes]
    tokenized_query = _tokenize(query)
    if not tokenized_query:
        return []
    try:
        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(tokenized_query)
    except Exception as e:
        logger.warning("BM25 scoring failed, returning []: %s", e)
        return []
    ranked = sorted(
        ((n, float(s)) for n, s in zip(nodes, scores, strict=False) if float(s) > 0.0),
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]
    return [NodeWithScore(node=n, score=s) for n, s in ranked]
