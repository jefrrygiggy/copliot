"""Rebuild the Milvus child/parent and Elasticsearch retrieval indexes.

Iterates every document in MySQL, resolves each chunk's embedding
(Redis cache first, then ``aembed_documents`` with a cache write-back), builds
LlamaIndex ``TextNode``\\ s via ``ingest.build_text_nodes`` (which sets the
``document_id`` column through the SOURCE relationship - see CONTRACT A),
deletes the active version from both Milvus collections and Elasticsearch,
then dual-writes the same child/parent nodes to all required stores.

Standalone + async. Boots infra the same way the rest of the codebase does:
``configure_llamaindex()`` once, then ``async_session_factory`` (which lazy-inits
the engine on first use) for DB access and the ``redis_client`` singleton for
the embedding cache. No live Milvus is required merely to *import* this
module - the vector-store singleton only connects on first use inside
``ingest_nodes`` / ``delete_document_from_stores``.

Usage::

    uv run python scripts/reindex_llamaindex.py
    uv run python scripts/reindex_llamaindex.py --doc-id <uuid>
    uv run python scripts/reindex_llamaindex.py --batch-size 20 --offset 100 --limit 500
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import sys
import time
from typing import Any

logger = logging.getLogger("reindex_llamaindex")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Rebuild Milvus child/parent and Elasticsearch indexes.",
    )
    p.add_argument(
        "--doc-id",
        help="Reindex a single document by id (UUID). Skips pagination if set.",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Page size for DocumentRepository.list_documents (default: 10).",
    )
    p.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Pagination offset to start from (default: 0).",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on total documents processed.",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    return p


async def _resolve_embeddings(
    chunks: list[Any],
    *,
    redis_client: Any,
    aembed_documents: Any,
) -> dict[str, list[float]]:
    """Resolve an embedding for every chunk, keyed by str(chunk.id).

    Redis cache (``embedding:{chunk_hash}``) is authoritative when present;
    otherwise the full batch of missing chunk texts is embedded in one
    ``aembed_documents`` call and written back to the cache by chunk_hash.
    Chunks whose embedding still cannot be resolved are left absent from the
    returned dict - ``ingest_nodes`` will skip writing them (it only writes
    nodes whose ``embedding`` is non-None), and they are counted as failures.
    """
    embeddings: dict[str, list[float]] = {}
    miss_chunks: list[Any] = []
    miss_texts: list[str] = []

    for chunk in chunks:
        chunk_id = str(chunk.id)
        if not chunk.chunk_hash:
            # No hash -> cannot cache; embed fresh below.
            miss_chunks.append(chunk)
            miss_texts.append(chunk.chunk_text)
            continue
        cached = await redis_client.get_embedding(chunk.chunk_hash)
        if cached:
            embeddings[chunk_id] = cached
        else:
            miss_chunks.append(chunk)
            miss_texts.append(chunk.chunk_text)

    if miss_texts:
        try:
            fresh = await aembed_documents(miss_texts)
        except Exception:
            logger.warning(
                "aembed_documents failed for %d chunks; they will be skipped",
                len(miss_texts),
                exc_info=True,
            )
            return embeddings
        for chunk, vec in zip(miss_chunks, fresh, strict=False):
            chunk_id = str(chunk.id)
            embeddings[chunk_id] = vec
            if chunk.chunk_hash:
                try:
                    await redis_client.set_embedding(chunk.chunk_hash, vec)
                except Exception:
                    logger.warning(
                        "failed to cache embedding for chunk %s",
                        chunk_id,
                        exc_info=True,
                    )
    return embeddings


async def _reindex_document(
    doc: Any,
    *,
    repo: Any,
    redis_client: Any,
    aembed_documents: Any,
    build_text_nodes: Any,
    build_parent_text_nodes: Any,
    parent_mean_embeddings: Any,
    ingest_nodes: Any,
    ingest_parent_nodes: Any,
    delete_document_from_stores: Any,
    delete_parent_document_version: Any,
    es_delete_document_version: Any,
    es_index_nodes: Any,
) -> tuple[bool, int, str]:
    """Reindex a single document. Returns (ok, chunk_count, message).

    Loads chunks + ACL, derives child and parent vectors, and replaces one
    active version atomically from the command's point of view.  A failed
    required leg fails this document instead of silently producing a partial
    retrieval corpus.
    """
    doc_id = str(doc.id)
    chunks = await repo.get_chunks(doc_id)
    if not chunks:
        return False, 0, "no chunks in DB; skipped"

    doc_with_acl = await repo.get_by_id_with_acl(doc_id)
    if doc_with_acl is None:
        return False, 0, "document vanished between list and acl fetch"
    # build_text_nodes reads .acl_entries off the document.
    document = doc_with_acl

    children = [
        chunk for chunk in chunks if getattr(chunk, "chunk_type", "child") == "child"
    ]
    parents = [
        chunk for chunk in chunks if getattr(chunk, "chunk_type", "child") == "parent"
    ]
    embeddings = await _resolve_embeddings(
        children,
        redis_client=redis_client,
        aembed_documents=aembed_documents,
    )
    missing = sum(1 for chunk in children if str(chunk.id) not in embeddings)
    if missing:
        return False, 0, f"{missing}/{len(children)} child chunks have no embedding"

    child_nodes = build_text_nodes(children, document, embeddings)
    derived_parent_embeddings = parent_mean_embeddings(chunks, embeddings)
    parent_nodes = build_parent_text_nodes(
        parents, document, derived_parent_embeddings
    )
    if not child_nodes:
        return False, 0, "no child nodes built"

    version = int(document.active_version or document.version or 1)
    await delete_document_from_stores(doc_id, version)
    await delete_parent_document_version(doc_id, version)
    await es_delete_document_version(doc_id, version)
    await ingest_nodes(child_nodes)
    await ingest_parent_nodes(parent_nodes)
    await es_index_nodes(child_nodes + parent_nodes)
    node_count = len(child_nodes) + len(parent_nodes)
    return (
        True,
        node_count,
        f"indexed {len(child_nodes)} child + {len(parent_nodes)} parent nodes",
    )


async def _iter_documents(
    repo: Any,
    *,
    offset: int,
    limit: int | None,
    batch_size: int,
):
    """Yield documents page by page until exhausted or the cap is reached."""
    fetched = 0
    current_offset = offset
    while True:
        if limit is not None and fetched >= limit:
            return
        remaining = None
        if limit is not None:
            remaining = limit - fetched
        page_size = batch_size
        if remaining is not None and remaining < page_size:
            page_size = remaining
        if page_size <= 0:
            return
        page = await repo.list_documents(offset=current_offset, limit=page_size)
        if not page:
            return
        for doc in page:
            yield doc
        fetched += len(page)
        current_offset += len(page)
        if len(page) < page_size:
            return


async def main() -> int:
    args = _build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    # --- Boot infra (matches main.py + quant_eval.py: configure LlamaIndex
    # globals, then rely on lazy async_session_factory + redis_client). ---
    from copilot.infrastructure.database.connection import async_session_factory
    from copilot.infrastructure.elasticsearch.pipeline import (
        es_delete_document_version,
        es_index_nodes,
    )
    from copilot.infrastructure.langchain.embeddings import aembed_documents
    from copilot.infrastructure.llamaindex import ingest
    from copilot.infrastructure.llamaindex.settings import configure_llamaindex
    from copilot.infrastructure.redis.client import redis_client
    from copilot.infrastructure.repositories.document import DocumentRepository

    configure_llamaindex()

    try:
        await redis_client.connect()
    except Exception:
        # Embedding cache is an optimization; reindex still works (every chunk
        # gets embedded fresh) but is slower. Log and continue.
        logger.warning("redis connect failed; embeddings will not be cached", exc_info=True)

    total = 0
    ok = 0
    failed = 0
    failures: list[tuple[str, str]] = []

    run_start = time.perf_counter()

    try:
        if args.doc_id:
            async with async_session_factory() as session:
                repo = DocumentRepository(session)
                doc = await repo.get_by_id_with_acl(args.doc_id)
                if doc is None:
                    logger.error("document %s not found", args.doc_id)
                    return 1
                total = 1
                t0 = time.perf_counter()
                try:
                    success, n, msg = await _reindex_document(
                        doc,
                        repo=repo,
                        redis_client=redis_client,
                        aembed_documents=aembed_documents,
                        build_text_nodes=ingest.build_text_nodes,
                        build_parent_text_nodes=ingest.build_parent_text_nodes,
                        parent_mean_embeddings=ingest.parent_mean_embeddings,
                        ingest_nodes=ingest.ingest_nodes,
                        ingest_parent_nodes=ingest.ingest_parent_nodes,
                        delete_document_from_stores=ingest.delete_document_from_stores,
                        delete_parent_document_version=ingest.delete_parent_document_version,
                        es_delete_document_version=es_delete_document_version,
                        es_index_nodes=es_index_nodes,
                    )
                    if success:
                        ok += 1
                        logger.info(
                            "[1/1] doc=%s OK (%s, %.1fs)",
                            args.doc_id, msg, time.perf_counter() - t0,
                        )
                    else:
                        failed += 1
                        failures.append((args.doc_id, msg))
                        logger.warning(
                            "[1/1] doc=%s SKIP (%s)", args.doc_id, msg,
                        )
                except Exception:
                    failed += 1
                    err = "exception during reindex"
                    failures.append((args.doc_id, err))
                    logger.exception("doc %s failed", args.doc_id)
        else:
            async with async_session_factory() as session:
                repo = DocumentRepository(session)
                async for doc in _iter_documents(
                    repo,
                    offset=args.offset,
                    limit=args.limit,
                    batch_size=args.batch_size,
                ):
                    total += 1
                    doc_id = str(doc.id)
                    t0 = time.perf_counter()
                    try:
                        success, n, msg = await _reindex_document(
                            doc,
                            repo=repo,
                            redis_client=redis_client,
                            aembed_documents=aembed_documents,
                            build_text_nodes=ingest.build_text_nodes,
                            build_parent_text_nodes=ingest.build_parent_text_nodes,
                            parent_mean_embeddings=ingest.parent_mean_embeddings,
                            ingest_nodes=ingest.ingest_nodes,
                            ingest_parent_nodes=ingest.ingest_parent_nodes,
                            delete_document_from_stores=ingest.delete_document_from_stores,
                            delete_parent_document_version=ingest.delete_parent_document_version,
                            es_delete_document_version=es_delete_document_version,
                            es_index_nodes=es_index_nodes,
                        )
                        if success:
                            ok += 1
                            logger.info(
                                "[%d] doc=%s OK (%s, %d chunks, %.1fs)",
                                total, doc_id, msg, n, time.perf_counter() - t0,
                            )
                        else:
                            failed += 1
                            failures.append((doc_id, msg))
                            logger.warning(
                                "[%d] doc=%s SKIP (%s)", total, doc_id, msg,
                            )
                    except Exception:
                        failed += 1
                        failures.append((doc_id, "exception during reindex"))
                        logger.exception("[%d] doc=%s FAILED", total, doc_id)
    finally:
        # Dispose the engine pool + close redis so the process exits cleanly.
        # Cleanup is best-effort: never let a close failure mask a real error.
        with contextlib.suppress(Exception):
            await redis_client.close()
        with contextlib.suppress(Exception):
            from copilot.infrastructure.database.connection import engine as db_engine

            await db_engine.dispose()

    elapsed = time.perf_counter() - run_start
    print("\n=== Reindex summary ===")
    print(f"total:   {total}")
    print(f"ok:      {ok}")
    print(f"failed:  {failed}")
    print(f"elapsed: {elapsed:.1f}s")
    if failures:
        print("\nfailures:")
        for doc_id, reason in failures:
            print(f"  - {doc_id}: {reason}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
