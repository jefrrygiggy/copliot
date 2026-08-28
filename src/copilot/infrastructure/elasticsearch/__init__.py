"""Elasticsearch infrastructure: the lexical (BM25-scored) retrieval leg.

Restored 2026-08-28 replacing the in-process ``rank_bm25`` fit:

* :mod:`.client` — lazy ``AsyncElasticsearch`` singleton (mirrors the Milvus
  client pattern so app startup stays cheap).
* :mod:`.index` — idempotent index bootstrap (mapping + analyzer).
* :mod:`.pipeline` — write/delete side of the ingestion pipeline (dual-write
  alongside Milvus in the index consumer).
* :mod:`.retrieval` — the lexical ``aretrieve`` contract honoured by the
  hybrid retriever seam (positive-score-only, ``[]`` semantics preserved).

Why a real inverted index beats the in-process fit it replaces:

* ``rank_bm25.BM25Okapi`` scores **every** document in the corpus per query
  (O(total tokens)) and must be **re-fit per ACL scope** because its corpus is
  pre-filtered in SQL. ES answers a query in O(matching postings) and filters
  ACL/versions at query time, so **one global index serves every principal**.
"""
