"""Run a reproducible public Chinese candidate-pool retrieval evaluation.

The script uses the public ``mteb/T2Reranking`` development split from the
Hugging Face datasets server.  It deliberately avoids installing ``datasets``
or downloading the 115 MB corpus parquet: only the rows needed by the first N
query candidate pools are fetched.

This is a *candidate-pool* diagnostic, not an official full-corpus MTEB score.
It is useful for quickly validating the project's scorers and remote model
wiring before running the substantially larger ``mteb/T2Retrieval`` corpus.

Example::

    .venv/Scripts/python.exe scripts/hf_t2_reranking_eval.py --limit 20
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import html
import json
import math
import re
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from huggingface_hub import HfApi
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from copilot.application.evaluation.metrics import (  # noqa: E402
    mrr_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
)
from copilot.config import settings  # noqa: E402
from copilot.infrastructure.langchain.embeddings import get_embedding_model  # noqa: E402
from copilot.infrastructure.langchain.reranker import _rerank_dashscope  # noqa: E402
from copilot.infrastructure.textutils import tokenize_text as _tokenize  # noqa: E402

DATASET = "mteb/T2Reranking"
KNOWN_REVISION = "961bdb293be4d697193d006dfd4a1b88a69b0d74"
DATASET_SERVER = "https://datasets-server.huggingface.co"
PAGE_SIZE = 100
_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class EvalCase:
    """One query and its judged candidate pool."""

    query_id: str
    query: str
    candidate_ids: tuple[str, ...]
    relevant_ids: frozenset[str]


async def _get_json(
    client: httpx.AsyncClient,
    path: str,
    params: dict[str, str | int],
) -> dict[str, Any]:
    """GET one datasets-server response with bounded retries."""
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            response = await client.get(path, params=params)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            last_error = exc
            if attempt < 3:
                await asyncio.sleep(0.5 * (2**attempt))
    raise RuntimeError(f"Hugging Face datasets-server request failed: {last_error}")


async def _rows(
    client: httpx.AsyncClient,
    config: str,
    *,
    offset: int,
    length: int,
) -> tuple[list[dict[str, Any]], int]:
    payload = await _get_json(
        client,
        "/rows",
        {
            "dataset": DATASET,
            "config": config,
            "split": "dev",
            "offset": offset,
            "length": min(length, PAGE_SIZE),
        },
    )
    rows: list[dict[str, Any]] = []
    for item in payload.get("rows", []):
        if item.get("truncated_cells"):
            raise RuntimeError(
                f"datasets-server truncated cells in {config} row {item.get('row_idx')}"
            )
        rows.append(dict(item["row"]))
    return rows, int(payload.get("num_rows_total", len(rows)))


async def _window(
    client: httpx.AsyncClient,
    config: str,
    limit: int,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    while len(out) < limit:
        page, total = await _rows(
            client,
            config,
            offset=len(out),
            length=min(PAGE_SIZE, limit - len(out)),
        )
        out.extend(page)
        if not page or len(out) >= total:
            break
    return out[:limit]


async def _rows_for_document_ids(
    client: httpx.AsyncClient,
    config: str,
    document_ids: set[str],
    id_field: str,
) -> dict[str, dict[str, Any]]:
    """Scan ordered rows until all candidate document ids are collected."""
    found: dict[str, dict[str, Any]] = {}
    offset = 0
    total = math.inf
    while offset < total and len(found) < len(document_ids):
        page, total_rows = await _rows(
            client,
            config,
            offset=offset,
            length=PAGE_SIZE,
        )
        total = total_rows
        if not page:
            break
        for row in page:
            row_id = str(row[id_field])
            if row_id in document_ids:
                found[row_id] = row
        offset += len(page)
        if offset % 500 == 0 or len(found) == len(document_ids):
            print(f"  {config}: collected {len(found)}/{len(document_ids)} rows", flush=True)
    missing = document_ids - found.keys()
    if missing:
        preview = ", ".join(sorted(missing)[:5])
        raise RuntimeError(f"missing {len(missing)} {config} rows, first ids: {preview}")
    return found


def _clean_text(title: str, text: str, max_chars: int) -> tuple[str, int]:
    """Apply deterministic HTML cleanup similar to document preprocessing."""
    combined = f"{title}\n{text}" if title else text
    combined = html.unescape(combined).replace("<br>", "\n").replace("<br/>", "\n")
    combined = _TAG.sub(" ", combined)
    combined = _SPACE.sub(" ", combined).strip()
    return combined[:max_chars], len(combined)


async def _load_cases(
    limit: int,
    max_doc_chars: int,
) -> tuple[list[EvalCase], dict[str, str], str, str, dict[str, int | float | str]]:
    """Fetch the first N query pools and the corresponding qrels/documents."""
    info = await asyncio.to_thread(HfApi().dataset_info, DATASET)
    revision = str(info.sha)
    license_name = str(info.card_data.license if info.card_data else "unknown")
    timeout = httpx.Timeout(60.0, connect=15.0)
    async with httpx.AsyncClient(base_url=DATASET_SERVER, timeout=timeout) as client:
        query_rows, pool_rows = await asyncio.gather(
            _window(client, "queries", limit),
            _window(client, "top_ranked", limit),
        )
        query_by_id = {str(row["_id"]): str(row["text"]) for row in query_rows}
        pools = {str(row["query-id"]): tuple(map(str, row["corpus-ids"])) for row in pool_rows}
        if set(query_by_id) != set(pools):
            raise RuntimeError("query and top_ranked windows do not contain identical query ids")
        target_ids = {doc_id for candidate_ids in pools.values() for doc_id in candidate_ids}
        qrel_rows, corpus_rows = await asyncio.gather(
            _rows_for_document_ids(client, "default", target_ids, "corpus-id"),
            _rows_for_document_ids(client, "corpus", target_ids, "_id"),
        )

    cleaned_documents = {
        doc_id: _clean_text(
            str(row.get("title", "")),
            str(row.get("text", "")),
            max_doc_chars,
        )
        for doc_id, row in corpus_rows.items()
    }
    documents = {doc_id: value[0] for doc_id, value in cleaned_documents.items()}
    cases = [
        EvalCase(
            query_id=query_id,
            query=query_by_id[query_id],
            candidate_ids=pools[query_id],
            relevant_ids=frozenset(
                doc_id
                for doc_id in pools[query_id]
                if int(qrel_rows[doc_id]["score"]) > 0
            ),
        )
        for query_id in query_by_id
    ]
    if any(not case.relevant_ids for case in cases):
        raise RuntimeError("at least one sampled query has no positive relevance judgment")
    truncated_count = sum(1 for text, original_chars in cleaned_documents.values() if len(text) < original_chars)
    fingerprint_payload = {
        "queries": [
            {
                "query_id": case.query_id,
                "query": case.query,
                "candidate_ids": case.candidate_ids,
                "relevant_ids": sorted(case.relevant_ids),
            }
            for case in cases
        ],
        "documents": documents,
    }
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_payload, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    text_stats: dict[str, int | float | str] = {
        "documents_truncated": truncated_count,
        "document_truncation_rate": round(truncated_count / len(documents), 4),
        "max_original_document_chars": max(value[1] for value in cleaned_documents.values()),
        "cleaned_document_chars": sum(len(text) for text in documents.values()),
        "query_chars": sum(len(case.query) for case in cases),
        "sample_fingerprint_sha256": fingerprint,
    }
    return cases, documents, revision, license_name, text_stats


def _embedding_cache_path(
    cache_dir: Path,
    revision: str,
    limit: int,
    max_doc_chars: int,
) -> Path:
    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", settings.DASHSCOPE_EMBEDDING_MODEL)
    return cache_dir / (
        f"t2reranking-{revision[:12]}-{safe_model}-{settings.DASHSCOPE_EMBEDDING_DIMENSIONS}d-"
        f"n{limit}-chars{max_doc_chars}.npz"
    )


async def _embeddings(
    cases: list[EvalCase],
    documents: dict[str, str],
    cache_path: Path,
) -> dict[str, np.ndarray]:
    """Embed queries and documents, with a local compressed checkpoint."""
    keyed_texts: list[tuple[str, str]] = [
        (f"q:{case.query_id}", case.query) for case in cases
    ] + [(f"d:{doc_id}", text) for doc_id, text in documents.items()]
    expected_keys = [key for key, _ in keyed_texts]
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        cached_keys = cached["keys"].astype(str).tolist()
        if cached_keys == expected_keys:
            print(f"  embedding cache hit: {cache_path}", flush=True)
            matrix = cached["vectors"].astype(np.float32)
            return dict(zip(cached_keys, matrix, strict=True))
        print("  embedding cache keys changed; rebuilding cache", flush=True)

    model = get_embedding_model()
    vectors: list[list[float]] = []
    batch_size = 100
    for start in range(0, len(keyed_texts), batch_size):
        batch = keyed_texts[start : start + batch_size]
        batch_vectors = await model.aembed_documents([text for _, text in batch])
        if len(batch_vectors) != len(batch):
            raise RuntimeError(
                f"embedding backend returned {len(batch_vectors)} vectors for {len(batch)} inputs"
            )
        vectors.extend(batch_vectors)
        print(f"  embedded {len(vectors)}/{len(keyed_texts)} texts", flush=True)

    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.maximum(norms, 1e-12)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, keys=np.asarray(expected_keys), vectors=matrix)
    return dict(zip(expected_keys, matrix, strict=True))


def _dense_order(
    case: EvalCase,
    embeddings: dict[str, np.ndarray],
) -> list[str]:
    query = embeddings[f"q:{case.query_id}"]
    scored = [
        (doc_id, float(np.dot(query, embeddings[f"d:{doc_id}"])))
        for doc_id in case.candidate_ids
    ]
    scored.sort(key=lambda item: item[1], reverse=True)
    return [doc_id for doc_id, _ in scored]


def _bm25_order(case: EvalCase, documents: dict[str, str]) -> list[str]:
    tokenized_corpus = [_tokenize(documents[doc_id]) for doc_id in case.candidate_ids]
    query_tokens = _tokenize(case.query)
    if not query_tokens or not any(tokenized_corpus):
        return list(case.candidate_ids)
    scores = BM25Okapi(tokenized_corpus).get_scores(query_tokens)
    ranked = sorted(
        zip(case.candidate_ids, scores, strict=True),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    return [doc_id for doc_id, _ in ranked]


def _rrf_order(dense: list[str], bm25: list[str], k: float = 60.0) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in (dense, bm25):
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)


async def _rerank_orders(
    cases: list[EvalCase],
    documents: dict[str, str],
    rrf_orders: dict[str, list[str]],
    candidate_limit: int,
    concurrency: int,
) -> tuple[dict[str, list[str]], list[float]]:
    semaphore = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []

    async def run_one(case: EvalCase) -> tuple[str, list[str], float]:
        ids = rrf_orders[case.query_id][:candidate_limit]
        payload = [
            {"id": doc_id, "content": documents[doc_id], "score": 0.0}
            for doc_id in ids
        ]
        async with semaphore:
            started = time.perf_counter()
            result = await _rerank_dashscope(case.query, payload, len(payload))
            latency_ms = (time.perf_counter() - started) * 1000
        ranked_ids = [str(item["id"]) for item in result]
        if set(ranked_ids) != set(ids):
            raise RuntimeError(f"reranker lost or duplicated candidates for {case.query_id}")
        return case.query_id, ranked_ids, latency_ms

    tasks = [asyncio.create_task(run_one(case)) for case in cases]
    out: dict[str, list[str]] = {}
    for completed, task in enumerate(asyncio.as_completed(tasks), start=1):
        query_id, order, latency_ms = await task
        out[query_id] = order
        latencies_ms.append(latency_ms)
        print(f"  reranked {completed}/{len(tasks)} queries", flush=True)
    return out, latencies_ms


def _score(
    cases: list[EvalCase],
    orders: dict[str, list[str]],
    k: int,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    per_case: dict[str, dict[str, float]] = {}
    for case in cases:
        order = orders[case.query_id]
        relevant = list(case.relevant_ids)
        per_case[case.query_id] = {
            f"recall@{k}": recall_at_k(order, relevant, k),
            f"mrr@{k}": mrr_at_k(order, relevant, k),
            f"ndcg@{k}": ndcg_at_k(order, relevant, k),
        }
    aggregate = {
        name: round(statistics.fmean(row[name] for row in per_case.values()), 4)
        for name in next(iter(per_case.values()))
    }
    return aggregate, per_case


def _paired_comparison(
    baseline: dict[str, dict[str, float]],
    candidate: dict[str, dict[str, float]],
) -> dict[str, dict[str, float | int | list[float]]]:
    """Paired deltas with a deterministic query-level bootstrap interval."""
    rng = np.random.default_rng(42)
    out: dict[str, dict[str, float | int | list[float]]] = {}
    metric_names = list(next(iter(baseline.values())))
    query_ids = list(baseline)
    for metric in metric_names:
        deltas = np.asarray(
            [candidate[query_id][metric] - baseline[query_id][metric] for query_id in query_ids],
            dtype=np.float64,
        )
        samples = rng.choice(deltas, size=(5000, len(deltas)), replace=True).mean(axis=1)
        out[metric] = {
            "mean_delta": round(float(deltas.mean()), 4),
            "bootstrap_95ci": [
                round(float(np.percentile(samples, 2.5)), 4),
                round(float(np.percentile(samples, 97.5)), 4),
            ],
            "wins": int(np.count_nonzero(deltas > 1e-12)),
            "losses": int(np.count_nonzero(deltas < -1e-12)),
            "ties": int(np.count_nonzero(np.abs(deltas) <= 1e-12)),
        }
    return out


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=20, help="First N dev query pools (default: 20).")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rerank-candidates", type=int, default=20)
    parser.add_argument("--rerank-concurrency", type=int, default=2)
    parser.add_argument("--max-doc-chars", type=int, default=3000)
    parser.add_argument(
        "--max-estimated-cost-cny",
        type=float,
        default=2.0,
        help="Abort if the conservative input-character cost proxy exceeds this amount.",
    )
    parser.add_argument("--skip-rerank", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "runs" / "hf_cache")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


async def _main(args: argparse.Namespace) -> Path:
    if args.limit <= 0 or args.limit > 100:
        raise ValueError("--limit must be between 1 and 100 for this smoke evaluator")
    if args.top_k <= 0 or args.rerank_candidates < args.top_k:
        raise ValueError("--rerank-candidates must be at least --top-k")
    if settings.EMBEDDING_PROVIDER != "dashscope":
        raise RuntimeError("this public smoke evaluator currently requires EMBEDDING_PROVIDER=dashscope")
    if not args.skip_rerank and settings.RERANK_PROVIDER != "dashscope":
        raise RuntimeError("reranker evaluation currently requires RERANK_PROVIDER=dashscope")

    overall_started = time.perf_counter()
    print(f"Loading {args.limit} public query pools from {DATASET} ...", flush=True)
    load_started = time.perf_counter()
    cases, documents, revision, license_name, text_stats = await _load_cases(
        args.limit,
        args.max_doc_chars,
    )
    download_seconds = time.perf_counter() - load_started
    if revision != KNOWN_REVISION:
        print(f"WARNING: dataset revision changed from {KNOWN_REVISION} to {revision}", flush=True)
    print(
        f"Loaded {len(cases)} queries, {len(documents)} candidates, revision {revision[:12]}",
        flush=True,
    )
    # A conservative preflight proxy: all cleaned candidate text is counted
    # once for embeddings and once for reranking. DashScope bills tokens, not
    # characters, so this is only a safety ceiling and never an invoice.
    paid_input_char_proxy = int(text_stats["cleaned_document_chars"]) * (
        1 if args.skip_rerank else 2
    ) + int(text_stats["query_chars"]) * (1 if args.skip_rerank else 2)
    estimated_cost_cny = paid_input_char_proxy / 1_000_000 * 0.5
    print(
        f"Conservative paid-input proxy: {paid_input_char_proxy:,} chars, "
        f"estimated <= CNY {estimated_cost_cny:.2f}",
        flush=True,
    )
    if estimated_cost_cny > args.max_estimated_cost_cny:
        raise RuntimeError(
            f"estimated cost CNY {estimated_cost_cny:.2f} exceeds "
            f"--max-estimated-cost-cny {args.max_estimated_cost_cny:.2f}"
        )

    cache_path = _embedding_cache_path(
        args.cache_dir,
        revision,
        args.limit,
        args.max_doc_chars,
    )
    embed_started = time.perf_counter()
    embeddings = await _embeddings(cases, documents, cache_path)
    embedding_seconds = time.perf_counter() - embed_started

    score_started = time.perf_counter()
    dense_orders: dict[str, list[str]] = {}
    bm25_orders: dict[str, list[str]] = {}
    rrf_orders: dict[str, list[str]] = {}
    for case in cases:
        dense = _dense_order(case, embeddings)
        bm25 = _bm25_order(case, documents)
        dense_orders[case.query_id] = dense
        bm25_orders[case.query_id] = bm25
        rrf_orders[case.query_id] = _rrf_order(dense, bm25)
    scoring_seconds = time.perf_counter() - score_started

    strategies = {
        "dense_only": dense_orders,
        "bm25_only": bm25_orders,
        "hybrid_rrf": rrf_orders,
    }
    rerank_latencies: list[float] = []
    rerank_seconds = 0.0
    if not args.skip_rerank:
        rerank_started = time.perf_counter()
        reranked, rerank_latencies = await _rerank_orders(
            cases,
            documents,
            rrf_orders,
            min(args.rerank_candidates, max(len(case.candidate_ids) for case in cases)),
            args.rerank_concurrency,
        )
        rerank_seconds = time.perf_counter() - rerank_started
        strategies["hybrid_rrf_qwen3_rerank"] = reranked

    metrics: dict[str, dict[str, float]] = {}
    per_case: dict[str, dict[str, dict[str, float]]] = {}
    for name, orders in strategies.items():
        aggregate, details = _score(cases, orders, args.top_k)
        metrics[name] = aggregate
        per_case[name] = details
    comparisons = {
        "dense_only_to_hybrid_rrf": _paired_comparison(
            per_case["dense_only"],
            per_case["hybrid_rrf"],
        )
    }
    if "hybrid_rrf_qwen3_rerank" in per_case:
        comparisons["dense_only_to_hybrid_rrf_qwen3_rerank"] = _paired_comparison(
            per_case["dense_only"],
            per_case["hybrid_rrf_qwen3_rerank"],
        )
        comparisons["hybrid_rrf_to_hybrid_rrf_qwen3_rerank"] = _paired_comparison(
            per_case["hybrid_rrf"],
            per_case["hybrid_rrf_qwen3_rerank"],
        )

    relevant_counts = [len(case.relevant_ids) for case in cases]
    candidate_counts = [len(case.candidate_ids) for case in cases]
    oracle_recall = statistics.fmean(min(args.top_k, count) / count for count in relevant_counts)
    now = datetime.now(UTC)
    output = args.output or ROOT / "runs" / "public_eval" / f"t2-reranking-{now:%Y%m%dT%H%M%SZ}.json"
    report = {
        "schema_version": 1,
        "created_at": now.isoformat(),
        "evaluation_scope": "candidate_pool_smoke_not_official_full_corpus_mteb",
        "dataset": {
            "name": DATASET,
            "split": "dev",
            "revision": revision,
            "known_revision": KNOWN_REVISION,
            "license_from_dataset_card": license_name,
            "selection": f"first_{len(cases)}_queries",
            "query_count": len(cases),
            "candidate_count": len(documents),
            "avg_candidates_per_query": round(statistics.fmean(candidate_counts), 2),
            "avg_relevant_per_query": round(statistics.fmean(relevant_counts), 2),
            f"oracle_recall@{args.top_k}": round(oracle_recall, 4),
            **text_stats,
        },
        "configuration": {
            "text_cleanup": "html_unescape_strip_tags_collapse_whitespace_v1",
            "max_doc_chars": args.max_doc_chars,
            "top_k": args.top_k,
            "rrf_k": 60.0,
            "rerank_candidates": args.rerank_candidates,
            "queries_with_rerank_candidate_truncation": sum(
                len(case.candidate_ids) > args.rerank_candidates for case in cases
            ),
            "embedding_provider": settings.EMBEDDING_PROVIDER,
            "embedding_model": settings.DASHSCOPE_EMBEDDING_MODEL,
            "embedding_dimensions": settings.DASHSCOPE_EMBEDDING_DIMENSIONS,
            "rerank_provider": None if args.skip_rerank else settings.RERANK_PROVIDER,
            "rerank_model": None if args.skip_rerank else settings.DASHSCOPE_RERANK_MODEL,
            "bm25": "rank_bm25.BM25Okapi+jieba_project_tokenizer",
            "cost_guard": {
                "method": "conservative_cleaned_character_proxy_not_billed_tokens",
                "assumed_cny_per_million_input_units_per_model": 0.5,
                "paid_input_character_proxy": paid_input_char_proxy,
                "estimated_cost_cny_upper_proxy": round(estimated_cost_cny, 4),
                "max_estimated_cost_cny": args.max_estimated_cost_cny,
            },
        },
        "metrics": metrics,
        "paired_comparisons": comparisons,
        "timing": {
            "download_seconds": round(download_seconds, 3),
            "embedding_seconds": round(embedding_seconds, 3),
            "local_scoring_seconds": round(scoring_seconds, 3),
            "rerank_seconds": round(rerank_seconds, 3),
            "rerank_latency_p50_ms": round(percentile(rerank_latencies, 50), 2),
            "rerank_latency_p95_ms": round(percentile(rerank_latencies, 95), 2),
            "total_seconds": round(time.perf_counter() - overall_started, 3),
        },
        "cases": [
            {
                "query_id": case.query_id,
                "query": case.query,
                "candidate_count": len(case.candidate_ids),
                "relevant_count": len(case.relevant_ids),
                "metrics": {name: per_case[name][case.query_id] for name in strategies},
            }
            for case in cases
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    print(json.dumps(comparisons, ensure_ascii=False, indent=2), flush=True)
    print(f"Report: {output}", flush=True)
    return output


if __name__ == "__main__":
    asyncio.run(_main(_parse_args()))
