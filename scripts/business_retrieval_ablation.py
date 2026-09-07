"""Run a project-specific retrieval ablation on one shared business dataset.

This runner intentionally bypasses answer generation. It evaluates the same
query/qrels against four retrieval stages while leaving the production RAG
route hybrid-only::

    dense_only
    bm25_only
    hybrid_rrf
    hybrid_rrf_rerank

The output is one JSON audit artifact containing per-query rankings, absolute
document/evidence metrics, runtime provenance and paired bootstrap deltas. If
multiple query variants share ``topic_id``, ``--bootstrap-unit auto`` resamples
topic clusters rather than treating paraphrases as independent observations.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from copilot.application.evaluation.chunk_metrics import (
    evidence_mrr_at_k,
    evidence_precision_at_k,
    evidence_recall_at_k,
    evidence_text_coverage_at_k,
)
from copilot.application.evaluation.metrics import (
    cluster_paired_bootstrap,
    dedupe_doc_keys,
    doc_key_from_filename,
    mean,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap,
    precision_at_k,
    recall_at_k,
)
from copilot.config import settings
from copilot.infrastructure.langchain.reranker import rerank_documents
from copilot.infrastructure.llamaindex.retriever import HybridLlamaRetriever

logger = logging.getLogger("business_retrieval_ablation")
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "tests" / "evaluation" / "datasets" / "golden_dataset.jsonl"

RetrievalMode = Literal["hybrid", "dense", "bm25"]
STRATEGIES: dict[str, tuple[RetrievalMode, bool]] = {
    "dense_only": ("dense", False),
    "bm25_only": ("bm25", False),
    "hybrid_rrf": ("hybrid", False),
    "hybrid_rrf_rerank": ("hybrid", True),
}
IR_FIELDS = ("recall_at_5", "precision_at_5", "mrr_at_5", "ndcg_at_5")
EVIDENCE_FIELDS = (
    "recall_at_5",
    "precision_at_5",
    "mrr_at_5",
    "text_coverage_at_5",
)


def _git_provenance() -> dict[str, str | bool]:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        return {"sha": sha or "unknown", "dirty": bool(status)}
    except OSError:
        return {"sha": "unknown", "dirty": True}


def load_dataset(path: Path, categories: set[str] | None = None) -> list[dict]:
    """Load and validate retrieval qrels without mutating the source file."""
    cases: list[dict] = []
    ids: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            case = json.loads(line)
            case_id = str(case.get("id") or "")
            if not case_id:
                raise ValueError(f"{path}:{line_number}: id is required")
            if case_id in ids:
                raise ValueError(f"{path}:{line_number}: duplicate id {case_id}")
            ids.add(case_id)
            if not str(case.get("question") or "").strip():
                raise ValueError(f"{path}:{line_number}: question is required")
            if "expected_documents" not in case:
                raise ValueError(
                    f"{path}:{line_number}: expected_documents is required "
                    "(use [] only for intentional out-of-scope cases)"
                )
            if categories and str(case.get("category")) not in categories:
                continue
            case["topic_id"] = str(case.get("topic_id") or case_id)
            case["query_variant"] = str(case.get("query_variant") or "canonical")
            cases.append(case)
    return cases


def _document_key(document: dict[str, Any]) -> str:
    return str(
        document.get("document_id")
        or document.get("filename")
        or document.get("source")
        or document.get("id")
        or ""
    )


def _select_diverse(
    documents: list[dict[str, Any]],
    *,
    top_k: int,
    max_chunks_per_document: int,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    seen_chunks: set[str] = set()
    for document in documents:
        chunk_id = str(document.get("id") or "")
        if chunk_id and chunk_id in seen_chunks:
            continue
        if chunk_id:
            seen_chunks.add(chunk_id)
        document_key = _document_key(document)
        if counts[document_key] >= max_chunks_per_document:
            continue
        selected.append(document)
        counts[document_key] += 1
        if len(selected) >= top_k:
            break
    return selected


def _score_sources(case: dict, sources: list[dict], cutoff: int) -> dict[str, Any]:
    expected_documents = list(case.get("expected_documents") or [])
    expected_evidence = list(case.get("expected_evidence") or [])
    retrieved_documents = dedupe_doc_keys(
        doc_key_from_filename(source.get("filename", "")) for source in sources
    )
    ir_metrics = {
        "recall_at_5": round(recall_at_k(retrieved_documents, expected_documents, cutoff), 6),
        "precision_at_5": round(precision_at_k(retrieved_documents, expected_documents, cutoff), 6),
        "mrr_at_5": round(mrr_at_k(retrieved_documents, expected_documents, cutoff), 6),
        "ndcg_at_5": round(ndcg_at_k(retrieved_documents, expected_documents, cutoff), 6),
    }
    evidence_metrics = {
        "recall_at_5": round(evidence_recall_at_k(sources, expected_evidence, cutoff), 6),
        "precision_at_5": round(evidence_precision_at_k(sources, expected_evidence, cutoff), 6),
        "mrr_at_5": round(evidence_mrr_at_k(sources, expected_evidence, cutoff), 6),
        "text_coverage_at_5": round(
            evidence_text_coverage_at_k(sources, expected_evidence, cutoff),
            6,
        ),
    }
    return {
        "retrieved_documents": retrieved_documents[:cutoff],
        "ir_metrics": ir_metrics,
        "evidence_metrics": evidence_metrics,
    }


def _aggregate_strategy(records: list[dict]) -> dict[str, Any]:
    with_docs = [record for record in records if record.get("expected_documents")]
    with_evidence = [record for record in records if record.get("expected_evidence")]
    successful = [record for record in records if not record.get("error")]
    rerank_backends = Counter(
        backend
        for record in successful
        for backend in record.get("rerank_backends", [])
    )
    return {
        "queries": len(records),
        "successful": len(successful),
        "errors": len(records) - len(successful),
        "questions_with_document_qrels": len(with_docs),
        "questions_with_evidence_qrels": len(with_evidence),
        "document_ir": {
            field.replace("_at_5", "@5"): mean(
                record["ir_metrics"][field] for record in with_docs
            )
            for field in IR_FIELDS
        },
        "evidence_ir": {
            field.replace("_at_5", "@5"): mean(
                record["evidence_metrics"][field] for record in with_evidence
            )
            for field in EVIDENCE_FIELDS
        },
        "latency_ms": {
            "mean": mean(record["latency_ms"] for record in successful),
            "note": "diagnostic only; strategy order and embedding/BM25 caches are not latency-controlled",
        },
        "rerank_backends": dict(sorted(rerank_backends.items())),
    }


def _build_comparisons(
    records_by_strategy: dict[str, list[dict]],
    *,
    baseline: str,
    samples: int,
    seed: int,
    bootstrap_unit: str,
) -> dict[str, Any]:
    if baseline not in records_by_strategy:
        raise ValueError(f"baseline strategy not present: {baseline}")
    comparisons: dict[str, Any] = {}
    strategies = list(records_by_strategy)
    requested_pairs = [
        (baseline, strategy) for strategy in strategies if strategy != baseline
    ]
    # In addition to one common baseline, compare adjacent pipeline stages so
    # the report can isolate BM25->RRF and RRF->Rerank marginal effects.
    requested_pairs.extend(zip(strategies, strategies[1:], strict=False))
    unique_pairs = list(dict.fromkeys(requested_pairs))

    for baseline_strategy, candidate_strategy in unique_pairs:
        baseline_by_id = {
            str(record["id"]): record
            for record in records_by_strategy[baseline_strategy]
        }
        candidate_by_id = {
            str(record["id"]): record
            for record in records_by_strategy[candidate_strategy]
        }
        if set(candidate_by_id) != set(baseline_by_id):
            raise ValueError(
                f"case ids differ between {baseline_strategy} and {candidate_strategy}"
            )
        case_ids = sorted(baseline_by_id)
        topic_ids = [
            str(baseline_by_id[case_id]["topic_id"]) for case_id in case_ids
        ]
        repeated_topics = len(set(topic_ids)) < len(topic_ids)
        effective_unit = (
            "topic"
            if bootstrap_unit == "topic" or (bootstrap_unit == "auto" and repeated_topics)
            else "query"
        )
        metrics: dict[str, Any] = {}
        for section, fields in (("document", IR_FIELDS), ("evidence", EVIDENCE_FIELDS)):
            for field in fields:
                key = f"{section}_{field.replace('_at_5', '@5')}"
                baseline_values: list[float | None] = []
                candidate_values: list[float | None] = []
                for case_id in case_ids:
                    baseline_record = baseline_by_id[case_id]
                    candidate_record = candidate_by_id[case_id]
                    has_truth = (
                        baseline_record.get("expected_documents")
                        if section == "document"
                        else baseline_record.get("expected_evidence")
                    )
                    metric_block = "ir_metrics" if section == "document" else "evidence_metrics"
                    baseline_values.append(
                        float(baseline_record[metric_block][field]) if has_truth else None
                    )
                    candidate_values.append(
                        float(candidate_record[metric_block][field]) if has_truth else None
                    )
                if effective_unit == "topic":
                    result = cluster_paired_bootstrap(
                        baseline_values,
                        candidate_values,
                        topic_ids,
                        samples=samples,
                        seed=seed,
                    )
                else:
                    result = {
                        **paired_bootstrap(
                            baseline_values,
                            candidate_values,
                            samples=samples,
                            seed=seed,
                        ),
                        "clusters": len(set(topic_ids)),
                        "resampling_unit": "query",
                    }
                result["verdict"] = (
                    "improved"
                    if result["significant"] and result["delta"] > 0
                    else "regressed"
                    if result["significant"] and result["delta"] < 0
                    else "inconclusive"
                )
                metrics[key] = result
        comparisons[f"{baseline_strategy}_to_{candidate_strategy}"] = {
            "baseline": baseline_strategy,
            "candidate": candidate_strategy,
            "bootstrap_unit": effective_unit,
            "query_pairs": len(case_ids),
            "topic_clusters": len(set(topic_ids)),
            "metrics": metrics,
        }
    return comparisons


async def _resolve_acl(username: str, user_id: str | None) -> tuple[str, list[str] | None, bool]:
    from sqlalchemy import select

    from copilot.application.document.acl_service import ACLService
    from copilot.infrastructure.database.connection import async_session_factory
    from copilot.infrastructure.database.models.user import UserModel

    async with async_session_factory() as session:
        if user_id:
            principal_id = str(UUID(user_id))
        else:
            result = await session.execute(
                select(UserModel).where(UserModel.username == username)
            )
            user = result.scalar_one_or_none()
            if user is None:
                raise ValueError(f"evaluation user not found: {username}")
            principal_id = str(user.id)
        acl_filter = await ACLService(session).build_filter(principal_id)
        accessible = None if acl_filter.is_admin else list(acl_filter.accessible_document_ids)
        return principal_id, accessible, bool(acl_filter.is_admin)


async def _evaluate_one(
    case: dict,
    *,
    mode: RetrievalMode,
    use_rerank: bool,
    accessible_document_ids: list[str] | None,
    candidate_k: int,
    final_k: int,
    max_chunks_per_document: int,
    timeout_seconds: float,
) -> dict[str, Any]:
    start = time.perf_counter()
    sources: list[dict] = []
    error: str | None = None
    try:
        retriever = HybridLlamaRetriever(similarity_top_k=candidate_k)
        sources = await asyncio.wait_for(
            retriever.aretrieve(
                str(case["question"]),
                top_k=candidate_k,
                accessible_document_ids=accessible_document_ids,
                retrieval_mode=mode,
            ),
            timeout=timeout_seconds,
        )
        if use_rerank and sources:
            sources = await asyncio.wait_for(
                rerank_documents(
                    str(case["question"]),
                    sources,
                    top_k=min(len(sources), max(final_k * 2, final_k + 4)),
                ),
                timeout=timeout_seconds,
            )
        sources = _select_diverse(
            sources,
            top_k=final_k,
            max_chunks_per_document=max_chunks_per_document,
        )
    except TimeoutError:
        error = f"TimeoutError: exceeded {timeout_seconds:.0f}s"
    except Exception as exc:  # noqa: BLE001 - preserve per-query evidence
        error = f"{type(exc).__name__}: {exc}"

    scored = _score_sources(case, sources, final_k)
    return {
        "id": str(case["id"]),
        "topic_id": str(case["topic_id"]),
        "query_variant": str(case["query_variant"]),
        "category": case.get("category"),
        "difficulty": case.get("difficulty"),
        "document_type": case.get("document_type", "md"),
        "question": str(case["question"]),
        "expected_documents": list(case.get("expected_documents") or []),
        "expected_evidence": list(case.get("expected_evidence") or []),
        "sources": sources,
        **scored,
        "latency_ms": round((time.perf_counter() - start) * 1000, 3),
        "rerank_backends": sorted(
            {
                str(source.get("rerank_backend"))
                for source in sources
                if source.get("rerank_backend")
            }
        ),
        "error": error,
    }


async def run(args: argparse.Namespace) -> dict[str, Any]:
    categories = set(args.categories.split(",")) if args.categories else None
    cases = load_dataset(args.dataset, categories)
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        raise ValueError("no evaluation cases selected")
    principal_id, accessible_document_ids, is_admin = await _resolve_acl(
        args.username,
        args.user_id,
    )
    semaphore = asyncio.Semaphore(args.concurrency)

    async def bounded(case: dict, mode: RetrievalMode, use_rerank: bool) -> dict:
        async with semaphore:
            return await _evaluate_one(
                case,
                mode=mode,
                use_rerank=use_rerank,
                accessible_document_ids=accessible_document_ids,
                candidate_k=args.candidate_k,
                final_k=args.final_k,
                max_chunks_per_document=args.max_chunks_per_document,
                timeout_seconds=args.timeout,
            )

    records_by_strategy: dict[str, list[dict]] = {}
    for strategy in args.strategies:
        mode, use_rerank = STRATEGIES[strategy]
        logger.info("running %s over %d cases", strategy, len(cases))
        records_by_strategy[strategy] = await asyncio.gather(
            *(bounded(case, mode, use_rerank) for case in cases)
        )

    comparisons = _build_comparisons(
        records_by_strategy,
        baseline=args.baseline,
        samples=args.bootstrap_samples,
        seed=args.bootstrap_seed,
        bootstrap_unit=args.bootstrap_unit,
    )
    git = _git_provenance()
    return {
        "schema_version": 1,
        "evaluation_scope": "project_business_retrieval_ablation",
        "created_at": datetime.now(UTC).isoformat(),
        "provenance": {
            "git_sha": git["sha"],
            "git_dirty": git["dirty"],
            "dataset": {
                "path": args.dataset.as_posix(),
                "sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
                "selected_case_ids": [str(case["id"]) for case in cases],
                "query_count": len(cases),
                "topic_count": len({str(case["topic_id"]) for case in cases}),
            },
            "models": {
                "embedding_provider": settings.EMBEDDING_PROVIDER,
                "embedding_model": (
                    settings.DASHSCOPE_EMBEDDING_MODEL
                    if settings.EMBEDDING_PROVIDER == "dashscope"
                    else settings.EMBEDDING_MODEL
                ),
                "embedding_dimensions": (
                    settings.DASHSCOPE_EMBEDDING_DIMENSIONS
                    if settings.EMBEDDING_PROVIDER == "dashscope"
                    else settings.EMBEDDING_DIMENSION
                ),
                "rerank_provider": settings.RERANK_PROVIDER,
                "rerank_model": settings.DASHSCOPE_RERANK_MODEL,
            },
            "retrieval": {
                "strategies": args.strategies,
                "candidate_k": args.candidate_k,
                "final_k": args.final_k,
                "rrf_k": 60.0,
                "max_chunks_per_document": args.max_chunks_per_document,
                "corpus_version": settings.RAG_CORPUS_VERSION,
            },
            "execution": {
                "concurrency": args.concurrency,
                "timeout_seconds": args.timeout,
                "bootstrap_samples": args.bootstrap_samples,
                "bootstrap_seed": args.bootstrap_seed,
                "bootstrap_unit": args.bootstrap_unit,
            },
            "cache": {
                "answer_cache": "not_applicable",
                "latency_comparability": "diagnostic_only_not_cache_controlled",
            },
            "principal": {
                "user_id": principal_id,
                "username": args.username if not args.user_id else None,
                "is_admin": is_admin,
                "accessible_document_count": (
                    None if accessible_document_ids is None else len(accessible_document_ids)
                ),
            },
        },
        "summaries": {
            strategy: _aggregate_strategy(records)
            for strategy, records in records_by_strategy.items()
        },
        "comparisons": comparisons,
        "records": records_by_strategy,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Business-set Dense/BM25/RRF/Rerank retrieval ablation."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--recompare",
        type=Path,
        help="Recompute bootstrap comparisons from an existing artifact without retrieval.",
    )
    parser.add_argument("--username", default="admin")
    parser.add_argument("--user-id")
    parser.add_argument("--categories", help="Comma-separated category filter.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--final-k", type=int, default=5)
    parser.add_argument("--max-chunks-per-document", type=int, default=2)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument(
        "--bootstrap-unit",
        choices=("auto", "query", "topic"),
        default="auto",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=tuple(STRATEGIES),
        default=list(STRATEGIES),
    )
    parser.add_argument("--baseline", choices=tuple(STRATEGIES), default="dense_only")
    parser.add_argument("--require-success", action="store_true")
    parser.add_argument("--require-rerank-backend")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.baseline not in args.strategies:
        raise ValueError("--baseline must be included in --strategies")
    for name in ("candidate_k", "final_k", "max_chunks_per_document", "concurrency", "bootstrap_samples"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be >= 1")
    if args.final_k > args.candidate_k:
        raise ValueError("--final-k must be <= --candidate-k")
    if args.limit < 0:
        raise ValueError("--limit must be >= 0")
    if args.timeout <= 0:
        raise ValueError("--timeout must be > 0")


def main() -> int:
    args = _build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        _validate_args(args)
        if args.recompare:
            artifact = json.loads(args.recompare.read_text(encoding="utf-8"))
            artifact["schema_version"] = max(2, int(artifact.get("schema_version", 1)))
            artifact["recompared_at"] = datetime.now(UTC).isoformat()
            artifact["comparisons"] = _build_comparisons(
                artifact["records"],
                baseline=args.baseline,
                samples=args.bootstrap_samples,
                seed=args.bootstrap_seed,
                bootstrap_unit=args.bootstrap_unit,
            )
            execution = artifact.setdefault("provenance", {}).setdefault(
                "execution", {}
            )
            execution.update(
                {
                    "bootstrap_samples": args.bootstrap_samples,
                    "bootstrap_seed": args.bootstrap_seed,
                    "bootstrap_unit": args.bootstrap_unit,
                }
            )
        else:
            artifact = asyncio.run(run(args))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        logger.error("ablation failed: %s", exc)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("wrote %s", args.out)

    failures: list[str] = []
    if args.require_success:
        failures.extend(
            strategy
            for strategy, summary in artifact["summaries"].items()
            if summary["errors"]
        )
    if args.require_rerank_backend:
        rerank_summary = artifact["summaries"].get("hybrid_rrf_rerank", {})
        observed = set((rerank_summary.get("rerank_backends") or {}).keys())
        if observed != {args.require_rerank_backend}:
            failures.append(
                "rerank_backend=" + ",".join(sorted(observed) or ["none"])
            )
    if failures:
        logger.error("quality gate failed: %s", "; ".join(failures))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
