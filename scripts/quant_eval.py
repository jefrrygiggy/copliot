"""Quantitative RAG evaluation — single-strategy slice runner.

Runs all (or a subset of) golden-dataset questions through the RAG engine
under a single strategy, collects per-question metrics, and writes a JSON
slice file for later aggregation by ``scripts/quant_report.py``.

Designed to be invoked once per strategy by the Workflow orchestrator
(``.claude/workflows/quant_eval.wf.cjs``), but also runnable standalone::

    uv run python scripts/quant_eval.py \
        --strategy deep_research \
        --categories hr,finance \
        --concurrency 4 \
        --out runs/20260707/deep_research.json

Why direct engine access (not HTTP): the LangGraph engine's ``RAGResult``
carries ``sources[].content``, ``metadata.verification`` and
``metadata.token_usage`` — the HTTP router strips ``content`` from sources,
which would break keyword-precision and the verification readout.

ACL note: ``RetrievalNode`` filters documents by ``list_accessible_document_ids(user_id)``,
so the eval user must have read access to the indexed demo_data. By default
we resolve ``username=admin`` from the DB; override with ``--user-id``.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from uuid import UUID, uuid4

# Force HuggingFace offline BEFORE any HF/langchain import. The remote BGE
# service is the primary embedding backend; when it occasionally fails the
# code falls back to a local HuggingFaceEmbeddings model, which by default
# pings huggingface.co to verify the model revision. On a network-restricted
# machine that HEAD request times out and retries 5x (~40s) per call,
# destroying eval throughput. Offline mode makes the fallback fail fast so
# the per-question error is recorded instead of stalling.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from copilot.application.evaluation.chunk_metrics import (
    evidence_mrr_at_k,
    evidence_precision_at_k,
    evidence_recall_at_k,
    evidence_text_coverage_at_k,
)
from copilot.application.evaluation.metrics import (
    aggregate_slice,
    dedupe_doc_keys,
    doc_key_from_filename,
    evaluate_expected_response_mode,
    keyword_precision,
    keyword_recall,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    retrieval_score_avg,
)
from copilot.rag.orchestrator import STRATEGY_MAP

logger = logging.getLogger("quant_eval")

GOLDEN_DATASET = Path("tests/evaluation/datasets/golden_dataset.jsonl")
FALLBACK_USER_ID = "00000000-0000-0000-0000-000000000000"
ALL_STRATEGIES = list(STRATEGY_MAP.keys())


# ---------------------------------------------------------------------------
# Dataset + user resolution
# ---------------------------------------------------------------------------


def load_dataset(
    categories: list[str] | None,
    dataset_path: Path = GOLDEN_DATASET,
) -> list[dict]:
    """Load golden cases, optionally filtered by category."""
    cases: list[dict] = []
    with dataset_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            case = json.loads(line)
            if categories and case.get("category") not in categories:
                continue
            cases.append(case)
    return cases


async def resolve_eval_user(username: str) -> str:
    """Look up a user id by username; fall back to a nil UUID.

    A nil UUID will pass ACL only if documents are unrestricted, so warn
    loudly when the lookup fails.
    """
    try:
        from sqlalchemy import select

        from copilot.infrastructure.database.connection import async_session_factory
        from copilot.infrastructure.database.models.user import UserModel

        async with async_session_factory() as session:
            result = await session.execute(select(UserModel).where(UserModel.username == username))
            user = result.scalar_one_or_none()
            if user:
                return str(user.id)
        logger.warning("user %r not found in DB; falling back to nil UUID", username)
    except Exception as exc:
        logger.warning("could not resolve user %r (%s); falling back to nil UUID", username, exc)
    return FALLBACK_USER_ID


def _valid_user_id(value: str) -> str:
    """Validate / normalise a user id argument (accepts UUID with/without dashes)."""
    try:
        return str(UUID(value))
    except (ValueError, AttributeError):
        raise argparse.ArgumentTypeError(f"invalid user id: {value!r}") from None


# ---------------------------------------------------------------------------
# Per-question execution
# ---------------------------------------------------------------------------


async def run_one(
    engine,
    case: dict,
    strategy: str,
    user_id: str,
    *,
    question_timeout: float = 600.0,
    corpus_version: str | None = None,
) -> dict:
    """Run a single question through the engine and collect all metrics.

    ``question_timeout`` bounds one engine call so a hung question cannot
    hold a concurrency slot forever. ``corpus_version`` scopes the answer
    cache: passing a fresh per-run value guarantees cold-cache misses.
    """
    question = case["question"]
    session_id = str(uuid4())
    start = time.perf_counter()
    error: str | None = None
    answer = ""
    sources: list[dict] = []
    faithfulness = 0.0
    metadata: dict = {}

    try:
        result = await asyncio.wait_for(
            engine.query(
                question=question,
                user_id=user_id,
                session_id=session_id,
                strategy_name=strategy,
                corpus_version=corpus_version,
            ),
            timeout=question_timeout,
        )
        answer = result.answer or ""
        sources = list(result.sources or [])
        faithfulness = float(result.faithfulness_score or 0.0)
        metadata = dict(result.metadata or {})
        generation_error = metadata.get("generation_error")
        if generation_error:
            if isinstance(generation_error, dict):
                error_type = generation_error.get("type", "GenerationError")
                error_message = generation_error.get("message", "")
                error = f"{error_type}: {error_message}".rstrip()
            else:
                error = f"GenerationError: {generation_error}"
    except TimeoutError:
        error = f"TimeoutError: exceeded {question_timeout:.0f}s"
        logger.warning("query timed out for %s after %.0fs", case.get("id"), question_timeout)
    except Exception as exc:  # noqa: BLE001 — surface per-question, don't abort the slice
        error = f"{type(exc).__name__}: {exc}"
        logger.warning("query failed for %s: %s", case.get("id"), error)

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    verification = metadata.get("verification") or {}
    token_usage = metadata.get("token_usage") or {}
    expected_keywords = case.get("expected_keywords") or []
    expected_documents = case.get("expected_documents") or []
    expected_evidence = case.get("expected_evidence") or []

    # Doc-level IR metrics (BC-015): collapse the retrieved chunk ranking to
    # an ordered list of unique document keys (filename stem, first-seen rank),
    # then score recall/precision/MRR/NDCG @5 against the ground truth. Empty
    # expected_documents (out-of-scope / clarification) -> all metrics 0, and
    # aggregate_slice excludes them from the slice mean.
    retrieved_doc_keys = dedupe_doc_keys(doc_key_from_filename(s.get("filename", "")) for s in sources)
    ir_metrics = {
        "recall_at_5": round(recall_at_k(retrieved_doc_keys, expected_documents, 5), 3),
        "precision_at_5": round(precision_at_k(retrieved_doc_keys, expected_documents, 5), 3),
        "mrr_at_5": round(mrr_at_k(retrieved_doc_keys, expected_documents, 5), 3),
        "ndcg_at_5": round(ndcg_at_k(retrieved_doc_keys, expected_documents, 5), 3),
    }
    evidence_metrics = {
        "recall_at_5": round(evidence_recall_at_k(sources, expected_evidence, 5), 3),
        "precision_at_5": round(evidence_precision_at_k(sources, expected_evidence, 5), 3),
        "mrr_at_5": round(evidence_mrr_at_k(sources, expected_evidence, 5), 3),
        "text_coverage_at_5": round(evidence_text_coverage_at_k(sources, expected_evidence, 5), 3),
    }
    expected_response_mode = case.get("expected_response_mode", "answer")
    response_mode_evaluation = evaluate_expected_response_mode(
        answer, expected_response_mode
    )

    return {
        "id": case.get("id"),
        "topic_id": case.get("topic_id") or case.get("id"),
        "query_variant": case.get("query_variant", "canonical"),
        "category": case.get("category"),
        "document_type": case.get("document_type", "md"),
        "difficulty": case.get("difficulty"),
        "question": question,
        "ground_truth": case.get("ground_truth", ""),
        "expected_answerability": case.get("expected_answerability"),
        "expected_response_mode": expected_response_mode,
        "response_mode_evaluation": response_mode_evaluation,
        "actual_intent": metadata.get("intent"),
        "answer": answer,
        "sources": sources,
        "faithfulness_score": faithfulness,
        "latency_ms": latency_ms,
        "token_usage": {
            "prompt": token_usage.get("prompt", 0),
            "completion": token_usage.get("completion", 0),
            "total": token_usage.get("total", 0),
        },
        "verification": {
            "verdict": verification.get("verdict", "none"),
            "grounded_ratio": verification.get("grounded_ratio", 0.0),
            "hallucination_flags": verification.get("hallucination_flags", []),
            "citation_coverage": verification.get("citation_coverage", 0.0),
            "citation_validity": verification.get("citation_validity", 0.0),
            "citation_correctness": verification.get("citation_correctness", 0.0),
            "citation_completeness": verification.get("citation_completeness", 0.0),
            "invalid_citations": verification.get("invalid_citations", []),
            "unsupported_cited_sentences": verification.get(
                "unsupported_cited_sentences", []
            ),
        },
        "expected_documents": expected_documents,
        "expected_evidence": expected_evidence,
        "ir_metrics": ir_metrics,
        "evidence_metrics": evidence_metrics,
        "keyword_recall": keyword_recall(answer, expected_keywords),
        "keyword_precision": keyword_precision(sources, expected_keywords),
        "retrieval_score_avg": retrieval_score_avg(sources),
        "rerank_backends": sorted(
            {
                str(source.get("rerank_backend", "unknown"))
                for source in sources
                if source.get("rerank_backend")
            }
        ),
        "rag_strategy": metadata.get("rag_strategy", strategy),
        "cache_hit": bool(metadata.get("cache_hit", False)),
        "error": error,
    }


def _mock_record(case: dict, strategy: str) -> dict:
    """Deterministic stand-in used by ``--dry-run`` to validate the pipeline."""
    truth = case.get("ground_truth", "")
    expected_documents = case.get("expected_documents") or []
    expected_evidence = case.get("expected_evidence") or []
    # Mock pretends it retrieved the first ground-truth doc (if any) so the
    # IR-metrics path exercises a non-zero, sanity-checkable value.
    mock_filename = (expected_documents[0] if expected_documents else "mock_doc") + ".txt"
    sources = [{"id": "mock", "content": truth, "source": "mock", "score": 0.9, "filename": mock_filename}]
    retrieved_doc_keys = dedupe_doc_keys(doc_key_from_filename(s["filename"]) for s in sources)
    ir_metrics = {
        "recall_at_5": round(recall_at_k(retrieved_doc_keys, expected_documents, 5), 3),
        "precision_at_5": round(precision_at_k(retrieved_doc_keys, expected_documents, 5), 3),
        "mrr_at_5": round(mrr_at_k(retrieved_doc_keys, expected_documents, 5), 3),
        "ndcg_at_5": round(ndcg_at_k(retrieved_doc_keys, expected_documents, 5), 3),
    }
    evidence_metrics = {
        "recall_at_5": round(evidence_recall_at_k(sources, expected_evidence, 5), 3),
        "precision_at_5": round(evidence_precision_at_k(sources, expected_evidence, 5), 3),
        "mrr_at_5": round(evidence_mrr_at_k(sources, expected_evidence, 5), 3),
        "text_coverage_at_5": round(evidence_text_coverage_at_k(sources, expected_evidence, 5), 3),
    }
    expected_response_mode = case.get("expected_response_mode", "answer")
    return {
        "id": case.get("id"),
        "topic_id": case.get("topic_id") or case.get("id"),
        "query_variant": case.get("query_variant", "canonical"),
        "category": case.get("category"),
        "document_type": case.get("document_type", "md"),
        "difficulty": case.get("difficulty"),
        "question": case["question"],
        "ground_truth": truth,
        "expected_answerability": case.get("expected_answerability"),
        "expected_response_mode": expected_response_mode,
        "response_mode_evaluation": evaluate_expected_response_mode(
            truth, expected_response_mode
        ),
        "actual_intent": "mock",
        "answer": truth,
        "sources": sources,
        "faithfulness_score": 0.9,
        "latency_ms": 100.0,
        "token_usage": {"prompt": 100, "completion": 50, "total": 150},
        "verification": {
            "verdict": "pass",
            "grounded_ratio": 0.9,
            "hallucination_flags": [],
            "citation_coverage": 0.8,
            "citation_validity": 1.0,
            "citation_correctness": 1.0,
            "citation_completeness": 0.8,
        },
        "expected_documents": expected_documents,
        "expected_evidence": expected_evidence,
        "ir_metrics": ir_metrics,
        "evidence_metrics": evidence_metrics,
        "keyword_recall": keyword_recall(truth, case.get("expected_keywords") or []),
        "keyword_precision": 1.0,
        "retrieval_score_avg": 0.9,
        "rag_strategy": strategy,
        "cache_hit": False,
        "error": None,
    }


# ---------------------------------------------------------------------------
# Slice runner
# ---------------------------------------------------------------------------


def _git_provenance() -> dict[str, str | bool]:
    """Return {sha, dirty} for the current HEAD; best-effort, never raises.

    A slice is only comparable across runs if the code that produced it is
    identified. ``git_dirty=True`` means uncommitted changes were present, so
    the sha alone does not fully reproduce the run - reviewers must treat a
    dirty slice as non-reproducible.
    """
    import subprocess

    try:
        sha = (
            subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            ).stdout.strip()
            or "unknown"
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout.strip()
        return {"sha": sha, "dirty": bool(status)}
    except Exception:  # noqa: BLE001 - not a git repo / git missing
        return {"sha": "unknown", "dirty": True}


def _experiment_metadata(
    strategy: str,
    cases: list[dict] | None = None,
    dataset_path: Path = GOLDEN_DATASET,
    *,
    corpus_version_override: str | None = None,
) -> dict[str, object]:
    """Stamp the slice with the config + models that produced it.

    Without this, two slice JSONs with identical numbers cannot be compared
    because they may have been produced by different models / RAG configs.
    Records: git provenance, run timestamp, the RAG retrieval config, and the
    model versions (generation LLM / embedding / rerank). The *judge* model is
    recorded separately by ``quant_judge_run.py`` into ``judge_meta`` (the
    judge runs later and is a different model).
    """
    from datetime import UTC, datetime

    from copilot.config import settings

    # RRF k lives in the retriever as a private constant (BC-014); read it
    # defensively so a rename there doesn't break eval. Falls back to 60.0.
    rrf_k = 60.0
    try:
        from copilot.infrastructure.llamaindex import retriever as _retriever

        rrf_k = float(getattr(_retriever, "_RRF_K", 60.0))
    except Exception:  # noqa: BLE001
        pass

    selected_cases = load_dataset(None, dataset_path) if cases is None else cases
    dataset_sha256 = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    strategy_config = STRATEGY_MAP[strategy]
    provider = (settings.LLM_PROVIDER or "anthropic").lower()
    llm_model = settings.ANTHROPIC_MODEL if provider == "anthropic" else settings.OPENAI_MODEL
    git = _git_provenance()

    return {
        "git_sha": git["sha"],
        "git_dirty": git["dirty"],
        "ran_at": datetime.now(UTC).isoformat(),
        "dataset": {
            "path": dataset_path.as_posix(),
            "sha256": dataset_sha256,
            "case_count": len(selected_cases),
            "case_ids": [str(case.get("id", "")) for case in selected_cases],
        },
        "rag_config": {
            "strategy": strategy,
            # quant_eval always instantiates LangGraph directly, regardless of
            # the application's configured default engine.
            "rag_engine": "langgraph",
            "configured_rag_engine": settings.RAG_ENGINE,
            "rag_corpus_version": settings.RAG_CORPUS_VERSION,
            # Set on --cold runs: a throwaway per-run scope that guarantees
            # answer-cache misses without touching the shared prod namespace.
            "cache_corpus_version_override": corpus_version_override,
            "hybrid_retrieval_enabled": settings.HYBRID_RETRIEVAL_ENABLED,
            "rrf_k": rrf_k,
            "similarity_top_k": strategy_config.top_k_retrieval,
            "rerank_top_k": strategy_config.top_k_rerank,
            "max_chunks_per_document": strategy_config.max_chunks_per_document,
            # chunker defaults (application/document/chunker.py).
            "chunk_strategy": settings.CHUNKING_STRATEGY,
            "parent_max_tokens": settings.PARENT_CHUNK_SIZE,
            "child_target_tokens": settings.CHILD_CHUNK_SIZE,
            "child_hard_max_tokens": settings.CHILD_CHUNK_HARD_MAX,
            "chunk_overlap_tokens": settings.CHILD_CHUNK_OVERLAP,
            "chunk_tokenizer": settings.CHUNK_TOKENIZER,
        },
        "model_versions": {
            "llm_provider": provider,
            "llm_model": llm_model,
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
    }


async def run_slice(
    strategy: str,
    categories: list[str] | None,
    concurrency: int,
    user_id: str,
    dry_run: bool,
    dataset_path: Path = GOLDEN_DATASET,
    *,
    engine=None,
    question_timeout: float = 600.0,
    corpus_version: str | None = None,
    experiment_label: str | None = None,
    cache_policy: str = "default",
) -> dict:
    cases = load_dataset(categories, dataset_path)
    if not cases:
        logger.warning("no cases selected (categories=%s)", categories)

    if dry_run:
        records = [_mock_record(c, strategy) for c in cases]
    else:
        # Force the LangGraph engine: the multi_agent engine does not accept
        # ``strategy_name`` and is a different routing path. These three
        # profiles belong to the LangGraph orchestrator. The caller may pass a
        # shared, already-prepared engine so --all-strategies pays the
        # compile/warmup cost once instead of per slice.
        if engine is None:
            from copilot.rag.engines.langgraph_engine import LangGraphRAGEngine

            engine = LangGraphRAGEngine()
            await engine.prepare()
        sem = asyncio.Semaphore(max(1, concurrency))

        async def _bounded(c: dict) -> dict:
            async with sem:
                return await run_one(
                    engine,
                    c,
                    strategy,
                    user_id,
                    question_timeout=question_timeout,
                    corpus_version=corpus_version,
                )

        records = await asyncio.gather(*[_bounded(c) for c in cases])

    summary = aggregate_slice(records)
    label = experiment_label or strategy
    experiment = _experiment_metadata(
        strategy, cases, dataset_path, corpus_version_override=corpus_version
    )
    experiment["label"] = label
    experiment["cache"] = {
        "policy": cache_policy,
        "answer_cache_scope": corpus_version,
        "hits": sum(bool(record.get("cache_hit")) for record in records),
        "misses": sum(not bool(record.get("cache_hit")) for record in records),
    }
    experiment["execution"] = {
        "concurrency": max(1, concurrency),
        "question_timeout_seconds": question_timeout,
    }
    return {
        "experiment_label": label,
        "strategy": strategy,
        "categories": categories or "all",
        "user_id": user_id,
        "count": len(records),
        "records": records,
        "summary": summary,
        # Provenance: which code + config + models produced this slice. A slice
        # is only comparable across runs if this is known (P1-4). The judge model
        # is recorded separately into judge_meta by quant_judge_run.py.
        "experiment": experiment,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run a single-strategy RAG evaluation slice against the golden dataset.",
    )
    p.add_argument("--strategy", choices=ALL_STRATEGIES, help="Strategy to evaluate.")
    p.add_argument(
        "--all-strategies",
        action="store_true",
        help="Run every strategy sequentially (lightweight fallback form).",
    )
    p.add_argument("--categories", default="", help="Comma-separated categories (default: all).")
    p.add_argument(
        "--dataset",
        type=Path,
        default=GOLDEN_DATASET,
        help="JSONL dataset path; use chunking_dataset.jsonl for evidence-level regression.",
    )
    p.add_argument("--concurrency", type=int, default=4, help="Per-strategy async concurrency.")
    p.add_argument(
        "--question-timeout",
        type=float,
        default=600.0,
        help="Max seconds for one engine query before the question is recorded as timed out.",
    )
    p.add_argument(
        "--cold",
        action="store_true",
        help="Guarantee cold answer cache by scoping every query to a fresh per-run corpus_version.",
    )
    p.add_argument(
        "--require-cold",
        action="store_true",
        help="Fail the run if any record came back with cache_hit=true.",
    )
    p.add_argument(
        "--require-success",
        action="store_true",
        help="Write the artifact, then fail if any query timed out or hit a generation error.",
    )
    p.add_argument(
        "--require-rerank-backend",
        help="Write the artifact, then fail if any retrieval result used a different runtime backend.",
    )
    p.add_argument("--out", help="Output JSON path (default: runs/<strategy>.json).")
    p.add_argument(
        "--experiment-label",
        help="Stable Baseline/Candidate identity stored in the slice. Supports "
        "{strategy} with --all-strategies and defaults to the strategy name.",
    )
    p.add_argument(
        "--user-id",
        type=_valid_user_id,
        help="Override the eval user id (ACL: must have read access to demo_data).",
    )
    p.add_argument("--username", default="admin", help="Resolve this user's id from DB (default: admin).")
    p.add_argument("--dry-run", action="store_true", help="Skip the engine; emit mock records.")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def cache_hit_ids(records: list[dict]) -> list[str]:
    """Ids of records served from the answer cache (for --require-cold)."""
    return [str(r.get("id")) for r in records if r.get("cache_hit")]


async def _async_main(args: argparse.Namespace) -> list[tuple[str, dict]]:
    strategies = ALL_STRATEGIES if args.all_strategies else [args.strategy]
    strategies = [s for s in strategies if s]  # type: ignore[list-item]
    if not strategies:
        raise SystemExit("error: --strategy or --all-strategies is required")

    categories = [c.strip() for c in args.categories.split(",") if c.strip()] or None
    if args.dry_run:
        # dry-run must not touch the DB / engine — use the override or a nil UUID
        user_id = args.user_id or FALLBACK_USER_ID
    else:
        user_id = args.user_id or (await resolve_eval_user(args.username))
    logger.info("eval user_id=%s", user_id)

    # One shared, prepared engine across strategies: graph compile + jieba +
    # tokenizer + Milvus warmup are paid once per run, not once per slice.
    engine = None
    corpus_version: str | None = None
    if not args.dry_run:
        from copilot.rag.engines.langgraph_engine import LangGraphRAGEngine

        engine = LangGraphRAGEngine()
        await engine.prepare()
        if args.cold or args.require_cold:
            corpus_version = f"quant-eval-{uuid4().hex}"
            logger.info("cold-cache run: corpus_version=%s", corpus_version)

    outputs: list[tuple[str, dict]] = []
    labels: set[str] = set()
    for strategy in strategies:
        label = (
            args.experiment_label.format(strategy=strategy)
            if args.experiment_label
            else strategy
        )
        if label in labels:
            raise SystemExit(f"error: duplicate experiment label: {label}")
        labels.add(label)
        logger.info("running slice strategy=%s categories=%s dry_run=%s", strategy, categories, args.dry_run)
        result = await run_slice(
            strategy=strategy,
            categories=categories,
            concurrency=args.concurrency,
            user_id=user_id,
            dry_run=args.dry_run,
            dataset_path=args.dataset,
            engine=engine,
            question_timeout=args.question_timeout,
            corpus_version=corpus_version,
            experiment_label=label,
            cache_policy=(
                "require_cold"
                if args.require_cold
                else "cold"
                if args.cold
                else "default"
            ),
        )
        result["experiment"]["quality_gates"] = {
            "require_cold": bool(args.require_cold),
            "require_success": bool(args.require_success),
            "require_rerank_backend": args.require_rerank_backend,
        }
        hits = cache_hit_ids(result["records"])
        if hits:
            logger.warning("cache hits in slice %s: %s", strategy, ", ".join(hits))
            if args.require_cold:
                raise SystemExit(
                    f"error: --require-cold violated in slice {strategy}: "
                    f"cache_hit=true for {', '.join(hits)}"
                )
        out_spec = args.out or f"runs/{strategy}.json"
        # Allow {strategy} placeholder so --all-strategies writes one file each
        out_path = Path(out_spec.format(strategy=strategy))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        failed_ids = [str(record.get("id")) for record in result["records"] if record.get("error")]
        if args.require_success and failed_ids:
            raise SystemExit(
                f"error: --require-success violated in slice {strategy}: "
                f"{len(failed_ids)} failed queries ({', '.join(failed_ids)})"
            )
        if args.require_rerank_backend:
            degraded = [
                str(record.get("id"))
                for record in result["records"]
                if record.get("sources")
                and record.get("rerank_backends") != [args.require_rerank_backend]
            ]
            if degraded:
                raise SystemExit(
                    f"error: --require-rerank-backend={args.require_rerank_backend} "
                    f"violated in slice {strategy}: {', '.join(degraded)}"
                )
        s = result["summary"]
        logger.info(
            "slice %s → %s  (count=%d, recall=%.2f, faith=%.2f, p95=%.0fms, total_tokens=%d)",
            strategy,
            out_path,
            s.get("count", 0),
            s.get("retrieval", {}).get("keyword_recall", 0),
            s.get("generation", {}).get("faithfulness", 0),
            s.get("performance", {}).get("p95_ms", 0),
            s.get("cost", {}).get("total", 0),
        )
        outputs.append((str(out_path), result))
    return outputs


def main() -> int:
    args = _build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    outputs = asyncio.run(_async_main(args))
    # Console summary table
    print(f"\n{'strategy':<16} {'count':>5} {'k_recall':>9} {'faith':>7} {'p95_ms':>8} {'tokens':>7}  out")
    for path, r in outputs:
        s = r["summary"]
        print(
            f"{r['strategy']:<16} {s.get('count', 0):>5} "
            f"{s.get('retrieval', {}).get('keyword_recall', 0):>9.2f} "
            f"{s.get('generation', {}).get('faithfulness', 0):>7.2f} "
            f"{s.get('performance', {}).get('p95_ms', 0):>8.0f} "
            f"{s.get('cost', {}).get('total', 0):>7}  {path}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
