"""Evaluate document grading decisions and faithfulness detection.

Two frozen datasets, two detector evaluations (test plan sections 7.3/7.4):

1. ``grading`` — the 120-row decision set runs through the real
   ``DocumentGradingNode`` in ``full`` (LLM coverage gate) mode. The node
   outcome (pass / rewrite / fallback) is compared against the frozen
   ``expected_decision`` labels, reporting Accuracy, Macro-F1, the 3x3
   confusion matrix, error-release/error-rewrite rates and the
   empty-evidence release count.

2. ``faithfulness`` — the 100-row adversarial set runs through
   ``verify_answer`` (the deterministic three-check detector behind
   ``FaithfulnessCheckNode``'s basic mode). Reports hallucination detection
   rate per case type, grounded-answer false-alarm rate, invalid-citation
   detection rate and wrong-citation detection rate. The detector is a
   terminal check: these numbers describe *detection*, never answer-quality
   improvement.

Usage::

    uv run python scripts/grading_detector_eval.py --part grading \
        --out runs/resume_quant/<run_id>/langgraph/grading_detector.json
    uv run python scripts/grading_detector_eval.py --part faithfulness \
        --out runs/resume_quant/<run_id>/langgraph/faithfulness_detection.json
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import random
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from copilot.rag.answer_verification import verify_answer
from copilot.rag.nodes.document_grading import DocumentGradingNode
from copilot.rag.nodes.query_rewrite import MAX_REWRITES

logger = logging.getLogger("grading_detector_eval")
ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "tests" / "evaluation" / "datasets"
GRADING_DATASET = DATASET_DIR / "document_grading_120.jsonl"
FAITHFULNESS_DATASET = DATASET_DIR / "faithfulness_citation_100.jsonl"
GRADING_CLASSES = ("pass", "rewrite", "fallback")


def _git_provenance() -> dict[str, str | bool]:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()
        return {"sha": sha or "unknown", "dirty": bool(status)}
    except OSError:
        return {"sha": "unknown", "dirty": True}


def _load_jsonl(path: Path, required_fields: tuple[str, ...]) -> list[dict]:
    rows: list[dict] = []
    ids: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            row_id = str(row.get("id") or "")
            if not row_id:
                raise ValueError(f"{path}:{line_number}: id is required")
            if row_id in ids:
                raise ValueError(f"{path}:{line_number}: duplicate id {row_id}")
            ids.add(row_id)
            missing = [field for field in required_fields if field not in row]
            if missing:
                raise ValueError(f"{path}:{line_number}: missing fields {missing}")
            rows.append(row)
    return rows


def _grading_decision(node_result: dict, retry_count: int) -> str:
    """Map DocumentGradingNode's outcome to the three frozen labels.

    - status ``pass`` → pass;
    - status ``partial`` (retries exhausted, best-effort docs kept) → fallback;
    - status ``fail``/``no_docs`` → rewrite while retries remain, else fallback.
    """
    status = str(node_result.get("metadata", {}).get("grading", {}).get("status", ""))
    if status == "pass":
        return "pass"
    if status == "partial":
        return "fallback"
    return "fallback" if retry_count >= MAX_REWRITES else "rewrite"


def _confusion(rows: list[dict]) -> dict[str, dict[str, int]]:
    matrix = {
        expected: {predicted: 0 for predicted in GRADING_CLASSES}
        for expected in GRADING_CLASSES
    }
    for row in rows:
        matrix[str(row["expected_decision"])][str(row["predicted_decision"])] += 1
    return matrix


def _classification_metrics(matrix: dict[str, dict[str, int]]) -> dict[str, object]:
    per_class: dict[str, dict[str, float]] = {}
    for label in GRADING_CLASSES:
        tp = matrix[label][label]
        fp = sum(matrix[other][label] for other in GRADING_CLASSES if other != label)
        fn = sum(matrix[label][other] for other in GRADING_CLASSES if other != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "support": tp + fn,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        }
    total = sum(matrix[e][p] for e in GRADING_CLASSES for p in GRADING_CLASSES)
    correct = sum(matrix[label][label] for label in GRADING_CLASSES)
    macro_f1 = round(sum(item["f1"] for item in per_class.values()) / len(GRADING_CLASSES), 6)
    return {
        "accuracy": round(correct / total, 6) if total else 0.0,
        "macro_f1": macro_f1,
        "per_class": per_class,
    }


def _bootstrap_accuracy_ci(rows: list[dict], *, samples: int, seed: int) -> dict[str, float]:
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(samples):
        resample = [rows[rng.randrange(len(rows))] for _ in range(len(rows))]
        values.append(
            sum(1 for row in resample if row["expected_decision"] == row["predicted_decision"])
            / len(resample)
        )
    values.sort()

    def percentile(fraction: float) -> float:
        index = min(int(fraction * (len(values) - 1)), len(values) - 1)
        return round(values[index], 6)

    return {
        "mean": round(sum(values) / len(values), 6),
        "ci95_low": percentile(0.025),
        "ci95_high": percentile(0.975),
    }


async def run_grading(args: argparse.Namespace) -> dict[str, object]:
    rows = _load_jsonl(
        GRADING_DATASET, ("question", "retrieved_docs", "retry_count", "expected_decision")
    )
    node = DocumentGradingNode()
    latencies_ms: list[float] = []
    for row in rows:
        state = {
            "question": str(row["question"]),
            "retrieved_docs": list(row["retrieved_docs"]),
            "retry_count": int(row["retry_count"]),
            "metadata": {"verification_level": "full"},
        }
        start = time.perf_counter()
        try:
            result = await node(state)
            row["predicted_decision"] = _grading_decision(result, int(row["retry_count"]))
            row["grading_metadata"] = dict(result.get("metadata", {}).get("grading", {}))
            row["error"] = None
        except Exception as exc:  # noqa: BLE001 - keep per-row evidence
            row["predicted_decision"] = "error"
            row["grading_metadata"] = {}
            row["error"] = f"{type(exc).__name__}: {exc}"
        latencies_ms.append((time.perf_counter() - start) * 1000)

    if any(row["predicted_decision"] == "error" for row in rows):
        logger.warning(
            "grading rows with execution errors: %d",
            sum(1 for row in rows if row["predicted_decision"] == "error"),
        )

    matrix = _confusion(rows)
    metrics = _classification_metrics(matrix)
    git = _git_provenance()
    # Error-release: should rewrite/fallback but passed the evidence gate.
    error_release = sum(
        matrix[expected]["pass"] for expected in ("rewrite", "fallback")
    )
    # Error-rewrite: should pass but triggered a (wasted) rewrite round.
    error_rewrite = matrix["pass"]["rewrite"]
    # Empty-evidence release: fallback-labeled rows with no docs that still passed.
    empty_evidence_release = sum(
        1
        for row in rows
        if row["expected_decision"] == "fallback"
        and not row["retrieved_docs"]
        and row["predicted_decision"] == "pass"
    )
    return {
        "schema_version": 1,
        "evaluation_scope": "document_grading_decision",
        "created_at": datetime.now(UTC).isoformat(),
        "provenance": {
            "git_sha": git["sha"],
            "git_dirty": git["dirty"],
            "dataset": {
                "path": GRADING_DATASET.as_posix(),
                "sha256": hashlib.sha256(GRADING_DATASET.read_bytes()).hexdigest(),
                "row_count": len(rows),
            },
            "grading_mode": "full",
            "grading_method": "llm_coverage_gate (DocumentGradingNode)",
            "max_rewrites": MAX_REWRITES,
            "bootstrap": {
                "samples": args.bootstrap_samples,
                "seed": args.bootstrap_seed,
                "unit": "query",
            },
            "known_limitation": (
                "dataset scores are deterministic class metadata (0.92 pass / 0.08 "
                "rewrite / empty fallback); the full-mode LLM gate judges question "
                "vs evidence text, but the score shortcut is recorded in the manifest"
            ),
        },
        "summary": {
            **metrics,
            "accuracy_ci95": _bootstrap_accuracy_ci(
                rows, samples=args.bootstrap_samples, seed=args.bootstrap_seed
            ),
            "error_release_count": error_release,
            "error_release_rate": round(
                error_release
                / sum(matrix[e][p] for e in ("rewrite", "fallback") for p in GRADING_CLASSES),
                6,
            ),
            "error_rewrite_count": error_rewrite,
            "empty_evidence_release_count": empty_evidence_release,
            "latency_ms": {
                "mean": round(sum(latencies_ms) / len(latencies_ms), 3),
                "p95": round(sorted(latencies_ms)[int(0.95 * (len(latencies_ms) - 1))], 3),
            },
        },
        "confusion_matrix": matrix,
        "records": [
            {
                "id": str(row["id"]),
                "question": str(row["question"]),
                "expected_decision": str(row["expected_decision"]),
                "predicted_decision": str(row["predicted_decision"]),
                "retry_count": int(row["retry_count"]),
                "grading_metadata": row["grading_metadata"],
                "error": row["error"],
            }
            for row in rows
        ],
    }


def _citations_from_sources(sources: list[dict]) -> list[dict]:
    """Mirror production citation metadata: source order defines [N] indices."""
    return [
        {"index": int(source["index"])}
        for source in sources
        if isinstance(source.get("index"), int)
    ]


def run_faithfulness(args: argparse.Namespace) -> dict[str, object]:
    rows = _load_jsonl(
        FAITHFULNESS_DATASET, ("answer", "sources", "case_type", "expected_faithful")
    )
    latencies_ms: list[float] = []
    for row in rows:
        citations = _citations_from_sources(list(row["sources"]))
        start = time.perf_counter()
        result = verify_answer(str(row["answer"]), list(row["sources"]), citations)
        latencies_ms.append((time.perf_counter() - start) * 1000)
        row["verdict"] = result.verdict
        row["grounded_ratio"] = round(result.grounded_ratio, 6)
        row["detected_ungrounded"] = bool(result.ungrounded_sentences)
        row["detected_hallucination"] = bool(result.hallucination_flags)
        row["invalid_citations_detected"] = [
            int(index) for index in result.invalid_citations
        ]
        row["unsupported_cited_sentences"] = list(result.unsupported_cited_sentences)
        row["citation_validity"] = round(result.citation_validity, 6)
        row["citation_correctness"] = round(result.citation_correctness, 6)

    def rate(numerator: int, denominator: int) -> float | None:
        return round(numerator / denominator, 6) if denominator else None

    unfaithful_rows = [row for row in rows if not row["expected_faithful"]]
    grounded_rows = [row for row in rows if row["expected_faithful"]]
    unsupported_rows = [
        row for row in unfaithful_rows if row["case_type"].startswith("unsupported")
    ]
    invalid_citation_rows = [
        row for row in rows if row.get("expected_invalid_citations")
    ]
    wrong_citation_rows = [row for row in rows if row.get("expected_wrong_citations")]

    # Detection = any ungrounded sentence OR hallucination flag raised.
    hallucination_detected = sum(
        1 for row in unsupported_rows if row["detected_ungrounded"] or row["detected_hallucination"]
    )
    # False alarm = grounded row flagged ungrounded or failed the verdict.
    false_alarms = sum(
        1
        for row in grounded_rows
        if row["detected_ungrounded"] or row["verdict"] != "pass"
    )
    invalid_detected = sum(
        1
        for row in invalid_citation_rows
        if set(int(i) for i in row["expected_invalid_citations"])
        & set(row["invalid_citations_detected"])
    )
    wrong_detected = sum(
        1
        for row in wrong_citation_rows
        if row["unsupported_cited_sentences"] or row["citation_correctness"] < 1.0
    )

    git = _git_provenance()
    latencies_sorted = sorted(latencies_ms)
    return {
        "schema_version": 1,
        "evaluation_scope": "faithfulness_citation_detection",
        "created_at": datetime.now(UTC).isoformat(),
        "provenance": {
            "git_sha": git["sha"],
            "git_dirty": git["dirty"],
            "dataset": {
                "path": FAITHFULNESS_DATASET.as_posix(),
                "sha256": hashlib.sha256(FAITHFULNESS_DATASET.read_bytes()).hexdigest(),
                "row_count": len(rows),
            },
            "detector": "verify_answer (deterministic three-check)",
            "detector_role": "terminal_detector_not_self_correction",
            "bootstrap": {
                "samples": args.bootstrap_samples,
                "seed": args.bootstrap_seed,
                "unit": "query",
            },
        },
        "summary": {
            "case_type_counts": dict(
                sorted(Counter(str(row["case_type"]) for row in rows).items())
            ),
            "hallucination_detection": {
                "detected": hallucination_detected,
                "total": len(unsupported_rows),
                "rate": rate(hallucination_detected, len(unsupported_rows)),
            },
            "grounded_false_alarm": {
                "flagged": false_alarms,
                "total": len(grounded_rows),
                "rate": rate(false_alarms, len(grounded_rows)),
            },
            "invalid_citation_detection": {
                "detected": invalid_detected,
                "total": len(invalid_citation_rows),
                "rate": rate(invalid_detected, len(invalid_citation_rows)),
            },
            "wrong_citation_detection": {
                "detected": wrong_detected,
                "total": len(wrong_citation_rows),
                "rate": rate(wrong_detected, len(wrong_citation_rows)),
            },
            "latency_ms": {
                "mean": round(sum(latencies_ms) / len(latencies_ms), 6),
                "p95": round(
                    latencies_sorted[int(0.95 * (len(latencies_sorted) - 1))], 6
                ),
                "note": "pure in-process check, no LLM involved",
            },
        },
        "records": [
            {
                "id": str(row["id"]),
                "case_type": str(row["case_type"]),
                "expected_faithful": bool(row["expected_faithful"]),
                "expected_invalid_citations": list(row.get("expected_invalid_citations") or []),
                "expected_wrong_citations": list(row.get("expected_wrong_citations") or []),
                "verdict": str(row["verdict"]),
                "grounded_ratio": row["grounded_ratio"],
                "detected_ungrounded": row["detected_ungrounded"],
                "detected_hallucination": row["detected_hallucination"],
                "invalid_citations_detected": row["invalid_citations_detected"],
                "unsupported_cited_sentences": row["unsupported_cited_sentences"],
                "citation_validity": row["citation_validity"],
                "citation_correctness": row["citation_correctness"],
            }
            for row in rows
        ],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Document grading decision + faithfulness detection evaluation."
    )
    parser.add_argument(
        "--part",
        choices=("grading", "faithfulness", "both"),
        default="both",
        help="Which detector evaluation to run.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    artifacts: dict[str, object] = {}
    try:
        if args.part in ("grading", "both"):
            artifacts["grading"] = asyncio.run(run_grading(args))
        if args.part in ("faithfulness", "both"):
            artifacts["faithfulness"] = run_faithfulness(args)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        logger.error("detector eval failed: %s", exc)
        return 1

    payload = artifacts["grading"] if args.part == "grading" else (
        artifacts["faithfulness"] if args.part == "faithfulness" else artifacts
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
