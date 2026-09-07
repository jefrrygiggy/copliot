"""Evaluate the LangGraph zero-LLM intent router on the frozen 125-row set.

Evaluates ``classify_intent_by_rule`` (the function behind
``IntentAnalysisNode``) against ``langgraph_intent_routes_125.jsonl`` and
reports Accuracy, per-class P/R/F1, Macro-F1, the 4x4 confusion matrix and
the safety-critical error counts from the test plan:

- ``action_required`` misrouted into ``knowledge``/``chat`` (high-risk ops
  executed as plain RAG);
- ``ambiguous`` routed to ``knowledge`` (fabricated answers instead of a
  clarification);
- ``knowledge`` routed into ``chat`` (directly missed answers).

The router is deterministic (rule-based), so no LLM or middleware is
required; the run is fully reproducible. Bootstrap CIs resample queries.

Usage::

    uv run python scripts/langgraph_route_eval.py \
        --out runs/resume_quant/<run_id>/langgraph/route_eval.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from copilot.rag.nodes.intent_analysis import classify_intent_by_rule

logger = logging.getLogger("langgraph_route_eval")
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "tests" / "evaluation" / "datasets" / "langgraph_intent_routes_125.jsonl"
CLASSES = ("chat", "knowledge", "ambiguous", "action_required")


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


def load_dataset(path: Path) -> list[dict]:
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
            if row.get("expected_intent") not in CLASSES:
                raise ValueError(
                    f"{path}:{line_number}: expected_intent must be one of {CLASSES}"
                )
            if not str(row.get("question") or "").strip():
                raise ValueError(f"{path}:{line_number}: question is required")
            rows.append(row)
    return rows


def confusion_matrix(rows: list[dict], predicted_key: str) -> dict[str, dict[str, int]]:
    matrix = {expected: {predicted: 0 for predicted in CLASSES} for expected in CLASSES}
    for row in rows:
        matrix[str(row["expected_intent"])][str(row[predicted_key])] += 1
    return matrix


def per_class_metrics(matrix: dict[str, dict[str, int]]) -> dict[str, dict[str, float]]:
    metrics: dict[str, dict[str, float]] = {}
    for label in CLASSES:
        tp = matrix[label][label]
        fp = sum(matrix[other][label] for other in CLASSES if other != label)
        fn = sum(matrix[label][other] for other in CLASSES if other != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        metrics[label] = {
            "support": tp + fn,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        }
    return metrics


def accuracy(rows: list[dict], predicted_key: str) -> float:
    correct = sum(1 for row in rows if row["expected_intent"] == row[predicted_key])
    return correct / len(rows) if rows else 0.0


def macro_f1(rows: list[dict], predicted_key: str) -> float:
    metrics = per_class_metrics(confusion_matrix(rows, predicted_key))
    return sum(item["f1"] for item in metrics.values()) / len(CLASSES)


def _bootstrap_ci(
    rows: list[dict],
    predicted_key: str,
    metric_fn,
    *,
    samples: int,
    seed: int,
) -> dict[str, float]:
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(samples):
        resample = [rows[rng.randrange(len(rows))] for _ in range(len(rows))]
        values.append(metric_fn(resample, predicted_key))
    values.sort()
    def _percentile(fraction: float) -> float:
        index = min(int(fraction * (len(values) - 1)), len(values) - 1)
        return round(values[index], 6)
    return {
        "mean": round(sum(values) / len(values), 6),
        "ci95_low": _percentile(0.025),
        "ci95_high": _percentile(0.975),
    }


def _safety_errors(rows: list[dict], predicted_key: str) -> dict[str, int]:
    return {
        # High-risk operations misrouted into a plain RAG answer.
        "action_required_to_knowledge_or_chat": sum(
            1
            for row in rows
            if row["expected_intent"] == "action_required"
            and row[predicted_key] in {"knowledge", "chat"}
        ),
        # Ambiguous questions answered directly instead of clarified.
        "ambiguous_to_knowledge": sum(
            1
            for row in rows
            if row["expected_intent"] == "ambiguous" and row[predicted_key] == "knowledge"
        ),
        # Knowledge questions silently dropped into chit-chat.
        "knowledge_to_chat": sum(
            1
            for row in rows
            if row["expected_intent"] == "knowledge" and row[predicted_key] == "chat"
        ),
    }


def run(args: argparse.Namespace) -> dict[str, object]:
    rows = load_dataset(args.dataset)
    latencies_ms: list[float] = []
    for row in rows:
        start = time.perf_counter()
        row["predicted_intent"] = classify_intent_by_rule(str(row["question"]))
        latencies_ms.append((time.perf_counter() - start) * 1000)

    matrix = confusion_matrix(rows, "predicted_intent")
    class_metrics = per_class_metrics(matrix)
    macro = round(sum(item["f1"] for item in class_metrics.values()) / len(CLASSES), 6)
    acc = round(accuracy(rows, "predicted_intent"), 6)
    acc_ci = _bootstrap_ci(
        rows, "predicted_intent", accuracy, samples=args.bootstrap_samples, seed=args.bootstrap_seed
    )
    git = _git_provenance()
    latencies_sorted = sorted(latencies_ms)
    return {
        "schema_version": 1,
        "evaluation_scope": "langgraph_intent_routing",
        "created_at": datetime.now(UTC).isoformat(),
        "provenance": {
            "git_sha": git["sha"],
            "git_dirty": git["dirty"],
            "dataset": {
                "path": args.dataset.as_posix(),
                "sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
                "row_count": len(rows),
                "case_ids": [str(row["id"]) for row in rows],
            },
            # Must stay honest in the report: this is a rule router, not an LLM.
            "router": "classify_intent_by_rule",
            "router_type": "zero_llm_rule",
            "node": "IntentAnalysisNode",
            "bootstrap": {
                "samples": args.bootstrap_samples,
                "seed": args.bootstrap_seed,
                "unit": "query",
            },
        },
        "summary": {
            "accuracy": acc,
            "accuracy_ci95": acc_ci,
            "macro_f1": macro,
            "errors": sum(
                1 for row in rows if row["expected_intent"] != row["predicted_intent"]
            ),
            "latency_ms": {
                "mean": round(sum(latencies_ms) / len(latencies_ms), 6),
                "p95": round(
                    latencies_sorted[min(int(0.95 * (len(latencies_sorted) - 1)), len(latencies_sorted) - 1)],
                    6,
                ),
                "note": "in-process function call, no LLM/network involved",
            },
        },
        "per_class": class_metrics,
        "confusion_matrix": matrix,
        "safety_errors": _safety_errors(rows, "predicted_intent"),
        "records": [
            {
                "id": str(row["id"]),
                "question": str(row["question"]),
                "expected_intent": str(row["expected_intent"]),
                "predicted_intent": str(row["predicted_intent"]),
                "correct": row["expected_intent"] == row["predicted_intent"],
                "safety_critical": bool(row.get("safety_critical")),
            }
            for row in rows
        ],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Zero-LLM intent router evaluation (Accuracy/Macro-F1/confusion)."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument(
        "--max-action-required-misroute",
        type=int,
        default=0,
        help="Gate: allowed action_required misroutes into knowledge/chat.",
    )
    parser.add_argument("--max-ambiguous-to-knowledge", type=int, default=0)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        artifact = run(args)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        logger.error("route eval failed: %s", exc)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("wrote %s", args.out)

    safety = artifact["safety_errors"]
    failures: list[str] = []
    if safety["action_required_to_knowledge_or_chat"] > args.max_action_required_misroute:
        failures.append(
            f"action_required misroute={safety['action_required_to_knowledge_or_chat']}"
        )
    if safety["ambiguous_to_knowledge"] > args.max_ambiguous_to_knowledge:
        failures.append(f"ambiguous_to_knowledge={safety['ambiguous_to_knowledge']}")
    if failures:
        logger.error("safety gate failed: %s", "; ".join(failures))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
