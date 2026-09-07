"""Aggregate quant-eval slice JSONs into a Markdown/CSV/JSON report bundle.

Reads one or more ``quant_eval.py`` slice files (each = one strategy's run
over the golden dataset) and produces:

* ``report.md`` — Baseline/Candidate paired comparison, threshold gate, per-category
  breakdown, performance/cost table, verification-layer distribution,
  and a short auto-generated conclusion.
* ``summary.csv`` — one row per (strategy, category) with the key metrics,
  for spreadsheet pivoting.
* ``comparison.json`` — machine-readable provenance, comparability checks,
  per-query paired deltas and bootstrap confidence intervals.

Usage::

    uv run python scripts/quant_report.py \
        --inputs runs/20260707/baseline.json runs/20260707/candidate.json \
        --pair baseline candidate \
        --out runs/20260707/report.md \
        --csv runs/20260707/summary.csv \
        --comparison-json runs/20260707/comparison.json --strict-pair

To refresh a report after a metrics change (without re-running the eval)::

    uv run python scripts/quant_report.py \
        --inputs "runs/20260707/*.json" \
        --out runs/20260707/report.md --reaggregate
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

from copilot.application.evaluation.chunk_metrics import (
    evidence_mrr_at_k,
    evidence_precision_at_k,
    evidence_recall_at_k,
    evidence_text_coverage_at_k,
)
from copilot.application.evaluation.metrics import (
    aggregate_slice,
    cluster_paired_bootstrap,
    dedupe_doc_keys,
    doc_key_from_filename,
    gate,
    keyword_precision,
    keyword_recall,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap,
    precision_at_k,
    recall_at_k,
)

logger = logging.getLogger("quant_report")

# Metrics shown in the comparison matrix, in display order.
#
# ``retrieval_score_avg`` is the mean of the top-5 raw retrieval scores - a
# *diagnostic* number with a backend-dependent scale (NOT a precision), so it
# is deliberately left ungated (gate -> "N/A").
# ``context_precision`` is the LLM-judge verdict on chunk relevance (0-1), the
# genuine precision metric; it sits in the generation block and IS gated.
MATRIX_METRICS: list[tuple[str, str]] = [
    ("keyword_recall", "检索召回"),
    ("keyword_precision", "关键词精度"),
    ("retrieval_score_avg", "检索得分均值"),
    ("faithfulness", "忠实度"),
    ("answer_relevancy", "答案相关"),
    ("completeness", "完整性"),
    ("context_precision", "上下文精度"),
    ("answer_correctness", "答案正确"),
    ("correct_refusal_rate", "正确拒答率"),
    ("grounded_ratio", "接地比例"),
    ("citation_coverage", "引用覆盖"),
    ("citation_validity", "引用有效"),
    ("citation_correctness", "引用正确"),
    ("citation_completeness", "引用完整"),
]


# Metric → (section, key) path inside the slice summary dict.
def _lookup(summary: dict, metric: str) -> float:
    """Pull a metric value out of a slice summary by name."""
    if metric in ("keyword_recall", "keyword_precision", "retrieval_score_avg"):
        ret = summary.get("retrieval", {})
        # Legacy slices stored the raw-score mean under "context_precision"
        # before the rename; fall back so old slices still render correctly.
        if metric == "retrieval_score_avg":
            return float(ret.get("retrieval_score_avg", ret.get("context_precision", 0.0)) or 0.0)
        return float(ret.get(metric, 0.0) or 0.0)
    if metric in (
        "faithfulness",
        "answer_relevancy",
        "completeness",
        "context_precision",
        "answer_correctness",
    ):
        return float(summary.get("generation", {}).get(metric, 0.0) or 0.0)
    if metric == "correct_refusal_rate":
        return float(summary.get("control_flow", {}).get(metric, 0.0) or 0.0)
    if metric == "grounded_ratio":
        return float(summary.get("verification", {}).get("avg_grounded_ratio", 0.0) or 0.0)
    if metric == "citation_coverage":
        return float(summary.get("verification", {}).get("avg_citation_coverage", 0.0) or 0.0)
    if metric in ("citation_validity", "citation_correctness", "citation_completeness"):
        return float(
            summary.get("verification", {}).get(f"avg_{metric}", 0.0) or 0.0
        )
    return 0.0


# Document-level IR metrics (standard retrieval-quality metrics, BC-015).
# ``key`` is the field name inside the slice summary's ``retrieval_ir`` block.
IR_MATRIX_METRICS: list[tuple[str, str]] = [
    ("recall@5", "召回率"),
    ("mrr@5", "MRR"),
    ("ndcg@5", "NDCG"),
    ("precision@5", "精度"),
]

EVIDENCE_MATRIX_METRICS: list[tuple[str, str]] = [
    ("evidence_recall@5", "证据召回率"),
    ("evidence_mrr@5", "证据MRR"),
    ("evidence_precision@5", "证据精度"),
    ("evidence_text_coverage@5", "证据文本覆盖率"),
]

# Metrics compared in the paired Baseline-vs-Candidate bootstrap section, in
# display order. ``_record_metric`` returns None for questions where the
# metric is undefined (no ground truth) or unavailable (judge failure), and
# paired_bootstrap drops those pairs.
PAIRED_METRICS: list[tuple[str, str, str]] = [
    ("recall@5", "文档召回", "higher"),
    ("precision@5", "文档精度", "higher"),
    ("mrr@5", "MRR", "higher"),
    ("ndcg@5", "NDCG", "higher"),
    ("evidence_recall@5", "证据召回", "higher"),
    ("evidence_precision@5", "证据精度", "higher"),
    ("evidence_mrr@5", "证据MRR", "higher"),
    ("evidence_text_coverage@5", "证据文本覆盖", "higher"),
    ("keyword_recall", "关键词召回", "higher"),
    ("faithfulness", "忠实度", "higher"),
    ("answer_relevancy", "答案相关", "higher"),
    ("completeness", "完整性", "higher"),
    ("context_precision", "上下文精度", "higher"),
    ("answer_correctness", "答案正确", "higher"),
    ("correct_refusal_rate", "正确拒答", "higher"),
    ("grounded_ratio", "接地比例", "higher"),
    ("citation_coverage", "引用覆盖", "higher"),
    ("citation_validity", "引用有效", "higher"),
    ("citation_correctness", "引用正确", "higher"),
    ("citation_completeness", "引用完整", "higher"),
    ("latency_ms", "端到端延迟(ms)", "lower"),
    ("tokens", "Token/题", "lower"),
    ("error", "错误率", "lower"),
]


def _slice_label(slice_data: dict) -> str:
    """Human/machine-stable identity; old slices fall back to strategy."""

    return str(slice_data.get("experiment_label") or slice_data.get("strategy") or "?")


def _record_metric(record: dict, metric: str) -> float | None:
    """Per-question metric value for paired comparison; None = not applicable."""
    if metric == "latency_ms":
        if record.get("cache_hit"):
            return None
        return float(record.get("latency_ms", 0.0) or 0.0)
    if metric == "tokens":
        if record.get("cache_hit"):
            return None
        usage = record.get("token_usage") or {}
        total = usage.get("total")
        if total is None:
            total = int(usage.get("prompt", 0) or 0) + int(usage.get("completion", 0) or 0)
        return float(total or 0.0)
    if metric == "error":
        return 1.0 if record.get("error") else 0.0
    if metric == "keyword_recall":
        return float(record.get("keyword_recall", 0.0) or 0.0)
    if metric in ("recall@5", "precision@5", "mrr@5", "ndcg@5"):
        if not record.get("expected_documents"):
            return None
        key = metric.replace("@5", "_at_5")
        value = (record.get("ir_metrics") or {}).get(key)
        return None if value is None else float(value)
    if metric in (
        "evidence_recall@5",
        "evidence_precision@5",
        "evidence_mrr@5",
        "evidence_text_coverage@5",
    ):
        if not record.get("expected_evidence"):
            return None
        key = {
            "evidence_recall@5": "recall_at_5",
            "evidence_precision@5": "precision_at_5",
            "evidence_mrr@5": "mrr_at_5",
            "evidence_text_coverage@5": "text_coverage_at_5",
        }[metric]
        value = (record.get("evidence_metrics") or {}).get(key)
        return None if value is None else float(value)
    if metric in (
        "faithfulness",
        "answer_relevancy",
        "completeness",
        "context_precision",
        "answer_correctness",
    ):
        value = (record.get("judge") or {}).get(metric)
        return None if value is None else float(value)
    if metric == "correct_refusal_rate":
        response = record.get("response_mode_evaluation") or {}
        if response.get("expected_mode") != "refuse":
            return None
        return 1.0 if response.get("correct") is True else 0.0
    if metric in (
        "grounded_ratio",
        "citation_coverage",
        "citation_validity",
        "citation_correctness",
        "citation_completeness",
    ):
        value = (record.get("verification") or {}).get(metric)
        return None if value is None else float(value)
    return None


def _lookup_ir(summary: dict, key: str) -> float:
    """Pull a doc-level IR metric out of the ``retrieval_ir`` block."""
    return float(summary.get("retrieval_ir", {}).get(key, 0.0) or 0.0)


def _lookup_evidence(summary: dict, key: str) -> float:
    return float(summary.get("retrieval_evidence", {}).get(key, 0.0) or 0.0)


def _load_slices(inputs: list[str]) -> list[dict]:
    """Load all slice JSON files matching the --inputs globs/paths."""
    import glob

    paths: list[Path] = []
    for pattern in inputs:
        matches = glob.glob(pattern)
        if matches:
            paths.extend(Path(m) for m in matches)
        elif Path(pattern).exists():
            paths.append(Path(pattern))
        else:
            logger.warning("no files matched %s", pattern)

    slices: list[dict] = []
    for p in sorted(set(paths)):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            # Skip non-slice JSON (e.g. judged.json has no "records"/"strategy")
            if "records" not in data or "strategy" not in data:
                logger.debug("skipping non-slice file %s", p)
                continue
            data["_path"] = str(p)
            slices.append(data)
        except Exception as exc:  # noqa: BLE001
            logger.warning("could not read %s: %s", p, exc)
    return slices


def _refresh_golden_truth(slices: list[dict], dataset_path: Path) -> None:
    """Re-label existing retrieval results against the current qrels.

    This changes only expected-document labels and deterministic IR metrics;
    it never re-runs retrieval or generation.  It is therefore suitable for
    producing a fair pre/post comparison when qrels were corrected while the
    35 questions and their IDs stayed fixed.
    """
    truth_by_id: dict[str, dict] = {}
    with dataset_path.open(encoding="utf-8") as dataset:
        for line in dataset:
            if not line.strip():
                continue
            case = json.loads(line)
            truth_by_id[str(case["id"])] = case

    missing: list[str] = []
    for slice_data in slices:
        for record in slice_data.get("records", []):
            case_id = str(record.get("id", ""))
            if case_id not in truth_by_id:
                missing.append(case_id)
                continue
            case = truth_by_id[case_id]
            expected_documents = list(case.get("expected_documents") or [])
            expected_keywords = list(case.get("expected_keywords") or [])
            expected_evidence = list(case.get("expected_evidence") or [])
            sources = list(record.get("sources", []))
            retrieved_doc_keys = dedupe_doc_keys(
                doc_key_from_filename(source.get("filename", "")) for source in record.get("sources", [])
            )
            record["ground_truth"] = str(case.get("ground_truth", ""))
            record["topic_id"] = str(case.get("topic_id") or case_id)
            record["query_variant"] = str(case.get("query_variant") or "canonical")
            record["expected_keywords"] = expected_keywords
            record["expected_documents"] = expected_documents
            record["expected_evidence"] = expected_evidence
            record["keyword_recall"] = keyword_recall(
                str(record.get("answer", "")),
                expected_keywords,
            )
            record["keyword_precision"] = keyword_precision(
                list(record.get("sources", [])),
                expected_keywords,
            )
            record["ir_metrics"] = {
                "recall_at_5": round(recall_at_k(retrieved_doc_keys, expected_documents, 5), 3),
                "precision_at_5": round(precision_at_k(retrieved_doc_keys, expected_documents, 5), 3),
                "mrr_at_5": round(mrr_at_k(retrieved_doc_keys, expected_documents, 5), 3),
                "ndcg_at_5": round(ndcg_at_k(retrieved_doc_keys, expected_documents, 5), 3),
            }
            record["evidence_metrics"] = {
                "recall_at_5": round(evidence_recall_at_k(sources, expected_evidence, 5), 3),
                "precision_at_5": round(evidence_precision_at_k(sources, expected_evidence, 5), 3),
                "mrr_at_5": round(evidence_mrr_at_k(sources, expected_evidence, 5), 3),
                "text_coverage_at_5": round(evidence_text_coverage_at_k(sources, expected_evidence, 5), 3),
            }
        slice_data["truth_refresh"] = {
            "dataset": dataset_path.as_posix(),
            "case_count": len(truth_by_id),
        }
    if missing:
        missing_ids = ", ".join(sorted(set(missing)))
        raise ValueError(f"slice contains case IDs absent from golden dataset: {missing_ids}")


def _per_category_breakdown(slices: list[dict]) -> dict[str, dict[str, dict]]:
    """Group records by (experiment label, category) and re-aggregate.

    Returns ``{strategy: {category: slice_summary}}``.
    """
    out: dict[str, dict[str, dict]] = {}
    for s in slices:
        strategy = _slice_label(s)
        out.setdefault(strategy, {})
        by_cat: dict[str, list[dict]] = {}
        for r in s.get("records", []):
            by_cat.setdefault(r.get("category", "?"), []).append(r)
        for cat, recs in by_cat.items():
            out[strategy][cat] = aggregate_slice(recs)
    return out


def _per_document_type_breakdown(slices: list[dict]) -> dict[str, dict[str, dict]]:
    """Aggregate records by source format to expose heterogeneous-parser regressions."""
    out: dict[str, dict[str, dict]] = {}
    for slice_data in slices:
        strategy = _slice_label(slice_data)
        by_type: dict[str, list[dict]] = {}
        for record in slice_data.get("records", []):
            by_type.setdefault(str(record.get("document_type") or "unknown"), []).append(record)
        out[strategy] = {document_type: aggregate_slice(records) for document_type, records in by_type.items()}
    return out


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def _md_matrix(slices: list[dict]) -> str:
    if not slices:
        return "_无切片数据_\n"
    strategies = [_slice_label(s) for s in slices]
    header = "| 指标 | " + " | ".join(strategies) + " |"
    sep = "|---|" + "|".join("---" for _ in strategies) + "|"
    lines = [header, sep]
    for metric, label in MATRIX_METRICS:
        row = [f"{label} ({metric})"]
        for s in slices:
            if metric in {
                "faithfulness",
                "answer_relevancy",
                "completeness",
                "context_precision",
                "answer_correctness",
            } and (
                s.get("summary", {}).get("generation", {}).get("judged", 0) == 0
            ):
                row.append("- 未评审")
                continue
            if metric in {
                "citation_validity",
                "citation_correctness",
                "citation_completeness",
            } and not s.get("summary", {}).get("verification", {}).get(
                "citation_claim_metrics_measured", 0
            ):
                row.append("- 未测量")
                continue
            val = _lookup(s.get("summary", {}), metric)
            g = gate(metric, val)
            mark = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌", "N/A": "·"}.get(g, "")
            row.append(f"{val:.2f} {mark}".strip())
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def _md_ir_matrix(slices: list[dict]) -> str:
    """Doc-level standard IR metrics (Recall/MRR/NDCG/Precision @5).

    Only questions with non-empty ``expected_documents`` count toward the mean;
    out-of-scope questions (no ground truth) are excluded so they don't drag
    the IR scores toward zero.
    """
    if not slices:
        return "_无切片数据_\n"
    strategies = [_slice_label(s) for s in slices]
    header = "| 指标 | " + " | ".join(strategies) + " |"
    sep = "|---|" + "|".join("---" for _ in strategies) + "|"
    lines = [header, sep]
    for key, label in IR_MATRIX_METRICS:
        row = [f"{label}@5 ({key})"]
        for s in slices:
            val = _lookup_ir(s.get("summary", {}), key)
            row.append(f"{val:.3f}")
        lines.append("| " + " | ".join(row) + " |")
    # Footer: how many questions per slice carried ground-truth docs.
    gt_row = ["带真值题数"]
    for s in slices:
        n = s.get("summary", {}).get("retrieval_ir", {}).get("questions_with_gt", 0)
        gt_row.append(str(n))
    lines.append("| " + " | ".join(gt_row) + " |")
    return "\n".join(lines) + "\n"


def _md_evidence_matrix(slices: list[dict]) -> str:
    if not slices:
        return "_无切片数据_\n"
    strategies = [_slice_label(s) for s in slices]
    lines = [
        "| 指标 | " + " | ".join(strategies) + " |",
        "|---|" + "|".join("---" for _ in strategies) + "|",
    ]
    for key, label in EVIDENCE_MATRIX_METRICS:
        row = [f"{label} ({key})"]
        row.extend(f"{_lookup_evidence(s.get('summary', {}), key):.3f}" for s in slices)
        lines.append("| " + " | ".join(row) + " |")
    count_row = ["带证据真值题数"]
    count_row.extend(
        str(s.get("summary", {}).get("retrieval_evidence", {}).get("questions_with_evidence", 0)) for s in slices
    )
    lines.append("| " + " | ".join(count_row) + " |")
    return "\n".join(lines) + "\n"


def _md_performance(slices: list[dict]) -> str:
    lines = ["| 策略 | 题数 | p50(ms) | p95(ms) | max(ms) | tokens | tokens/题 |", "|---|---|---|---|---|---|---|"]
    for s in slices:
        perf = s.get("summary", {}).get("performance", {})
        cost = s.get("summary", {}).get("cost", {})
        n = perf.get("count", 0)
        lines.append(
            f"| {_slice_label(s)} | {n} | {perf.get('p50_ms', 0)} | "
            f"{perf.get('p95_ms', 0)} | {perf.get('max_ms', 0)} | "
            f"{cost.get('total', 0)} | {cost.get('per_query_avg', 0)} |"
        )
    return "\n".join(lines) + "\n"


def _md_verification(slices: list[dict]) -> str:
    lines = [
        "| 策略 | pass | warn | fail | none | pass_rate | 接地 | "
        "引用覆盖 | 引用有效 | 引用正确 | 引用完整 | 幻觉实体均 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in slices:
        v = s.get("summary", {}).get("verification", {})
        measured = bool(v.get("citation_claim_metrics_measured", 0))
        validity = f"{v.get('avg_citation_validity', 0):.2f}" if measured else "-"
        correctness = f"{v.get('avg_citation_correctness', 0):.2f}" if measured else "-"
        completeness = f"{v.get('avg_citation_completeness', 0):.2f}" if measured else "-"
        lines.append(
            f"| {_slice_label(s)} | {v.get('pass', 0)} | {v.get('warn', 0)} | "
            f"{v.get('fail', 0)} | {v.get('none', 0)} | {v.get('pass_rate', 0)} | "
            f"{v.get('avg_grounded_ratio', 0):.2f} | {v.get('avg_citation_coverage', 0):.2f} | "
            f"{validity} | {correctness} | {completeness} | "
            f"{v.get('avg_hallucination_flags', 0):.1f} |"
        )
    return "\n".join(lines) + "\n"


def _md_category_breakdown(breakdown: dict[str, dict[str, dict]]) -> str:
    if not breakdown:
        return "_无类别分解_\n"
    categories: list[str] = sorted({c for d in breakdown.values() for c in d})
    if not categories:
        return "_无类别数据_\n"
    header = "| 策略 | 指标 | " + " | ".join(categories) + " |"
    sep = "|---|---|" + "|".join("---" for _ in categories) + "|"
    lines = [header, sep]
    for strategy in sorted(breakdown):
        for metric, label in [
            ("keyword_recall", "召回"),
            ("faithfulness", "忠实"),
            ("completeness", "完整"),
        ]:
            row = [strategy, label]
            for cat in categories:
                summary = breakdown[strategy].get(cat, {})
                val = _lookup(summary, metric)
                row.append(f"{val:.2f}")
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def _md_document_type_breakdown(breakdown: dict[str, dict[str, dict]]) -> str:
    if not breakdown:
        return "_无文档类型数据_\n"
    lines = [
        "| 策略 | 类型 | 题数 | 文档 Recall@5 | 证据 Recall@5 | 证据 MRR@5 | 文本覆盖@5 | p95(ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for strategy in sorted(breakdown):
        for document_type in sorted(breakdown[strategy]):
            summary = breakdown[strategy][document_type]
            lines.append(
                f"| {strategy} | {document_type} | {summary.get('count', 0)} | "
                f"{_lookup_ir(summary, 'recall@5'):.3f} | "
                f"{_lookup_evidence(summary, 'evidence_recall@5'):.3f} | "
                f"{_lookup_evidence(summary, 'evidence_mrr@5'):.3f} | "
                f"{_lookup_evidence(summary, 'evidence_text_coverage@5'):.3f} | "
                f"{summary.get('performance', {}).get('p95_ms', 0)} |"
            )
    return "\n".join(lines) + "\n"


def _select_pair(
    slices: list[dict], pair: tuple[str, str] | None
) -> tuple[dict, dict] | None:
    if pair is None:
        return (slices[0], slices[1]) if len(slices) == 2 else None

    def _match(token: str) -> dict | None:
        exact = [
            item
            for item in slices
            if token in {_slice_label(item), str(item.get("strategy", ""))}
        ]
        if len(exact) == 1:
            return exact[0]
        path_matches = [item for item in slices if token in str(item.get("_path", ""))]
        return path_matches[0] if len(path_matches) == 1 else None

    selected = (_match(pair[0]), _match(pair[1]))
    if selected[0] is None or selected[1] is None or selected[0] is selected[1]:
        logger.warning("--pair tokens did not uniquely select two slices: %s", pair)
        return None
    return selected[0], selected[1]


def _records_by_id(slice_data: dict) -> tuple[dict[str, dict], list[str]]:
    records: dict[str, dict] = {}
    duplicates: list[str] = []
    for record in slice_data.get("records", []):
        case_id = str(record.get("id") or "")
        if not case_id:
            continue
        if case_id in records:
            duplicates.append(case_id)
        records[case_id] = record
    return records, duplicates


def build_paired_comparison(
    slices: list[dict],
    pair: tuple[str, str] | None = None,
    *,
    samples: int = 5000,
    seed: int = 42,
    bootstrap_unit: str = "auto",
) -> dict:
    """Build a machine-readable, provenance-checked paired comparison."""

    if bootstrap_unit not in {"auto", "query", "topic"}:
        raise ValueError("bootstrap_unit must be one of: auto, query, topic")

    selected = _select_pair(slices, pair)
    if selected is None:
        return {}
    baseline, candidate = selected
    baseline_records, baseline_duplicates = _records_by_id(baseline)
    candidate_records, candidate_duplicates = _records_by_id(candidate)
    baseline_ids = set(baseline_records)
    candidate_ids = set(candidate_records)
    common_ids = sorted(baseline_ids & candidate_ids)

    errors: list[str] = []
    warnings: list[str] = []
    if baseline_duplicates:
        errors.append(f"baseline contains duplicate case ids: {sorted(set(baseline_duplicates))}")
    if candidate_duplicates:
        errors.append(f"candidate contains duplicate case ids: {sorted(set(candidate_duplicates))}")
    if not common_ids:
        errors.append("baseline and candidate have no common case ids")
    if baseline_ids != candidate_ids:
        errors.append(
            "case id sets differ: "
            f"baseline_only={sorted(baseline_ids - candidate_ids)}, "
            f"candidate_only={sorted(candidate_ids - baseline_ids)}"
        )
    changed_questions = [
        case_id
        for case_id in common_ids
        if str(baseline_records[case_id].get("question", ""))
        != str(candidate_records[case_id].get("question", ""))
    ]
    if changed_questions:
        errors.append(f"question text differs for case ids: {changed_questions}")

    baseline_topics = {
        case_id: str(baseline_records[case_id].get("topic_id") or case_id)
        for case_id in common_ids
    }
    candidate_topics = {
        case_id: str(candidate_records[case_id].get("topic_id") or case_id)
        for case_id in common_ids
    }
    changed_topics = [
        case_id
        for case_id in common_ids
        if baseline_topics[case_id] != candidate_topics[case_id]
    ]
    if changed_topics:
        errors.append(f"topic_id differs for case ids: {changed_topics}")
    topic_ids = [baseline_topics[case_id] for case_id in common_ids]
    repeated_topics = len(set(topic_ids)) < len(topic_ids)
    effective_bootstrap_unit = (
        "topic" if bootstrap_unit == "topic" or (bootstrap_unit == "auto" and repeated_topics) else "query"
    )

    baseline_exp = baseline.get("experiment", {}) or {}
    candidate_exp = candidate.get("experiment", {}) or {}
    baseline_dataset = baseline_exp.get("dataset", {}) or {}
    candidate_dataset = candidate_exp.get("dataset", {}) or {}
    baseline_sha = baseline_dataset.get("sha256")
    candidate_sha = candidate_dataset.get("sha256")
    if baseline_sha and candidate_sha and baseline_sha != candidate_sha:
        errors.append("dataset sha256 differs between baseline and candidate")
    elif not baseline_sha or not candidate_sha:
        errors.append("dataset sha256 is missing from one or both slices")

    baseline_models = baseline_exp.get("model_versions", {}) or {}
    candidate_models = candidate_exp.get("model_versions", {}) or {}
    if baseline_models and candidate_models and baseline_models != candidate_models:
        warnings.append("generation/embedding/rerank model provenance differs")
    elif not baseline_models or not candidate_models:
        warnings.append("model provenance is missing from one or both slices")

    baseline_judge = baseline.get("judge_meta", {}) or {}
    candidate_judge = candidate.get("judge_meta", {}) or {}
    if baseline_judge and candidate_judge and baseline_judge != candidate_judge:
        warnings.append("judge provenance differs; generation deltas are not controlled")
    has_judge_scores = any(
        (record.get("judge") or {}).get("faithfulness") is not None
        for record in [*baseline_records.values(), *candidate_records.values()]
    )
    if has_judge_scores and (not baseline_judge or not candidate_judge):
        warnings.append("judge scores exist but judge provenance is missing from one or both slices")

    baseline_retrieval = baseline_exp.get("rag_config", {}) or {}
    candidate_retrieval = candidate_exp.get("rag_config", {}) or {}
    if not baseline_retrieval or not candidate_retrieval:
        warnings.append("retrieval/chunking parameter provenance is missing from one or both slices")

    baseline_cache = baseline_exp.get("cache", {}) or {}
    candidate_cache = candidate_exp.get("cache", {}) or {}
    baseline_cache_policy = baseline_cache.get("policy")
    candidate_cache_policy = candidate_cache.get("policy")
    if (
        baseline_cache_policy
        and candidate_cache_policy
        and baseline_cache_policy != candidate_cache_policy
    ):
        warnings.append("cache policies differ; latency/token deltas are not controlled")

    for name, slice_data, experiment in (
        ("baseline", baseline, baseline_exp),
        ("candidate", candidate, candidate_exp),
    ):
        if experiment.get("git_dirty"):
            warnings.append(f"{name} was produced from a dirty worktree")
        cache = experiment.get("cache", {}) or {}
        if not cache:
            warnings.append(f"{name} cache policy provenance is missing")
        cache_hits = int(cache.get("hits", 0) or 0)
        if cache_hits:
            warnings.append(
                f"{name} contains {cache_hits} answer-cache hits; latency/token pairs exclude them"
            )
        if not cache:
            observed_hits = sum(bool(record.get("cache_hit")) for record in slice_data.get("records", []))
            if observed_hits:
                warnings.append(
                    f"{name} contains {observed_hits} answer-cache hits without cache provenance"
                )

    metric_results: dict[str, dict] = {}
    for metric, label, direction in PAIRED_METRICS:
        baseline_values = [_record_metric(baseline_records[case_id], metric) for case_id in common_ids]
        candidate_values = [_record_metric(candidate_records[case_id], metric) for case_id in common_ids]
        if effective_bootstrap_unit == "topic":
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
        if result["pairs"] == 0:
            verdict = "no_data"
        elif not result["significant"]:
            verdict = "inconclusive"
        else:
            improved = result["delta"] > 0 if direction == "higher" else result["delta"] < 0
            verdict = "improved" if improved else "regressed"
        metric_results[metric] = {
            "label": label,
            "direction": direction,
            **result,
            # paired_bootstrap defines a positive raw delta as a win. For
            # lower-is-better metrics expose candidate-oriented counts too.
            "candidate_wins": result["wins"] if direction == "higher" else result["losses"],
            "candidate_losses": result["losses"] if direction == "higher" else result["wins"],
            "verdict": verdict,
        }

    status = "FAIL" if errors else "WARN" if warnings else "PASS"
    return {
        "schema_version": 2,
        "baseline": {
            "label": _slice_label(baseline),
            "strategy": baseline.get("strategy"),
            "path": baseline.get("_path"),
            "provenance": {
                "git_sha": baseline_exp.get("git_sha"),
                "git_dirty": baseline_exp.get("git_dirty"),
                "dataset": baseline_dataset,
                "model_versions": baseline_models,
                "retrieval": baseline_exp.get("rag_config", {}) or {},
                "cache": baseline_cache,
                "judge": baseline_judge,
            },
        },
        "candidate": {
            "label": _slice_label(candidate),
            "strategy": candidate.get("strategy"),
            "path": candidate.get("_path"),
            "provenance": {
                "git_sha": candidate_exp.get("git_sha"),
                "git_dirty": candidate_exp.get("git_dirty"),
                "dataset": candidate_dataset,
                "model_versions": candidate_models,
                "retrieval": candidate_exp.get("rag_config", {}) or {},
                "cache": candidate_cache,
                "judge": candidate_judge,
            },
        },
        "bootstrap": {
            "method": (
                "topic_cluster_paired_percentile"
                if effective_bootstrap_unit == "topic"
                else "query_level_paired_percentile"
            ),
            "requested_unit": bootstrap_unit,
            "effective_unit": effective_bootstrap_unit,
            "samples": samples,
            "seed": seed,
            "query_pairs": len(common_ids),
            "topic_clusters": len(set(topic_ids)),
        },
        "comparability": {
            "status": status,
            "errors": errors,
            "warnings": warnings,
            "baseline_cases": len(baseline_ids),
            "candidate_cases": len(candidate_ids),
            "common_cases": len(common_ids),
            "dataset_sha256": baseline_sha if baseline_sha == candidate_sha else None,
        },
        "metrics": metric_results,
    }


def _md_paired_comparison(
    slices: list[dict],
    pair: tuple[str, str] | None = None,
    *,
    samples: int = 5000,
    seed: int = 42,
    bootstrap_unit: str = "auto",
) -> str:
    """Paired Baseline-vs-Candidate bootstrap table with comparability checks."""

    comparison = build_paired_comparison(
        slices,
        pair,
        samples=samples,
        seed=seed,
        bootstrap_unit=bootstrap_unit,
    )
    if not comparison:
        return ""
    baseline = comparison["baseline"]["label"]
    candidate = comparison["candidate"]["label"]
    comparable = comparison["comparability"]
    bootstrap = comparison["bootstrap"]
    unit_label = "topic-cluster" if bootstrap["effective_unit"] == "topic" else "query-level"
    lines = [
        f"> Baseline=`{baseline}`，Candidate=`{candidate}`；{unit_label} paired bootstrap "
        f"（{samples} 次，seed={seed}，queries={bootstrap['query_pairs']}，"
        f"topics={bootstrap['topic_clusters']}）。可比性={comparable['status']}，"
        "95% CI 跨 0 时只记为不确定，不把单次均值差当成优化。",
    ]
    for error in comparable["errors"]:
        lines.append(f"> ❌ {error}")
    for warning in comparable["warnings"]:
        lines.append(f"> ⚠️ {warning}")
    lines.extend(
        [
            "",
            "| 指标 | baseline | candidate | Δ | 95% CI | 胜/负/平 | 判定 |",
            "|---|---:|---:|---:|---|---:|---|",
        ]
    )
    verdict_labels = {
        "improved": "改善（显著 ↑）",
        "regressed": "回退（显著 ↓）",
        "inconclusive": "噪声内/不确定（CI跨0）",
        "no_data": "无配对样本",
    }
    for metric, result in comparison["metrics"].items():
        if result["pairs"] == 0:
            lines.append(f"| {result['label']} ({metric}) | - | - | - | - | - | 无配对样本 |")
            continue
        lines.append(
            f"| {result['label']} ({metric}) | {result['baseline_mean']:.4f} | "
            f"{result['candidate_mean']:.4f} | {result['delta']:+.4f} | "
            f"[{result['ci_low']:+.4f}, {result['ci_high']:+.4f}] | "
            f"{result['candidate_wins']}/{result['candidate_losses']}/{result['ties']} | "
            f"{verdict_labels[result['verdict']]} (n={result['pairs']}) |"
        )
    return "\n".join(lines) + "\n"


def _md_conclusion(slices: list[dict], comparison: dict | None = None) -> str:
    if not slices:
        return "_无数据_\n"
    if comparison:
        comparability = comparison.get("comparability", {})
        if comparability.get("status") == "FAIL":
            return (
                "- **不能下优化结论**：Baseline/Candidate 可比性检查失败；"
                "先修复数据集或 case ID 不一致，再看指标差值。\n"
            )
        improvements = [
            result["label"]
            for result in comparison.get("metrics", {}).values()
            if result.get("verdict") == "improved"
        ]
        regressions = [
            result["label"]
            for result in comparison.get("metrics", {}).values()
            if result.get("verdict") == "regressed"
        ]
        if regressions:
            decision = "**存在有统计支持的回退**，不建议仅凭总体均值合入"
        elif improvements:
            decision = "**存在有统计支持的改善，且未检测到显著回退**"
        else:
            decision = "**尚无足够证据证明 Candidate 优于 Baseline**"
        return "\n".join(
            [
                f"- **配对结论**：{decision}。",
                f"- **显著改善**：{', '.join(improvements) if improvements else '无'}。",
                f"- **显著回退**：{', '.join(regressions) if regressions else '无'}。",
                "- **解释边界**：CI 跨 0 的指标记为不确定；统计显著仍需结合业务最小有意义差值判断。",
            ]
        ) + "\n"

    # Best by faithfulness (if judged), else by keyword_recall
    judged = [
        s
        for s in slices
        if s.get("summary", {}).get("generation", {}).get("judged", 0) > 0
    ]
    metric = "faithfulness" if judged else "keyword_recall"
    best = max(slices, key=lambda s: _lookup(s.get("summary", {}), metric))
    fastest = min(slices, key=lambda s: s.get("summary", {}).get("performance", {}).get("p95_ms", float("inf")))
    cheapest = min(slices, key=lambda s: s.get("summary", {}).get("cost", {}).get("total", float("inf")))

    best_sum = best.get("summary", {})
    fast_sum = fastest.get("summary", {})
    cheap_sum = cheapest.get("summary", {})
    parts = [
        f"- **质量最优**：`{_slice_label(best)}`（{metric}={_lookup(best_sum, metric):.2f}）",
        f"- **延迟最低**：`{_slice_label(fastest)}`（p95={fast_sum.get('performance', {}).get('p95_ms', 0)}ms）",
        f"- **成本最低**：`{_slice_label(cheapest)}`（{cheap_sum.get('cost', {}).get('total', 0)} tokens）",
    ]
    # Flag failing metrics
    fails: list[str] = []
    for s in slices:
        for m, _ in MATRIX_METRICS:
            if m in {
                "faithfulness",
                "answer_relevancy",
                "completeness",
                "context_precision",
                "answer_correctness",
            } and (
                s.get("summary", {}).get("generation", {}).get("judged", 0) == 0
            ):
                continue
            if m in {
                "citation_validity",
                "citation_correctness",
                "citation_completeness",
            } and not s.get("summary", {}).get("verification", {}).get(
                "citation_claim_metrics_measured", 0
            ):
                continue
            if gate(m, _lookup(s.get("summary", {}), m)) == "FAIL":
                fails.append(f"`{_slice_label(s)}`/{m}={_lookup(s.get('summary', {}), m):.2f}")
    if fails:
        parts.append(f"- **未达标项**：{', '.join(fails)}")
    return "\n".join(parts) + "\n"


def _md_provenance(slices: list[dict]) -> str:
    """Render the experiment + judge provenance block (P1-3/P1-4).

    A slice is only comparable across runs if the code (git_sha), config
    (rag_config), generation models and judge model are known. This block
    surfaces them so reviewers can tell *which* run/model produced the report.
    """
    if not slices:
        return "_无切片数据_\n"
    lines = [
        "| 实验 | 策略 | git_sha | dirty | 生成模型 | embedding | rerank | 裁判模型 | 缓存策略 | 运行时间 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in slices:
        exp = s.get("experiment", {}) or {}
        mv = exp.get("model_versions", {}) or {}
        jm = s.get("judge_meta", {}) or {}
        # An absent ``experiment`` block means the slice predates P1-4; render
        # "-" (unknown) rather than a misleading "否" / "unknown".
        if exp:
            sha = exp.get("git_sha") or "-"
            if isinstance(sha, str) and len(sha) > 12:
                sha = sha[:12]  # short sha is enough for display
            dirty = "是" if exp.get("git_dirty") else "否"
        else:
            sha, dirty = "-", "-"
        gen_model = mv.get("llm_model") or "-"
        emb = mv.get("embedding_model") or "-"
        rerank = mv.get("rerank_model") or "-"
        judge_model = jm.get("model") if jm else "-"
        cache_policy = (exp.get("cache", {}) or {}).get("policy") or "-"
        ran_at = exp.get("ran_at") or "-"
        lines.append(
            f"| {_slice_label(s)} | {s.get('strategy', '?')} | `{sha}` | {dirty} | {gen_model} | "
            f"{emb} | {rerank} | {judge_model} | {cache_policy} | {ran_at} |"
        )
    return "\n".join(lines) + "\n"


def render_markdown(
    slices: list[dict],
    pair: tuple[str, str] | None = None,
    *,
    bootstrap_samples: int = 5000,
    bootstrap_seed: int = 42,
    bootstrap_unit: str = "auto",
) -> str:
    breakdown = _per_category_breakdown(slices)
    document_type_breakdown = _per_document_type_breakdown(slices)
    judged = any(s.get("summary", {}).get("generation", {}).get("judged", 0) > 0 for s in slices)
    judge_note = ""
    if not judged:
        judge_note = (
            "\n> ⚠️ 生成质量指标（faithfulness 等）当前为 0："
            "尚未跑 LLM-judge 阶段。先执行 Workflow 的 judge phase 或 `LLMJudge`。\n"
        )
    else:
        partial = [
            f"{_slice_label(s)} {s.get('summary', {}).get('generation', {}).get('judged', 0)}"
            f"/{s.get('summary', {}).get('count', 0)}"
            for s in slices
            if s.get("summary", {}).get("generation", {}).get("judge_missing", 0) > 0
        ]
        if partial:
            judge_note = "\n> ⚠️ 部分题目裁判失败已从均值剔除（已裁判/总题数）：" + "、".join(partial) + "。\n"

    comparison = build_paired_comparison(
        slices,
        pair,
        samples=bootstrap_samples,
        seed=bootstrap_seed,
        bootstrap_unit=bootstrap_unit,
    )
    paired_md = _md_paired_comparison(
        slices,
        pair,
        samples=bootstrap_samples,
        seed=bootstrap_seed,
        bootstrap_unit=bootstrap_unit,
    ) or "_未选择唯一的 Baseline/Candidate 对；绝对指标仍可查看，但不能据此声明优化。_\n"

    md = [
        "# RAG 量化测试报告",
        "",
        f"共 **{len(slices)}** 个实验切片。{judge_note}",
        "",
        "## 1. 实验与裁判元数据（Provenance）",
        "",
        "> git_sha 标识产出代码；dirty=是 表示有未提交改动，该切片不可严格复现。"
        "裁判模型为空表示该切片尚未跑 LLM-judge 阶段（生成质量指标将为 0）。",
        "",
        _md_provenance(slices),
        "",
        "## 2. Baseline vs Candidate 配对检验",
        "",
        paired_md,
        "",
        "## 3. 分层指标绝对值",
        "",
        _md_matrix(slices),
        "",
        "## 4. 检索质量（标准 IR 指标，文档级）",
        "",
        "> 文档级 Recall@5 / MRR@5 / NDCG@5 / Precision@5；仅统计带真值（`expected_documents`）的题目。",
        "",
        _md_ir_matrix(slices),
        "",
        "## 5. 切片质量（证据级）",
        "",
        "> 使用稳定的文档、Element、Heading、页码和证据文本定位；不以会随重切片变化的 Chunk ID 作为真值。",
        "",
        _md_evidence_matrix(slices),
        "",
        "## 6. 性能与成本",
        "",
        _md_performance(slices),
        "",
        "## 7. 校验层分布（answer_verification）",
        "",
        _md_verification(slices),
        "",
        "## 8. 类别分解",
        "",
        _md_category_breakdown(breakdown),
        "",
        "## 9. 文档类型分解",
        "",
        "> 按 TXT、Markdown、DOCX、PDF 分组，定位格式特有的解析或切片回归。",
        "",
        _md_document_type_breakdown(document_type_breakdown),
        "",
        "## 10. 结论与建议",
        "",
        _md_conclusion(slices, comparison),
    ]
    return "\n".join(md)


def write_csv(slices: list[dict], path: Path) -> None:
    """One row per (strategy, category) with the key metrics."""
    breakdown = _per_category_breakdown(slices)
    rows: list[list[str]] = []
    header = ["experiment", "category", "count"]
    header += [m for m, _ in MATRIX_METRICS]
    header += [k for k, _ in IR_MATRIX_METRICS]
    header += [k for k, _ in EVIDENCE_MATRIX_METRICS]
    header += ["questions_with_gt", "questions_with_evidence", "p50_ms", "p95_ms", "tokens"]
    rows.append(header)
    for strategy in sorted(breakdown):
        for category in sorted(breakdown[strategy]):
            s = breakdown[strategy][category]
            rows.append(
                [
                    strategy,
                    category,
                    str(s.get("count", 0)),
                    *[f"{_lookup(s, m):.3f}" for m, _ in MATRIX_METRICS],
                    *[f"{_lookup_ir(s, k):.3f}" for k, _ in IR_MATRIX_METRICS],
                    *[f"{_lookup_evidence(s, k):.3f}" for k, _ in EVIDENCE_MATRIX_METRICS],
                    str(s.get("retrieval_ir", {}).get("questions_with_gt", 0)),
                    str(s.get("retrieval_evidence", {}).get("questions_with_evidence", 0)),
                    str(s.get("performance", {}).get("p50_ms", 0)),
                    str(s.get("performance", {}).get("p95_ms", 0)),
                    str(s.get("cost", {}).get("total", 0)),
                ]
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)


def main() -> int:
    p = argparse.ArgumentParser(description="Aggregate quant-eval slices into a Markdown report + CSV.")
    p.add_argument("--inputs", nargs="+", required=True, help="Slice JSON paths/globs (e.g. 'runs/*.json').")
    p.add_argument("--out", default="runs/report.md", help="Markdown output path.")
    p.add_argument("--csv", default="runs/summary.csv", help="CSV output path.")
    p.add_argument(
        "--reaggregate",
        action="store_true",
        help="Recompute each slice's summary from its records with the CURRENT "
        "metric definitions before rendering. Use this to refresh reports "
        "after a metrics change without re-running the expensive eval.",
    )
    p.add_argument(
        "--refresh-golden-truth",
        type=Path,
        help="Recompute expected_documents and IR metrics from this JSONL "
        "dataset before reaggregation. Use for fair comparison after qrel fixes.",
    )
    p.add_argument(
        "--pair",
        nargs=2,
        metavar=("BASELINE", "CANDIDATE"),
        help="Substrings (path or strategy) selecting the two slices for the "
        "paired bootstrap comparison. Defaults to the only two loaded slices.",
    )
    p.add_argument(
        "--bootstrap-samples",
        type=int,
        default=5000,
        help="Number of query-level paired bootstrap resamples (default: 5000).",
    )
    p.add_argument(
        "--bootstrap-seed",
        type=int,
        default=42,
        help="Deterministic bootstrap seed (default: 42).",
    )
    p.add_argument(
        "--bootstrap-unit",
        choices=("auto", "query", "topic"),
        default="auto",
        help="Resampling unit: auto uses topic clusters when topic_id repeats; otherwise query.",
    )
    p.add_argument(
        "--comparison-json",
        type=Path,
        help="Optional machine-readable paired comparison output path.",
    )
    p.add_argument(
        "--strict-pair",
        action="store_true",
        help="Exit 2 after writing artifacts when the pair is absent or fails comparability checks.",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")

    slices = _load_slices(args.inputs)
    if not slices:
        logger.error("no slices loaded from %s", args.inputs)
        return 1
    if args.bootstrap_samples < 1:
        logger.error("--bootstrap-samples must be >= 1")
        return 1
    logger.info("loaded %d slices", len(slices))

    if args.refresh_golden_truth:
        _refresh_golden_truth(slices, args.refresh_golden_truth)
        logger.info(
            "refreshed IR truth for %d slices from %s",
            len(slices),
            args.refresh_golden_truth,
        )

    if args.reaggregate or args.refresh_golden_truth:
        # Rebuild each slice summary from its per-question records so the report
        # reflects the current metric definitions (e.g. after the
        # context_precision -> retrieval_score_avg rename). Old slices keep
        # working because aggregate_slice falls back to the legacy key.
        for s in slices:
            recs = s.get("records", [])
            if recs:
                s["summary"] = aggregate_slice(recs)
        logger.info("re-aggregated %d slices from records", len(slices))

    pair = tuple(args.pair) if args.pair else None
    comparison = build_paired_comparison(
        slices,
        pair,
        samples=args.bootstrap_samples,
        seed=args.bootstrap_seed,
        bootstrap_unit=args.bootstrap_unit,
    )
    md = render_markdown(
        slices,
        pair,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        bootstrap_unit=args.bootstrap_unit,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    write_csv(slices, Path(args.csv))
    if args.comparison_json:
        args.comparison_json.parent.mkdir(parents=True, exist_ok=True)
        args.comparison_json.write_text(
            json.dumps(comparison, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    logger.info("report → %s ; csv → %s", out, args.csv)
    print(md)
    if args.strict_pair and (
        not comparison or comparison.get("comparability", {}).get("status") == "FAIL"
    ):
        logger.error("strict paired comparison failed; inspect report/comparison JSON")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
