"""Aggregate quant-eval slice JSONs into a Markdown report + CSV.

Reads one or more ``quant_eval.py`` slice files (each = one strategy's run
over the golden dataset) and produces:

* ``report.md`` — strategy comparison matrix, threshold gate, per-category
  breakdown, performance/cost table, verification-layer distribution,
  and a short auto-generated conclusion.
* ``summary.csv`` — one row per (strategy, category) with the key metrics,
  for spreadsheet pivoting.

Usage::

    uv run python scripts/quant_report.py \
        --inputs "runs/20260707/*.json" \
        --out runs/20260707/report.md \
        --csv runs/20260707/summary.csv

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
    dedupe_doc_keys,
    doc_key_from_filename,
    gate,
    keyword_precision,
    keyword_recall,
    mrr_at_k,
    ndcg_at_k,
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
    ("grounded_ratio", "接地比例"),
    ("citation_coverage", "引用覆盖"),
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
    if metric in ("faithfulness", "answer_relevancy", "completeness", "context_precision"):
        return float(summary.get("generation", {}).get(metric, 0.0) or 0.0)
    if metric == "grounded_ratio":
        return float(summary.get("verification", {}).get("avg_grounded_ratio", 0.0) or 0.0)
    if metric == "citation_coverage":
        return float(summary.get("verification", {}).get("avg_citation_coverage", 0.0) or 0.0)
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
    """Group records by (strategy, category) and re-aggregate.

    Returns ``{strategy: {category: slice_summary}}``.
    """
    out: dict[str, dict[str, dict]] = {}
    for s in slices:
        strategy = s.get("strategy", "?")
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
        strategy = slice_data.get("strategy", "?")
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
    strategies = [s.get("strategy", "?") for s in slices]
    header = "| 指标 | " + " | ".join(strategies) + " |"
    sep = "|---|" + "|".join("---" for _ in strategies) + "|"
    lines = [header, sep]
    for metric, label in MATRIX_METRICS:
        row = [f"{label} ({metric})"]
        for s in slices:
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
    strategies = [s.get("strategy", "?") for s in slices]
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
    strategies = [s.get("strategy", "?") for s in slices]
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
            f"| {s.get('strategy', '?')} | {n} | {perf.get('p50_ms', 0)} | "
            f"{perf.get('p95_ms', 0)} | {perf.get('max_ms', 0)} | "
            f"{cost.get('total', 0)} | {cost.get('per_query_avg', 0)} |"
        )
    return "\n".join(lines) + "\n"


def _md_verification(slices: list[dict]) -> str:
    lines = [
        "| 策略 | pass | warn | fail | none | pass_rate | 接地 | 引用 | 幻觉实体均 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in slices:
        v = s.get("summary", {}).get("verification", {})
        lines.append(
            f"| {s.get('strategy', '?')} | {v.get('pass', 0)} | {v.get('warn', 0)} | "
            f"{v.get('fail', 0)} | {v.get('none', 0)} | {v.get('pass_rate', 0)} | "
            f"{v.get('avg_grounded_ratio', 0):.2f} | {v.get('avg_citation_coverage', 0):.2f} | "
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


def _md_conclusion(slices: list[dict]) -> str:
    if not slices:
        return "_无数据_\n"
    # Best by faithfulness (if judged), else by keyword_recall
    judged = [s for s in slices if _lookup(s.get("summary", {}), "faithfulness") > 0]
    metric = "faithfulness" if judged else "keyword_recall"
    best = max(slices, key=lambda s: _lookup(s.get("summary", {}), metric))
    fastest = min(slices, key=lambda s: s.get("summary", {}).get("performance", {}).get("p95_ms", float("inf")))
    cheapest = min(slices, key=lambda s: s.get("summary", {}).get("cost", {}).get("total", float("inf")))

    best_sum = best.get("summary", {})
    fast_sum = fastest.get("summary", {})
    cheap_sum = cheapest.get("summary", {})
    parts = [
        f"- **质量最优**：`{best.get('strategy')}`（{metric}={_lookup(best_sum, metric):.2f}）",
        f"- **延迟最低**：`{fastest.get('strategy')}`（p95={fast_sum.get('performance', {}).get('p95_ms', 0)}ms）",
        f"- **成本最低**：`{cheapest.get('strategy')}`（{cheap_sum.get('cost', {}).get('total', 0)} tokens）",
    ]
    # Flag failing metrics
    fails: list[str] = []
    for s in slices:
        for m, _ in MATRIX_METRICS:
            if gate(m, _lookup(s.get("summary", {}), m)) == "FAIL":
                fails.append(f"`{s.get('strategy')}`/{m}={_lookup(s.get('summary', {}), m):.2f}")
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
        "| 策略 | git_sha | dirty | 生成模型 | embedding | rerank | 裁判模型 | 运行时间 |",
        "|---|---|---|---|---|---|---|---|",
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
        ran_at = exp.get("ran_at") or "-"
        lines.append(
            f"| {s.get('strategy', '?')} | `{sha}` | {dirty} | {gen_model} | "
            f"{emb} | {rerank} | {judge_model} | {ran_at} |"
        )
    return "\n".join(lines) + "\n"


def render_markdown(slices: list[dict]) -> str:
    breakdown = _per_category_breakdown(slices)
    document_type_breakdown = _per_document_type_breakdown(slices)
    judged = any(_lookup(s.get("summary", {}), "faithfulness") > 0 for s in slices)
    judge_note = ""
    if not judged:
        judge_note = (
            "\n> ⚠️ 生成质量指标（faithfulness 等）当前为 0："
            "尚未跑 LLM-judge 阶段。先执行 Workflow 的 judge phase 或 `LLMJudge`。\n"
        )

    md = [
        "# RAG 量化测试报告",
        "",
        f"共 **{len(slices)}** 个策略切片。{judge_note}",
        "",
        "## 1. 实验与裁判元数据（Provenance）",
        "",
        "> git_sha 标识产出代码；dirty=是 表示有未提交改动，该切片不可严格复现。"
        "裁判模型为空表示该切片尚未跑 LLM-judge 阶段（生成质量指标将为 0）。",
        "",
        _md_provenance(slices),
        "",
        "## 2. 策略对比矩阵",
        "",
        _md_matrix(slices),
        "",
        "## 3. 检索质量（标准 IR 指标，文档级）",
        "",
        "> 文档级 Recall@5 / MRR@5 / NDCG@5 / Precision@5；仅统计带真值（`expected_documents`）的题目。",
        "",
        _md_ir_matrix(slices),
        "",
        "## 4. 切片质量（证据级）",
        "",
        "> 使用稳定的文档、Element、Heading、页码和证据文本定位；不以会随重切片变化的 Chunk ID 作为真值。",
        "",
        _md_evidence_matrix(slices),
        "",
        "## 5. 性能与成本",
        "",
        _md_performance(slices),
        "",
        "## 6. 校验层分布（answer_verification）",
        "",
        _md_verification(slices),
        "",
        "## 7. 类别分解",
        "",
        _md_category_breakdown(breakdown),
        "",
        "## 8. 文档类型分解",
        "",
        "> 按 TXT、Markdown、DOCX、PDF 分组，定位格式特有的解析或切片回归。",
        "",
        _md_document_type_breakdown(document_type_breakdown),
        "",
        "## 9. 结论与建议",
        "",
        _md_conclusion(slices),
        "",
    ]
    return "\n".join(md)


def write_csv(slices: list[dict], path: Path) -> None:
    """One row per (strategy, category) with the key metrics."""
    breakdown = _per_category_breakdown(slices)
    rows: list[list[str]] = []
    header = ["strategy", "category", "count"]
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
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")

    slices = _load_slices(args.inputs)
    if not slices:
        logger.error("no slices loaded from %s", args.inputs)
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

    md = render_markdown(slices)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    write_csv(slices, Path(args.csv))
    logger.info("report → %s ; csv → %s", out, args.csv)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
