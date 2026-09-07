"""Finalize one project Baseline-vs-Candidate quantification run.

The expensive RAG slices are captured separately (normally before and after
one code/config change). This command turns the two immutable slice artifacts
into one auditable bundle:

* optional LLM judge execution and merge;
* re-aggregated layered absolute metrics;
* query-level paired bootstrap deltas;
* provenance/comparability checks;
* ``report.md``, ``summary.csv`` and ``comparison.json``.

Example::

    uv run python scripts/project_quant.py \
      --run-dir runs/20260826-rerank \
      --baseline baseline --candidate candidate --judge

The run directory must contain slice JSONs whose ``experiment_label`` values
match the two labels. Both slices may use the same RAG strategy.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from quant_judge_merge import merge
from quant_judge_run import find_slice_files
from quant_judge_run import main_async as run_judge
from quant_report import (
    _load_slices,
    _refresh_golden_truth,
    build_paired_comparison,
    render_markdown,
    write_csv,
)

from copilot.application.evaluation.metrics import aggregate_slice

logger = logging.getLogger("project_quant")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Finalize a project Baseline-vs-Candidate quantification bundle."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--baseline", default="baseline", help="Baseline experiment_label.")
    parser.add_argument("--candidate", default="candidate", help="Candidate experiment_label.")
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Call the configured LLM judge, write judged.json and merge scores before reporting.",
    )
    parser.add_argument("--judge-concurrency", type=int, default=4)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument(
        "--bootstrap-unit",
        choices=("auto", "query", "topic"),
        default="auto",
        help="Use topic-cluster bootstrap when query variants share topic_id.",
    )
    parser.add_argument(
        "--refresh-golden-truth",
        type=Path,
        help="Optional JSONL qrels used to deterministically refresh stored retrieval metrics.",
    )
    parser.add_argument(
        "--allow-incomparable",
        action="store_true",
        help="Return success even when dataset/case-set comparability checks fail.",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def finalize(args: argparse.Namespace) -> int:
    if args.baseline == args.candidate:
        logger.error("baseline and candidate labels must differ")
        return 1
    if args.bootstrap_samples < 1:
        logger.error("--bootstrap-samples must be >= 1")
        return 1
    if not args.run_dir.is_dir():
        logger.error("run directory does not exist: %s", args.run_dir)
        return 1

    try:
        slice_paths = dict(find_slice_files(args.run_dir))
    except ValueError as exc:
        logger.error("invalid slice set: %s", exc)
        return 1
    missing = [label for label in (args.baseline, args.candidate) if label not in slice_paths]
    if missing:
        logger.error(
            "missing experiment_label(s) %s; available labels: %s",
            ", ".join(missing),
            ", ".join(sorted(slice_paths)) or "none",
        )
        return 1

    if args.judge:
        asyncio.run(run_judge(args.run_dir, args.judge_concurrency))
        merge(args.run_dir, args.run_dir / "judged.json")

    selected_paths = [slice_paths[args.baseline], slice_paths[args.candidate]]
    slices = _load_slices([str(path) for path in selected_paths])
    if len(slices) != 2:
        logger.error("could not load both selected slice artifacts")
        return 1

    if args.refresh_golden_truth:
        _refresh_golden_truth(slices, args.refresh_golden_truth)
    for slice_data in slices:
        slice_data["summary"] = aggregate_slice(slice_data.get("records", []))

    pair = (args.baseline, args.candidate)
    comparison = build_paired_comparison(
        slices,
        pair,
        samples=args.bootstrap_samples,
        seed=args.bootstrap_seed,
        bootstrap_unit=args.bootstrap_unit,
    )
    report = render_markdown(
        slices,
        pair,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        bootstrap_unit=args.bootstrap_unit,
    )

    report_path = args.run_dir / "report.md"
    csv_path = args.run_dir / "summary.csv"
    comparison_path = args.run_dir / "comparison.json"
    report_path.write_text(report, encoding="utf-8")
    write_csv(slices, csv_path)
    comparison_path.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    status = comparison.get("comparability", {}).get("status", "FAIL")
    logger.info(
        "quant bundle complete: status=%s report=%s csv=%s comparison=%s",
        status,
        report_path,
        csv_path,
        comparison_path,
    )
    if status == "FAIL" and not args.allow_incomparable:
        return 2
    return 0


def main() -> int:
    args = _build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    return finalize(args)


if __name__ == "__main__":
    sys.exit(main())
