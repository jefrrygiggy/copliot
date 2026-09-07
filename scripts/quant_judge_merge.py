"""Merge LLM-judge scores back into quant-eval slice JSONs.

The Workflow judge agents return scores via schema; this tool writes them
into each record's ``judge`` field and re-aggregates the slice summary so
that ``quant_report.py`` picks up the generation-quality metrics.

Input ``judged.json`` format (built by ``quant_judge_run.py``)::

    {
      "judge_meta": {                       # provenance (optional, backward-compat)
        "provider": "anthropic", "model": "mimo-v2.5",
        "base_url_host": "api.xiaomimimo.com",
        "temperature": 0.0, "prompt_version": "v1",
        "judged_at": "2026-07-13T..."
      },
      "baseline":    [{"id": "eval-001", "faithfulness": 0.9,
                        "reasoning": {"faithfulness": "...", ...}, ...}, ...],
      "candidate":   [...],
      ...
    }

``judge_meta`` (when present) is written into each slice's top-level
``judge_meta`` field so the report can show which model judged it, and each
record's ``reasoning`` dict is written into ``record["judge"]["reasoning"]``
for bad-case debugging. Old ``judged.json`` files without ``judge_meta`` or
``reasoning`` still merge (backward-compatible).

Usage::

    uv run python scripts/quant_judge_merge.py \
        --run-dir runs/20260707 \
        --judged runs/20260707/judged.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

logger = logging.getLogger("quant_judge_merge")

# Top-level keys in judged.json that are NOT strategy score lists. Adding a
# new provenance key here keeps the strategy loop from mis-reading it as a
# strategy with an unrecognised payload.
_NON_STRATEGY_KEYS = {"judge_meta"}


def _slice_key(data: dict, path: Path) -> str:
    return str(data.get("experiment_label") or data.get("strategy") or path.stem)


def _slice_paths_by_key(run_dir: Path) -> dict[str, Path]:
    """Index slice artifacts by experiment label, falling back to strategy."""

    paths: dict[str, Path] = {}
    for path in sorted(run_dir.glob("*.json")):
        if path.name == "judged.json":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if "records" not in data or "strategy" not in data:
            continue
        key = _slice_key(data, path)
        if key in paths:
            raise ValueError(
                f"duplicate slice key {key!r}: {paths[key]} and {path}; "
                "set unique experiment_label values"
            )
        paths[key] = path
    return paths


def merge(run_dir: Path, judged_path: Path) -> dict:
    """Merge judge scores into each slice JSON; return a per-strategy report."""
    from copilot.application.evaluation.metrics import aggregate_slice

    judged_raw = json.loads(judged_path.read_text(encoding="utf-8"))
    # Provenance header (optional). Stamped into every slice's top-level so the
    # report can show which model judged it - a score without a model is not
    # reproducible. Missing in old judged.json -> None -> skipped.
    judge_meta = judged_raw.get("judge_meta")

    # Normalise: accept {strategy: [scores]} or {strategy: {judged: [scores]}}
    judged_map: dict[str, list[dict]] = {}
    for strategy, payload in judged_raw.items():
        if strategy in _NON_STRATEGY_KEYS:
            continue
        if isinstance(payload, dict) and "judged" in payload:
            judged_map[strategy] = list(payload["judged"])
        elif isinstance(payload, list):
            judged_map[strategy] = list(payload)
        else:
            logger.warning("unrecognised judge payload for %s", strategy)

    slice_paths = _slice_paths_by_key(run_dir)
    report: dict[str, dict] = {}
    for slice_name, scores in judged_map.items():
        slice_path = slice_paths.get(slice_name)
        if slice_path is None:
            logger.warning("slice not found for %s in %s", slice_name, run_dir)
            report[slice_name] = {"merged": 0, "missing_slice": True}
            continue

        data = json.loads(slice_path.read_text(encoding="utf-8"))
        score_by_id = {s.get("id"): s for s in scores if s.get("id") is not None}
        merged = 0

        def _score(value: object) -> float | None:
            # None (judge failure) must survive the merge: aggregate_slice
            # excludes None from means, so a transient failure never lands in
            # the summary as a fake 0.
            return None if value is None else float(value)

        for record in data.get("records", []):
            s = score_by_id.get(record.get("id"))
            if not s:
                continue
            record["judge"] = {
                "faithfulness": _score(s.get("faithfulness")),
                "answer_relevancy": _score(s.get("answer_relevancy")),
                "completeness": _score(s.get("completeness")),
                "context_precision": _score(s.get("context_precision")),
                "answer_correctness": _score(s.get("answer_correctness")),
            }
            # Persist the judge's per-dimension reasoning for bad-case debugging.
            # Old judged.json without reasoning is tolerated (key simply absent).
            reasoning = s.get("reasoning")
            if isinstance(reasoning, dict):
                record["judge"]["reasoning"] = reasoning
            merged += 1

        # Stamp the judge provenance into the slice so the report can attribute
        # the judge scores to a specific model/prompt.
        if judge_meta:
            data["judge_meta"] = judge_meta

        # Re-aggregate summary now that judge scores are present
        data["summary"] = aggregate_slice(data.get("records", []))
        slice_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        report[slice_name] = {"merged": merged, "total": len(data.get("records", []))}
        logger.info("%s: merged %d/%d judge scores", slice_name, merged, len(data.get("records", [])))

    return report


def main() -> int:
    p = argparse.ArgumentParser(description="Merge judge scores into quant-eval slice JSONs.")
    p.add_argument("--run-dir", required=True, help="Directory containing <strategy>.json slice files.")
    p.add_argument("--judged", required=True, help="judged.json path (strategy -> list of scores).")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    report = merge(Path(args.run_dir), Path(args.judged))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
