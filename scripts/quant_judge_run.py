"""Run LLMJudge over all quant-eval slice records and write judged.json.

Reads each quant slice, runs the 5-dimension LLM-as-judge
(faithfulness / answer_relevancy / completeness / context_precision /
answer_correctness) over
every record with concurrency, then writes ``judged.json`` in the shape
``quant_judge_merge.py`` expects: ``{judge_meta: {...}, <slice-key>: [...]}``.
The slice key is ``experiment_label`` when present and falls back to
``strategy`` for old artifacts. This lets one run directory contain
``baseline`` and ``candidate`` slices that both use the same strategy.

**Provenance:** ``judged.json`` now carries a top-level ``judge_meta`` block
(model / provider / base_url_host / temperature / prompt_version / judged_at)
and each per-record score carries a ``reasoning`` dict (the JudgeResult
reasoning for each of the 4 judges). A judge score is only reproducible if the
judging model is known - without ``judge_meta``, two judged.json files cannot
be compared even if their numbers match. ``reasoning`` supports bad-case
debugging (see docs/rag/BAD_CASE.md).

Usage::

    uv run python scripts/quant_judge_run.py --run-dir runs/20260707-e2e
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

# Offline mode so a failed remote embedding doesn't stall on HF lookups.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

logger = logging.getLogger("quant_judge_run")

_JUDGE_KEYS = [
    "faithfulness",
    "answer_relevancy",
    "completeness",
    "context_precision",
    "answer_correctness",
]


def slice_key(data: dict, path: Path) -> str:
    """Stable judge/merge key for one slice artifact."""

    return str(data.get("experiment_label") or data.get("strategy") or path.stem)


def find_slice_files(run_dir: Path) -> list[tuple[str, Path]]:
    """Discover (slice key, path) pairs from slice JSONs in ``run_dir``.

    Strategies are read from the slice content rather than a hardcoded list,
    so the judge phase stays in sync with whatever quant_eval produced.
    """
    out: list[tuple[str, Path]] = []
    seen: dict[str, Path] = {}
    for path in sorted(run_dir.glob("*.json")):
        if path.name == "judged.json":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if "records" in data and "strategy" in data:
            key = slice_key(data, path)
            if key in seen:
                raise ValueError(
                    f"duplicate slice key {key!r}: {seen[key]} and {path}; "
                    "set unique --experiment-label values"
                )
            seen[key] = path
            out.append((key, path))
    return out


async def judge_slice(records: list[dict], concurrency: int) -> list[dict]:
    from copilot.application.evaluation.llm_judge import LLMJudge

    judge = LLMJudge()
    sem = asyncio.Semaphore(concurrency)

    async def _one(r: dict) -> dict:
        async with sem:
            try:
                results = await judge.judge_all(
                    question=r["question"],
                    answer=r.get("answer", ""),
                    ground_truth=r.get("ground_truth", ""),
                    sources=r.get("sources", []),
                )
                out: dict = {"id": r.get("id")}
                for key in _JUDGE_KEYS:
                    # ok=False (LLM/API failure after retries) -> None, so the
                    # failure is excluded from aggregates instead of entering
                    # them as a fake 0 score.
                    out[key] = round(results[key].score, 3) if results[key].ok else None
                # Persist the judge's reasoning per dimension so bad cases can be
                # diagnosed later without re-running the (non-deterministic) judge.
                out["reasoning"] = {
                    key: results[key].reasoning for key in _JUDGE_KEYS
                }
                return out
            except Exception as exc:  # noqa: BLE001
                logger.warning("judge failed for %s: %s", r.get("id"), exc)
                out = {"id": r.get("id")}
                for key in _JUDGE_KEYS:
                    out[key] = None
                out["reasoning"] = {key: f"judge failed: {exc}" for key in _JUDGE_KEYS}
                return out

    return await asyncio.gather(*[_one(r) for r in records])


async def main_async(run_dir: Path, concurrency: int) -> dict:
    from copilot.application.evaluation.llm_judge import judge_metadata

    # Stamp the judging model once per run - the judge model is fixed for the
    # whole run (same get_chat_llm), so recording it per-question would be noise.
    judge_meta = {
        **judge_metadata(),
        "judged_at": datetime.now(UTC).isoformat(),
    }
    logger.info("judge_meta: %s", json.dumps(judge_meta, ensure_ascii=False))

    judged: dict[str, object] = {"judge_meta": judge_meta}
    slice_files = find_slice_files(run_dir)
    if not slice_files:
        logger.warning("no slice files found in %s", run_dir)
    for slice_name, slice_path in slice_files:
        data = json.loads(slice_path.read_text(encoding="utf-8"))
        records = data.get("records", [])
        logger.info("judging %s: %d records", slice_name, len(records))
        scores = await judge_slice(records, concurrency)
        judged[slice_name] = scores
        scored = [s["faithfulness"] for s in scores if s["faithfulness"] is not None]
        avg_f = sum(scored) / len(scored) if scored else 0
        logger.info(
            "  %s done, avg faithfulness=%.3f (%d/%d judged)",
            slice_name, avg_f, len(scored), len(scores),
        )

    out = run_dir / "judged.json"
    out.write_text(json.dumps(judged, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("wrote %s (%d strategies)", out, len(judged) - 1)
    return judged


def main() -> int:
    p = argparse.ArgumentParser(description="Run LLMJudge over quant-eval slices → judged.json")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    asyncio.run(main_async(Path(args.run_dir), args.concurrency))
    return 0


if __name__ == "__main__":
    sys.exit(main())
