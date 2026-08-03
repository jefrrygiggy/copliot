"""Run LLMJudge over all quant-eval slice records and write judged.json.

Reads each ``<strategy>.json`` slice, runs the 4-dimension LLM-as-judge
(faithfulness / answer_relevancy / completeness / context_precision) over
every record with concurrency, then writes ``judged.json`` in the shape
``quant_judge_merge.py`` expects: ``{judge_meta: {...}, <strategy>: [...]}``.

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

STRATEGIES = ["fast_faq", "standard", "procedural", "deep_research", "low_latency", "high_accuracy"]

_JUDGE_KEYS = ["faithfulness", "answer_relevancy", "completeness", "context_precision"]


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
                    out[key] = round(results[key].score, 3)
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
                    out[key] = 0.0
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
    for strategy in STRATEGIES:
        slice_path = run_dir / f"{strategy}.json"
        if not slice_path.exists():
            logger.warning("missing slice %s", slice_path)
            continue
        data = json.loads(slice_path.read_text(encoding="utf-8"))
        records = data.get("records", [])
        logger.info("judging %s: %d records", strategy, len(records))
        scores = await judge_slice(records, concurrency)
        judged[strategy] = scores
        avg_f = sum(s["faithfulness"] for s in scores) / len(scores) if scores else 0
        logger.info("  %s done, avg faithfulness=%.3f", strategy, avg_f)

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
