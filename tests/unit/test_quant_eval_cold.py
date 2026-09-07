"""Unit tests for the cold-cache and per-question timeout behavior of
scripts/quant_eval.py (loaded by path; scripts/ is not a package)."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "quant_eval.py"


@pytest.fixture(scope="module")
def eval_mod():
    spec = importlib.util.spec_from_file_location("quant_eval", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class TestCacheHitIds:
    def test_collects_only_hit_records(self, eval_mod):
        records = [
            {"id": "eval-001", "cache_hit": True},
            {"id": "eval-002", "cache_hit": False},
            {"id": "eval-003"},  # key absent -> treated as cold
            {"id": "eval-004", "cache_hit": True},
        ]
        assert eval_mod.cache_hit_ids(records) == ["eval-001", "eval-004"]

    def test_empty(self, eval_mod):
        assert eval_mod.cache_hit_ids([]) == []


class _FakeResult:
    answer = "答案"
    sources: list[dict] = []
    faithfulness_score = 0.9
    metadata: dict = {}


class TestRunOneTimeoutAndColdScope:
    async def test_timeout_records_error_not_hang(self, eval_mod):
        class SlowEngine:
            async def query(self, **kwargs):
                await asyncio.sleep(30)
                return _FakeResult()

        case = {"id": "eval-slow", "question": "Q", "ground_truth": "A"}
        record = await eval_mod.run_one(SlowEngine(), case, "standard", "user", question_timeout=0.05)
        assert record["error"] is not None
        assert "TimeoutError" in record["error"]
        assert record["answer"] == ""

    async def test_corpus_version_scoped_for_cold_cache(self, eval_mod):
        seen: dict = {}

        class RecordingEngine:
            async def query(self, **kwargs):
                seen.update(kwargs)
                return _FakeResult()

        case = {"id": "eval-cold", "question": "Q", "ground_truth": "A"}
        record = await eval_mod.run_one(
            RecordingEngine(), case, "standard", "user", corpus_version="quant-eval-deadbeef"
        )
        assert record["error"] is None
        assert seen.get("corpus_version") == "quant-eval-deadbeef"


class TestSliceExperimentIdentity:
    async def test_dry_run_records_label_and_cache_policy(self, eval_mod, tmp_path: Path):
        dataset = tmp_path / "tiny.jsonl"
        dataset.write_text(
            '{"id":"eval-001","question":"Q","ground_truth":"A"}\n',
            encoding="utf-8",
        )

        result = await eval_mod.run_slice(
            strategy="standard",
            categories=None,
            concurrency=1,
            user_id="user",
            dry_run=True,
            dataset_path=dataset,
            experiment_label="baseline",
            cache_policy="require_cold",
        )

        assert result["experiment_label"] == "baseline"
        assert result["strategy"] == "standard"
        assert result["experiment"]["label"] == "baseline"
        assert result["experiment"]["cache"]["policy"] == "require_cold"
        assert result["experiment"]["cache"]["hits"] == 0
