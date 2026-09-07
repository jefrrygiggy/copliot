"""Unit tests for the judge-merge script (scripts/quant_judge_merge.py).

Loads the script module by path (``scripts/`` is not a package) and exercises
``merge()`` against synthetic slice + judged.json fixtures. Covers:

* judge_meta header is written into each slice's top-level (P1-3)
* per-record reasoning is written into ``record["judge"]["reasoning"]`` (P1-3)
* backward-compat: an old ``judged.json`` without judge_meta / reasoning still
  merges cleanly (no KeyError, judge scores land, reasoning simply absent)
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "quant_judge_merge.py"


@pytest.fixture(scope="module")
def merge_mod():
    """Load scripts/quant_judge_merge.py as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("quant_judge_merge", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _write_slice(
    path: Path,
    strategy: str,
    n: int = 2,
    *,
    experiment_label: str | None = None,
) -> None:
    records = [
        {
            "id": f"eval-{i:03d}",
            "question": f"Q{i}?",
            "answer": f"A{i}",
            "sources": [],
            "latency_ms": 10.0,
            "token_usage": {"prompt": 1, "completion": 1, "total": 2},
            "expected_documents": [],
        }
        for i in range(1, n + 1)
    ]
    data = {"strategy": strategy, "records": records, "summary": {"count": n}}
    if experiment_label:
        data["experiment_label"] = experiment_label
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


class TestMergeJudgeMeta:
    def test_judge_meta_written_to_slice_top_level(self, tmp_path: Path, merge_mod):
        _write_slice(tmp_path / "standard.json", "standard")
        judged = {
            "judge_meta": {
                "provider": "anthropic",
                "model": "mimo-v2.5",
                "base_url_host": "api.xiaomimimo.com",
                "temperature": 0.0,
                "prompt_version": "v1",
                "judged_at": "2026-07-13T12:00:00+00:00",
            },
            "standard": [
                {
                    "id": "eval-001",
                    "faithfulness": 0.9,
                    "answer_relevancy": 0.85,
                    "completeness": 0.8,
                    "context_precision": 0.88,
                    "answer_correctness": 0.86,
                    "reasoning": {"faithfulness": "grounded", "answer_relevancy": "on-topic",
                                  "completeness": "covers", "context_precision": "relevant"},
                },
                {
                    "id": "eval-002",
                    "faithfulness": 0.7,
                    "answer_relevancy": 0.6,
                    "completeness": 0.5,
                    "context_precision": 0.6,
                    "answer_correctness": 0.64,
                    "reasoning": {"faithfulness": "partial", "answer_relevancy": "vague",
                                  "completeness": "missing", "context_precision": "mixed"},
                },
            ],
        }
        (tmp_path / "judged.json").write_text(json.dumps(judged), encoding="utf-8")

        report = merge_mod.merge(tmp_path, tmp_path / "judged.json")

        assert report["standard"]["merged"] == 2
        slice_data = json.loads((tmp_path / "standard.json").read_text(encoding="utf-8"))
        # judge_meta stamped into the slice top-level
        assert slice_data["judge_meta"]["model"] == "mimo-v2.5"
        assert slice_data["judge_meta"]["prompt_version"] == "v1"
        assert slice_data["judge_meta"]["temperature"] == 0.0
        # reasoning persisted per record
        rec1 = next(r for r in slice_data["records"] if r["id"] == "eval-001")
        assert rec1["judge"]["faithfulness"] == 0.9
        assert rec1["judge"]["context_precision"] == 0.88
        assert rec1["judge"]["answer_correctness"] == 0.86
        assert rec1["judge"]["reasoning"]["faithfulness"] == "grounded"
        assert rec1["judge"]["reasoning"]["context_precision"] == "relevant"
        # summary re-aggregated with judge scores present
        assert slice_data["summary"]["generation"]["faithfulness"] == pytest.approx(0.8, abs=0.001)
        assert slice_data["summary"]["generation"]["answer_correctness"] == pytest.approx(
            0.75, abs=0.001
        )


class TestMergeBackwardCompat:
    def test_old_judged_json_without_judge_meta_or_reasoning(self, tmp_path: Path, merge_mod):
        """Old judged.json = {strategy: [{id, 4 floats}]} with no judge_meta and
        no reasoning must still merge cleanly (backward-compat)."""
        _write_slice(tmp_path / "fast_faq.json", "fast_faq")
        judged = {
            # No judge_meta key at all.
            "fast_faq": [
                {"id": "eval-001", "faithfulness": 0.9, "answer_relevancy": 0.8,
                 "completeness": 0.7, "context_precision": 0.85},
                {"id": "eval-002", "faithfulness": 0.6, "answer_relevancy": 0.5,
                 "completeness": 0.4, "context_precision": 0.5},
            ],
        }
        (tmp_path / "judged.json").write_text(json.dumps(judged), encoding="utf-8")

        report = merge_mod.merge(tmp_path, tmp_path / "judged.json")

        assert report["fast_faq"]["merged"] == 2
        slice_data = json.loads((tmp_path / "fast_faq.json").read_text(encoding="utf-8"))
        rec = next(r for r in slice_data["records"] if r["id"] == "eval-001")
        assert rec["judge"]["faithfulness"] == 0.9
        # No judge_meta was present -> slice must not get one (and not crash).
        assert "judge_meta" not in slice_data
        # No reasoning was present -> record.judge has no reasoning key.
        assert "reasoning" not in rec["judge"]

    def test_judge_meta_key_skipped_in_strategy_loop(self, tmp_path: Path, merge_mod):
        """judge_meta is a top-level key that must NOT be treated as a strategy
        (else it'd hit the 'unrecognised payload' warning / missing-slice path)."""
        _write_slice(tmp_path / "standard.json", "standard")
        judged = {
            "judge_meta": {"provider": "anthropic", "model": "x", "prompt_version": "v1"},
            "standard": [{"id": "eval-001", "faithfulness": 0.9, "answer_relevancy": 0.9,
                          "completeness": 0.9, "context_precision": 0.9}],
        }
        (tmp_path / "judged.json").write_text(json.dumps(judged), encoding="utf-8")

        report = merge_mod.merge(tmp_path, tmp_path / "judged.json")

        # standard merged fine; judge_meta did not create a bogus strategy entry
        assert "standard" in report
        assert "judge_meta" not in report  # not treated as a strategy
        assert report["standard"]["merged"] == 1


class TestMergeJudgeFailureNone:
    def test_failed_judge_scores_merge_as_none_and_leave_mean(self, tmp_path: Path, merge_mod):
        """A judge failure is persisted as None (not 0.0), so the aggregate
        excludes it: with one scored and one failed record the faithfulness
        mean equals the scored record's value, and the summary reports how
        many records were actually judged."""
        _write_slice(tmp_path / "standard.json", "standard")
        judged = {
            "standard": [
                {"id": "eval-001", "faithfulness": 0.8, "answer_relevancy": 0.7,
                 "completeness": 0.6, "context_precision": 0.5,
                 "reasoning": {"faithfulness": "ok"}},
                {"id": "eval-002", "faithfulness": None, "answer_relevancy": None,
                 "completeness": None, "context_precision": None,
                 "reasoning": {"faithfulness": "LLM judge failed after 3 attempts: boom"}},
            ],
        }
        (tmp_path / "judged.json").write_text(json.dumps(judged), encoding="utf-8")

        report = merge_mod.merge(tmp_path, tmp_path / "judged.json")

        assert report["standard"]["merged"] == 2
        slice_data = json.loads((tmp_path / "standard.json").read_text(encoding="utf-8"))
        rec2 = next(r for r in slice_data["records"] if r["id"] == "eval-002")
        assert rec2["judge"]["faithfulness"] is None
        generation = slice_data["summary"]["generation"]
        assert generation["faithfulness"] == pytest.approx(0.8, abs=0.001)  # not 0.4
        assert generation["judged"] == 1
        assert generation["judge_missing"] == 1


class TestMergeExperimentLabels:
    def test_same_strategy_baseline_candidate_do_not_overwrite(self, tmp_path: Path, merge_mod):
        _write_slice(
            tmp_path / "baseline.json",
            "standard",
            n=1,
            experiment_label="baseline",
        )
        _write_slice(
            tmp_path / "candidate.json",
            "standard",
            n=1,
            experiment_label="candidate",
        )
        judged = {
            "baseline": [
                {"id": "eval-001", "faithfulness": 0.5, "answer_relevancy": 0.5,
                 "completeness": 0.5, "context_precision": 0.5}
            ],
            "candidate": [
                {"id": "eval-001", "faithfulness": 0.9, "answer_relevancy": 0.9,
                 "completeness": 0.9, "context_precision": 0.9}
            ],
        }
        judged_path = tmp_path / "judged.json"
        judged_path.write_text(json.dumps(judged), encoding="utf-8")

        report = merge_mod.merge(tmp_path, judged_path)

        assert report["baseline"]["merged"] == 1
        assert report["candidate"]["merged"] == 1
        baseline = json.loads((tmp_path / "baseline.json").read_text(encoding="utf-8"))
        candidate = json.loads((tmp_path / "candidate.json").read_text(encoding="utf-8"))
        assert baseline["records"][0]["judge"]["faithfulness"] == 0.5
        assert candidate["records"][0]["judge"]["faithfulness"] == 0.9
