"""Unit tests for the paired Baseline-vs-Candidate bootstrap section of
scripts/quant_report.py (loaded by path; scripts/ is not a package)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "quant_report.py"


@pytest.fixture(scope="module")
def report_mod():
    spec = importlib.util.spec_from_file_location("quant_report", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _slice(strategy: str, faith_by_id: dict[str, float]) -> dict:
    records = [
        {
            "id": case_id,
            "latency_ms": 100.0,
            "expected_documents": ["handbook"],
            "ir_metrics": {"recall_at_5": 1.0, "precision_at_5": 0.2, "mrr_at_5": 1.0, "ndcg_at_5": 1.0},
            "judge": {"faithfulness": score},
        }
        for case_id, score in faith_by_id.items()
    ]
    return {"strategy": strategy, "records": records, "summary": aggregate(records)}


def aggregate(records: list[dict]) -> dict:
    from copilot.application.evaluation.metrics import aggregate_slice

    return aggregate_slice(records)


class TestPairedComparison:
    def test_significant_improvement_rendered(self, report_mod):
        baseline = _slice("baseline", {f"eval-{i:03d}": 0.5 for i in range(10)})
        candidate = _slice("candidate", {f"eval-{i:03d}": 0.8 for i in range(10)})
        md = report_mod._md_paired_comparison([baseline, candidate])
        assert "faithfulness" in md
        assert "+0.3000" in md
        assert "显著 ↑" in md

    def test_noisy_delta_marked_as_noise(self, report_mod):
        baseline = _slice("baseline", {f"eval-{i:03d}": 0.5 + (i % 3) * 0.1 for i in range(10)})
        # Same values shuffled: deltas of mixed sign -> CI spans zero.
        candidate = _slice("candidate", {f"eval-{i:03d}": 0.5 + ((i + 1) % 3) * 0.1 for i in range(10)})
        md = report_mod._md_paired_comparison([baseline, candidate])
        assert "噪声内" in md

    def test_judge_none_pairs_dropped(self, report_mod):
        base = _slice("baseline", {f"eval-{i:03d}": 0.5 for i in range(5)})
        cand = _slice("candidate", {f"eval-{i:03d}": 0.9 for i in range(5)})
        # One candidate record lost its judge score -> that pair is dropped.
        cand["records"][0]["judge"]["faithfulness"] = None
        md = report_mod._md_paired_comparison([base, cand])
        assert "n=4" in md

    def test_single_slice_renders_nothing(self, report_mod):
        baseline = _slice("baseline", {"eval-001": 0.5})
        assert report_mod._md_paired_comparison([baseline]) == ""

    def test_pair_token_selects_slices(self, report_mod):
        a = _slice("before", {"eval-001": 0.5})
        b = _slice("after", {"eval-001": 0.9})
        md = report_mod._md_paired_comparison([b, a], ("before", "after"))
        assert "Baseline=`before`" in md
        assert "Candidate=`after`" in md

    def test_full_report_contains_section_for_two_slices(self, report_mod):
        baseline = _slice("baseline", {f"eval-{i:03d}": 0.5 for i in range(5)})
        candidate = _slice("candidate", {f"eval-{i:03d}": 0.9 for i in range(5)})
        md = report_mod.render_markdown([baseline, candidate])
        assert "Baseline vs Candidate 配对检验" in md

    def test_same_strategy_uses_experiment_labels(self, report_mod):
        baseline = _slice("standard", {f"eval-{i:03d}": 0.5 for i in range(5)})
        candidate = _slice("standard", {f"eval-{i:03d}": 0.8 for i in range(5)})
        baseline["experiment_label"] = "baseline"
        candidate["experiment_label"] = "candidate"

        comparison = report_mod.build_paired_comparison(
            [baseline, candidate], ("baseline", "candidate"), samples=200
        )

        assert comparison["baseline"]["label"] == "baseline"
        assert comparison["candidate"]["label"] == "candidate"
        assert comparison["baseline"]["strategy"] == "standard"
        assert comparison["metrics"]["faithfulness"]["verdict"] == "improved"

    def test_dataset_mismatch_is_hard_comparability_failure(self, report_mod):
        baseline = _slice("baseline", {"eval-001": 0.5})
        candidate = _slice("candidate", {"eval-001": 0.8})
        baseline["experiment"] = {"dataset": {"sha256": "a"}}
        candidate["experiment"] = {"dataset": {"sha256": "b"}}

        comparison = report_mod.build_paired_comparison([baseline, candidate], samples=50)

        assert comparison["comparability"]["status"] == "FAIL"
        assert "dataset sha256 differs" in " ".join(comparison["comparability"]["errors"])

    def test_cache_hit_pairs_excluded_from_latency_and_tokens(self, report_mod):
        baseline = _slice("baseline", {f"eval-{i:03d}": 0.5 for i in range(4)})
        candidate = _slice("candidate", {f"eval-{i:03d}": 0.5 for i in range(4)})
        for record in baseline["records"]:
            record["token_usage"] = {"total": 100}
        for record in candidate["records"]:
            record["latency_ms"] = 50
            record["token_usage"] = {"total": 80}
        baseline["records"][0]["cache_hit"] = True

        comparison = report_mod.build_paired_comparison([baseline, candidate], samples=100)

        assert comparison["metrics"]["latency_ms"]["pairs"] == 3
        assert comparison["metrics"]["tokens"]["pairs"] == 3
        assert comparison["metrics"]["latency_ms"]["candidate_wins"] == 3

    def test_auto_bootstrap_clusters_query_variants_by_topic(self, report_mod):
        baseline = _slice(
            "baseline",
            {"a-canonical": 0.0, "a-paraphrase": 0.0, "a-typo": 0.0, "b": 1.0},
        )
        candidate = _slice(
            "candidate",
            {"a-canonical": 1.0, "a-paraphrase": 1.0, "a-typo": 1.0, "b": 0.0},
        )
        for slice_data in (baseline, candidate):
            for record in slice_data["records"]:
                record["topic_id"] = "a" if record["id"].startswith("a-") else "b"

        comparison = report_mod.build_paired_comparison(
            [baseline, candidate],
            samples=200,
            seed=7,
            bootstrap_unit="auto",
        )

        assert comparison["bootstrap"]["effective_unit"] == "topic"
        assert comparison["bootstrap"]["topic_clusters"] == 2
        assert comparison["metrics"]["faithfulness"]["pairs"] == 4
        assert comparison["metrics"]["faithfulness"]["clusters"] == 2
        assert comparison["metrics"]["faithfulness"]["delta"] == 0.0

    def test_query_bootstrap_can_be_forced_for_diagnostics(self, report_mod):
        baseline = _slice("baseline", {"a-1": 0.0, "a-2": 0.0, "b": 1.0})
        candidate = _slice("candidate", {"a-1": 1.0, "a-2": 1.0, "b": 0.0})
        for slice_data in (baseline, candidate):
            for record in slice_data["records"]:
                record["topic_id"] = "a" if record["id"].startswith("a-") else "b"

        comparison = report_mod.build_paired_comparison(
            [baseline, candidate],
            samples=50,
            bootstrap_unit="query",
        )

        assert comparison["bootstrap"]["effective_unit"] == "query"
        assert comparison["metrics"]["faithfulness"]["delta"] == pytest.approx(1 / 3, abs=1e-4)
