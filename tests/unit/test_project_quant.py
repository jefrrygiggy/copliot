"""End-to-end artifact test for scripts/project_quant.py (no external LLM)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _ROOT / "scripts" / "project_quant.py"


def _write_slice(path: Path, label: str, latency_ms: float) -> None:
    records = []
    for index in range(1, 6):
        records.append(
            {
                "id": f"eval-{index:03d}",
                "category": "policy",
                "latency_ms": latency_ms,
                "token_usage": {"total": 100},
                "expected_documents": ["handbook"],
                "ir_metrics": {
                    "recall_at_5": 1.0,
                    "precision_at_5": 0.2,
                    "mrr_at_5": 1.0,
                    "ndcg_at_5": 1.0,
                },
                "judge": {
                    "faithfulness": 0.8,
                    "answer_relevancy": 0.8,
                    "completeness": 0.8,
                    "context_precision": 0.8,
                },
                "verification": {"grounded_ratio": 0.8, "citation_coverage": 0.8},
            }
        )
    data = {
        "experiment_label": label,
        "strategy": "standard",
        "records": records,
        "experiment": {
            "git_sha": "abc123",
            "git_dirty": False,
            "dataset": {"sha256": "same-dataset", "case_count": 5},
            "model_versions": {"llm_model": "test-model"},
            "rag_config": {"strategy": "standard", "similarity_top_k": 20},
            "cache": {"policy": "require_cold", "hits": 0, "misses": 5},
        },
        "judge_meta": {"provider": "test", "model": "judge", "prompt_version": "v1"},
    }
    path.write_text(json.dumps(data), encoding="utf-8")


def test_finalize_writes_auditable_bundle(tmp_path: Path) -> None:
    _write_slice(tmp_path / "baseline.json", "baseline", 100.0)
    _write_slice(tmp_path / "candidate.json", "candidate", 50.0)

    result = subprocess.run(
        [
            sys.executable,
            str(_SCRIPT),
            "--run-dir",
            str(tmp_path),
            "--bootstrap-samples",
            "100",
        ],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "summary.csv").exists()
    comparison = json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    assert comparison["comparability"]["status"] == "PASS"
    assert comparison["baseline"]["provenance"]["dataset"]["sha256"] == "same-dataset"
    assert comparison["metrics"]["latency_ms"]["verdict"] == "improved"
    assert comparison["metrics"]["latency_ms"]["candidate_wins"] == 5
