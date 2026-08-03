from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "quant_report.py"


@pytest.fixture(scope="module")
def quant_report_mod():
    spec = importlib.util.spec_from_file_location("quant_report_truth", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_refresh_golden_truth_relabels_existing_sources(
    quant_report_mod,
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "golden.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "id": "eval-010",
                "ground_truth": "通过 IT 服务台申请。",
                "expected_keywords": ["IT服务台", "最小权限"],
                "expected_documents": ["it_service_catalog"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    slices = [
        {
            "strategy": "standard",
            "records": [
                {
                    "id": "eval-010",
                    "answer": "请通过IT服务台申请，并遵守最小权限。",
                    "expected_documents": ["onboarding_guide"],
                    "sources": [
                        {
                            "filename": "it_service_catalog.md",
                            "content": "IT服务台按最小权限审批账号。",
                        },
                        {"filename": "it_service_catalog.md"},
                        {"filename": "onboarding_guide.md"},
                    ],
                    "ir_metrics": {},
                }
            ],
        }
    ]

    quant_report_mod._refresh_golden_truth(slices, dataset)

    record = slices[0]["records"][0]
    assert record["ground_truth"] == "通过 IT 服务台申请。"
    assert record["expected_keywords"] == ["IT服务台", "最小权限"]
    assert record["expected_documents"] == ["it_service_catalog"]
    assert record["keyword_recall"] == 1.0
    assert record["keyword_precision"] > 0
    assert record["ir_metrics"]["recall_at_5"] == 1.0
    assert record["ir_metrics"]["mrr_at_5"] == 1.0
    assert record["ir_metrics"]["precision_at_5"] == pytest.approx(0.2)


def test_refresh_golden_truth_rejects_mismatched_case_ids(
    quant_report_mod,
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "golden.jsonl"
    dataset.write_text(
        json.dumps({"id": "eval-001", "expected_documents": []}) + "\n",
        encoding="utf-8",
    )
    slices = [{"strategy": "standard", "records": [{"id": "eval-999"}]}]

    with pytest.raises(ValueError, match="eval-999"):
        quant_report_mod._refresh_golden_truth(slices, dataset)
