"""Pure-function tests for the business retrieval ablation runner."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "business_retrieval_ablation.py"
_SPEC = importlib.util.spec_from_file_location("business_retrieval_ablation", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
ablation = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ablation)


def _record(case_id: str, topic_id: str, score: float) -> dict:
    return {
        "id": case_id,
        "topic_id": topic_id,
        "expected_documents": ["doc"],
        "expected_evidence": [],
        "ir_metrics": {
            "recall_at_5": score,
            "precision_at_5": score / 5,
            "mrr_at_5": score,
            "ndcg_at_5": score,
        },
        "evidence_metrics": {
            "recall_at_5": 0.0,
            "precision_at_5": 0.0,
            "mrr_at_5": 0.0,
            "text_coverage_at_5": 0.0,
        },
    }


def test_load_dataset_adds_topic_defaults(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "id": "q1",
                "question": "what",
                "expected_documents": ["doc"],
                "category": "it",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    cases = ablation.load_dataset(dataset)

    assert cases[0]["topic_id"] == "q1"
    assert cases[0]["query_variant"] == "canonical"


def test_load_dataset_rejects_missing_qrels(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text('{"id":"q1","question":"what"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="expected_documents"):
        ablation.load_dataset(dataset)


def test_comparison_auto_uses_topic_clusters() -> None:
    baseline = [
        _record("a-1", "a", 0.0),
        _record("a-2", "a", 0.0),
        _record("a-3", "a", 0.0),
        _record("b", "b", 1.0),
    ]
    candidate = [
        _record("a-1", "a", 1.0),
        _record("a-2", "a", 1.0),
        _record("a-3", "a", 1.0),
        _record("b", "b", 0.0),
    ]

    comparisons = ablation._build_comparisons(
        {"dense_only": baseline, "hybrid_rrf": candidate},
        baseline="dense_only",
        samples=200,
        seed=7,
        bootstrap_unit="auto",
    )
    comparison = comparisons["dense_only_to_hybrid_rrf"]

    assert comparison["bootstrap_unit"] == "topic"
    assert comparison["topic_clusters"] == 2
    assert comparison["metrics"]["document_recall@5"]["delta"] == 0.0


def test_comparison_includes_adjacent_pipeline_stages() -> None:
    records = [_record("q1", "q1", 1.0)]
    comparisons = ablation._build_comparisons(
        {
            "dense_only": records,
            "bm25_only": records,
            "hybrid_rrf": records,
            "hybrid_rrf_rerank": records,
        },
        baseline="dense_only",
        samples=20,
        seed=1,
        bootstrap_unit="query",
    )

    assert "bm25_only_to_hybrid_rrf" in comparisons
    assert "hybrid_rrf_to_hybrid_rrf_rerank" in comparisons


def test_select_diverse_caps_chunks_per_document() -> None:
    sources = [
        {"id": "a1", "document_id": "a"},
        {"id": "a2", "document_id": "a"},
        {"id": "b1", "document_id": "b"},
    ]

    selected = ablation._select_diverse(
        sources,
        top_k=2,
        max_chunks_per_document=1,
    )

    assert [row["id"] for row in selected] == ["a1", "b1"]
