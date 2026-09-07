"""Regression tests for the resume-grade evaluation dataset drafts."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "tests" / "evaluation" / "datasets"


def _load_generator() -> ModuleType:
    path = ROOT / "scripts" / "generate_resume_eval_datasets.py"
    spec = importlib.util.spec_from_file_location("generate_resume_eval_datasets", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generated_datasets_satisfy_schema_and_source_evidence_contract() -> None:
    module = _load_generator()
    datasets = module.build_all()

    module.validate_all(datasets)
    module.validate_source_corpus()


def test_rag_dataset_has_100_independent_topics_and_three_stable_variants() -> None:
    module = _load_generator()
    rows = module.build_all()["rag_topics_100.jsonl"]
    canonical = [row for row in rows if row["query_variant"] == "canonical"]

    assert len(rows) == 300
    assert len({row["topic_id"] for row in rows}) == 100
    assert Counter(row["query_variant"] for row in rows) == {
        "canonical": 100,
        "paraphrase": 100,
        "typo": 100,
    }
    assert Counter(row["primary_stratum"] for row in canonical) == {
        "ordinary_single": 40,
        "multi_document": 20,
        "table_list": 15,
        "ambiguous": 10,
        "out_of_scope": 10,
        "document_conflict": 5,
    }
    assert all(row["label_status"] == module.LABEL_STATUS for row in rows)
    assert all(row["reviewer"] == module.REVIEWER for row in rows)


def test_checked_in_files_match_generator_and_manifest_hashes() -> None:
    module = _load_generator()
    datasets = module.build_all()
    module.check_existing(datasets)

    manifest = json.loads((DATA_DIR / "resume_eval_manifest.json").read_text(encoding="utf-8"))
    assert manifest["independent_review_complete"] is True
    assert manifest["label_status"] == module.LABEL_STATUS
    assert manifest["label_version"] == module.LABEL_VERSION
    assert manifest["review_record"]["completed_before_candidate_run"] is True
    for name, metadata in manifest["files"].items():
        payload = (DATA_DIR / name).read_bytes()
        assert metadata["rows"] == len(payload.splitlines())
        assert metadata["sha256"] == hashlib.sha256(payload).hexdigest()


def test_faithfulness_answers_are_clause_filtered_and_citations_attach_to_claims() -> None:
    module = _load_generator()
    rows = module.build_all()["faithfulness_citation_100.jsonl"]

    grounded = [row for row in rows if row["case_type"] == "grounded"]
    assert len(grounded) == 40
    for row in grounded:
        # Citations must attach to claim sentences, never stand alone after punctuation.
        assert "。 [" not in row["answer"]
        assert row["answer"].count("[1]") >= 1
        # Answers must not be empty after clause filtering.
        assert len(row["answer"].strip()) > 5
    for row in rows:
        if row["case_type"] == "invalid_citation_index":
            assert row["answer"].count("[99]") >= 1
        if row["case_type"] == "citation_exists_but_does_not_support_claim":
            assert row["answer"].count("[2]") >= 1


def test_clause_splitting_protects_digit_group_commas() -> None:
    module = _load_generator()

    clauses = module._split_clauses("预计金额达到50,000元时需报价，且需审批。")
    assert len(clauses) == 2
    assert "50,000" in clauses[0]

    # The clause filter keeps the supported 50,000 clause intact.
    spec = {
        "ground_truth": "预计金额达到50,000元时需报价，周一至周五处理。",
        "expected_evidence": [
            {"document_key": "x", "required_text": ["达到 50,000 元时需报价"]},
        ],
    }
    answer = module._supported_answer_text(spec)
    assert "50,000" in answer
    assert "周一至周五" not in answer


def test_specialized_label_distributions_match_experiment_design() -> None:
    module = _load_generator()
    datasets = module.build_all()

    assert Counter(
        row["expected_intent"]
        for row in datasets["langgraph_intent_routes_125.jsonl"]
    ) == {"chat": 25, "knowledge": 50, "ambiguous": 25, "action_required": 25}
    assert Counter(
        row["expected_decision"]
        for row in datasets["document_grading_120.jsonl"]
    ) == {"pass": 50, "rewrite": 40, "fallback": 30}
    assert Counter(
        row["expected_route"]
        for row in datasets["multi_agent_capability_routes_120.jsonl"]
    ) == {"rag_fast": 30, "ops": 30, "quality": 30, "multi_agent": 30}
    assert Counter(
        row["task_type"]
        for row in datasets["multi_agent_complex_40.jsonl"]
    ) == {
        "research_reviewer": 10,
        "research_quality_parallel": 10,
        "ops_then_verify": 10,
        "high_risk_approval": 5,
        "checkpoint_resume": 5,
    }
