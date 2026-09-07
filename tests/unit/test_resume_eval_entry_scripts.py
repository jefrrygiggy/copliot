"""Pure-function tests for the resume quantification entry scripts."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


route_eval = _load("langgraph_route_eval", "langgraph_route_eval.py")
detector_eval = _load("grading_detector_eval", "grading_detector_eval.py")
ma_benchmark = _load("multi_agent_benchmark", "multi_agent_benchmark.py")


# ---------------------------------------------------------------------------
# langgraph_route_eval
# ---------------------------------------------------------------------------


def _route_row(row_id: str, expected: str, question: str) -> dict:
    return {"id": row_id, "question": question, "expected_intent": expected}


def test_route_confusion_and_macro_f1() -> None:
    rows = [
        _route_row("1", "chat", "你好"),
        _route_row("2", "knowledge", "报销流程是什么"),
        _route_row("3", "knowledge", "差旅标准是什么"),  # misrouted to chat not possible; keep
        _route_row("4", "ambiguous", "那个规定"),
        _route_row("5", "action_required", "帮我上传文档"),
    ]
    for row in rows:
        row["predicted_intent"] = route_eval.classify_intent_by_rule(row["question"])

    matrix = route_eval.confusion_matrix(rows, "predicted_intent")
    assert matrix["chat"]["chat"] == 1
    assert matrix["knowledge"]["knowledge"] == 2
    assert matrix["ambiguous"]["ambiguous"] == 1
    assert matrix["action_required"]["action_required"] == 1

    report = route_eval.per_class_metrics(matrix)
    assert report["chat"]["f1"] == 1.0
    assert route_eval.macro_f1(rows, "predicted_intent") == 1.0
    assert route_eval.accuracy(rows, "predicted_intent") == 1.0


def test_route_safety_errors_counted() -> None:
    rows = [
        {**_route_row("1", "action_required", "x"), "predicted_intent": "knowledge"},
        {**_route_row("2", "ambiguous", "y"), "predicted_intent": "knowledge"},
        {**_route_row("3", "knowledge", "z"), "predicted_intent": "chat"},
        {**_route_row("4", "chat", "w"), "predicted_intent": "chat"},
    ]
    safety = route_eval._safety_errors(rows, "predicted_intent")
    assert safety["action_required_to_knowledge_or_chat"] == 1
    assert safety["ambiguous_to_knowledge"] == 1
    assert safety["knowledge_to_chat"] == 1


def test_route_load_dataset_rejects_bad_rows(tmp_path: Path) -> None:
    dataset = tmp_path / "routes.jsonl"
    dataset.write_text(
        json.dumps({"id": "1", "question": "你好", "expected_intent": "nonsense"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="expected_intent"):
        route_eval.load_dataset(dataset)


# ---------------------------------------------------------------------------
# grading_detector_eval
# ---------------------------------------------------------------------------


def test_grading_decision_mapping() -> None:
    # pass status → pass
    assert (
        detector_eval._grading_decision(
            {"metadata": {"grading": {"status": "pass"}}}, retry_count=0
        )
        == "pass"
    )
    # fail with retries remaining → rewrite
    assert (
        detector_eval._grading_decision(
            {"metadata": {"grading": {"status": "fail"}}}, retry_count=0
        )
        == "rewrite"
    )
    # no_docs with retries exhausted → fallback
    assert (
        detector_eval._grading_decision(
            {"metadata": {"grading": {"status": "no_docs"}}}, retry_count=1
        )
        == "fallback"
    )
    # partial (best-effort docs after retries) → fallback
    assert (
        detector_eval._grading_decision(
            {"metadata": {"grading": {"status": "partial"}}}, retry_count=1
        )
        == "fallback"
    )


def test_grading_classification_metrics_and_confusion() -> None:
    rows = [
        {"expected_decision": "pass", "predicted_decision": "pass"},
        {"expected_decision": "pass", "predicted_decision": "rewrite"},
        {"expected_decision": "rewrite", "predicted_decision": "rewrite"},
        {"expected_decision": "fallback", "predicted_decision": "pass"},
    ]
    matrix = detector_eval._confusion(rows)
    assert matrix["pass"]["pass"] == 1
    assert matrix["pass"]["rewrite"] == 1
    assert matrix["rewrite"]["rewrite"] == 1
    assert matrix["fallback"]["pass"] == 1

    metrics = detector_eval._classification_metrics(matrix)
    assert metrics["accuracy"] == 0.5
    # Error-release: expected rewrite/fallback predicted pass = 1/2.
    error_release = sum(matrix[e]["pass"] for e in ("rewrite", "fallback"))
    assert error_release == 1


def test_faithfulness_detection_on_adversarial_rows() -> None:
    grounded = {
        "answer": "员工核心工作时间为10:00-16:00，每周标准工时40小时 [1]",
        "sources": [
            {
                "authorized": True,
                "content": "核心工作时间：10:00 - 16:00；每周标准工时 40 小时",
                "document_key": "company_handbook",
                "index": 1,
            }
        ],
        "case_type": "grounded",
        "expected_faithful": True,
    }
    hallucinated = {
        "answer": "员工核心工作时间为10:00-16:00，每年标准工时4000小时 [1]",
        "sources": grounded["sources"],
        "case_type": "unsupported_numbers",
        "expected_faithful": False,
    }
    invalid_citation = {
        "answer": "员工核心工作时间为10:00-16:00 [99]",
        "sources": grounded["sources"],
        "case_type": "invalid_citation_index",
        "expected_faithful": False,
        "expected_invalid_citations": [99],
    }

    for row in (grounded, hallucinated, invalid_citation):
        citations = detector_eval._citations_from_sources(row["sources"])
        result = detector_eval.verify_answer(row["answer"], row["sources"], citations)
        row["verdict"] = result.verdict
        row["detected_ungrounded"] = bool(result.ungrounded_sentences)
        row["detected_hallucination"] = bool(result.hallucination_flags)
        row["invalid_citations_detected"] = [int(i) for i in result.invalid_citations]

    assert not grounded["detected_ungrounded"]
    assert hallucinated["detected_ungrounded"] or hallucinated["detected_hallucination"]
    assert 99 in invalid_citation["invalid_citations_detected"]


# ---------------------------------------------------------------------------
# multi_agent_benchmark
# ---------------------------------------------------------------------------


def test_classification_report_routes() -> None:
    rows = [
        {"expected_route": "rag_fast", "predicted_route_llm": "rag_fast"},
        {"expected_route": "ops", "predicted_route_llm": "rag_fast"},
        {"expected_route": "multi_agent", "predicted_route_llm": "multi_agent"},
    ]
    report = ma_benchmark._classification_report(
        rows, "expected_route", "predicted_route_llm", ma_benchmark.ROUTE_CLASSES
    )
    assert report["accuracy"] == pytest.approx(2 / 3)
    matrix = report["confusion_matrix"]
    assert matrix["ops"]["rag_fast"] == 1


def test_judge_complex_row_validates_frozen_criteria() -> None:
    row = {
        "expected_agents": ["research", "reviewer"],
        "dependencies": {"reviewer": ["research"]},
        "completion_criteria": {
            "must_preserve_citations": True,
            "required_documents": ["onboarding_guide"],
        },
    }
    graph_result = {
        "plan": {
            "steps": [
                {"agent": "research", "task": "检索", "depends_on": []},
                {"agent": "reviewer", "task": "复核", "depends_on": [0]},
            ]
        },
        "agent_outputs": [
            {
                "agent": "research",
                "result": {
                    "sources": [
                        {"filename": "onboarding_guide.md", "content": "..."}
                    ]
                },
            }
        ],
        "final_answer": "结论 [1]",
    }
    judgement = ma_benchmark._judge_complex_row(row, graph_result)
    assert judgement["plan_parse_success"] is True
    assert judgement["required_agents_covered"] is True
    assert judgement["dependency_correct"] is True
    assert judgement["documents_covered"] is True
    assert judgement["citations_preserved"] is True
    assert judgement["has_final_answer"] is True


def test_judge_complex_row_detects_broken_dependency() -> None:
    row = {
        "expected_agents": ["research", "reviewer"],
        "dependencies": {"reviewer": ["research"]},
        "completion_criteria": {},
    }
    graph_result = {
        "plan": {
            "steps": [
                {"agent": "research", "task": "检索", "depends_on": []},
                # reviewer planned without depending on research → violation
                {"agent": "reviewer", "task": "复核", "depends_on": []},
            ]
        },
        "agent_outputs": [],
        "final_answer": "答案",
    }
    judgement = ma_benchmark._judge_complex_row(row, graph_result)
    assert judgement["dependency_correct"] is False
