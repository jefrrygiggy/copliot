"""Hermetic checks for the real-RAG matrix response validator."""

from scripts.demo_rag_matrix import RAGCase, _source_filenames, _validate


def _payload(answer: str, *filenames: str) -> dict:
    return {
        "answer": answer,
        "trace_id": "trace-1",
        "engine": "langgraph",
        "sources": [{"filename": filename} for filename in filenames],
    }


def test_source_filenames_are_unique_and_sorted() -> None:
    payload = _payload("ok", "b.md", "a.md", "b.md")
    assert _source_filenames(payload) == ("a.md", "b.md")


def test_validate_accepts_alternative_fact_spelling_and_source() -> None:
    case = RAGCase(
        name="fact",
        user="admin_demo",
        question="q",
        expected_groups=(("2", "两"), ("CFO",)),
        expected_sources=("finance.md",),
    )
    assert _validate(case, _payload("需要两级并由 CFO 审批", "finance.md")) == []


def test_validate_accepts_business_chat_content_shape() -> None:
    case = RAGCase(
        name="business-chat",
        user="finance_demo",
        question="q",
        expected_groups=(("280",),),
        expected_sources=("finance.md",),
        surface="chat",
    )
    payload = _payload("ignored", "finance.md")
    payload.pop("answer")
    payload["content"] = "预算总额是 280 万元"
    assert _validate(case, payload) == []


def test_validate_reports_missing_fact_and_source() -> None:
    case = RAGCase(
        name="missing",
        user="admin_demo",
        question="q",
        expected_groups=(("RRF",),),
        expected_sources=("rag.md",),
    )
    errors = _validate(case, _payload("只提到了向量检索", "other.md"))
    assert "answer misses one of ('RRF',)" in errors
    assert "missing expected source rag.md" in errors


def test_validate_detects_acl_source_and_answer_leak() -> None:
    case = RAGCase(
        name="acl",
        user="engineer_demo",
        question="q",
        forbidden_sources=("finance.md",),
        forbidden_answer_terms=("280",),
        forbidden_answer_groups=(("5分钟", "5 分钟"),),
    )
    errors = _validate(case, _payload("预算是 280 万，要求 5 分钟响应", "finance.md"))
    assert "ACL leak: forbidden source finance.md" in errors
    assert "ACL leak: forbidden answer term '280'" in errors
    assert "ACL leak: answer matches forbidden group ('5分钟', '5 分钟')" in errors
