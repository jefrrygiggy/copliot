"""Unit tests for post-generation answer conflict detection.

Covers the fact-level governance net in ``copilot.rag.conflict_detection``:
single-document citations never trigger the judge, multi-document citations
delegate to the judge, judge failures fail open (verdict: no conflict), and
the warning builder formats cited sources. No LLM or DB is touched - the
judge is a fake, the gap recorder is not exercised here (its record call is
best-effort by contract).
"""

from __future__ import annotations

import pytest

from copilot.rag.conflict_detection import (
    ConflictVerdict,
    build_conflict_warning,
    detect_answer_conflict,
    _distinct_doc_citations,
    _extract_json,
)

# --- citation fixtures ------------------------------------------------------

CITATIONS_SAME_DOC = [
    {"index": 1, "chunk_id": "c1", "source": "handbook.md", "doc_id": "docA", "score": 0.9},
    {"index": 2, "chunk_id": "c2", "source": "handbook.md", "doc_id": "docA", "score": 0.8},
]

CITATIONS_TWO_DOCS = [
    {"index": 1, "chunk_id": "c1", "source": "员工手册.pdf", "doc_id": "docA", "score": 0.9},
    {"index": 2, "chunk_id": "c2", "source": "2025政策公告.pdf", "doc_id": "docB", "score": 0.85},
]


class FakeJudge:
    """Fake ConflictJudgePort returning a canned JSON response."""

    def __init__(self, payload: str) -> None:
        self.payload = payload
        self.calls = 0

    async def ainvoke(self, messages: list) -> str:
        self.calls += 1
        return self.payload


CONFLICT_JSON = '{"conflict": true, "subject": "年假天数", "reason": "15天 vs 20天"}'
NO_CONFLICT_JSON = '{"conflict": false, "subject": "", "reason": ""}'


# --- _distinct_doc_citations ------------------------------------------------


class TestDistinctDocCitations:
    def test_empty_citations(self) -> None:
        assert _distinct_doc_citations([]) == []

    def test_single_document_never_eligible(self) -> None:
        # Both chunks cite docA: there is no cross-document pair to compare.
        assert _distinct_doc_citations(CITATIONS_SAME_DOC) == []

    def test_two_documents_eligible(self) -> None:
        assert _distinct_doc_citations(CITATIONS_TWO_DOCS) == CITATIONS_TWO_DOCS


# --- _extract_json -----------------------------------------------------------


class TestExtractJson:
    def test_plain_json(self) -> None:
        assert _extract_json('{"conflict": true}') == {"conflict": True}

    def test_json_wrapped_in_prose(self) -> None:
        text = '好的，结果如下：{"conflict": false, "reason": "一致"} 以上。'
        assert _extract_json(text) == {"conflict": False, "reason": "一致"}

    def test_no_json_returns_empty(self) -> None:
        assert _extract_json("no json here") == {}

    def test_non_dict_json_returns_empty(self) -> None:
        assert _extract_json("[1, 2, 3]") == {}


# --- detect_answer_conflict --------------------------------------------------


class TestDetectAnswerConflict:
    async def test_single_doc_skips_judge(self) -> None:
        judge = FakeJudge(CONFLICT_JSON)
        verdict = await detect_answer_conflict(
            "年假15天[1]", CITATIONS_SAME_DOC, judge=judge
        )
        assert verdict.has_conflict is False
        assert judge.calls == 0  # never invoked: nothing to compare

    async def test_two_docs_conflict_detected(self) -> None:
        judge = FakeJudge(CONFLICT_JSON)
        verdict = await detect_answer_conflict(
            "年假15天[1]，另有规定20天[2]", CITATIONS_TWO_DOCS, judge=judge
        )
        assert verdict.has_conflict is True
        assert verdict.subject == "年假天数"
        assert verdict.reason == "15天 vs 20天"
        assert set(verdict.sources) == {"员工手册.pdf", "2025政策公告.pdf"}
        assert judge.calls == 1

    async def test_two_docs_no_conflict(self) -> None:
        judge = FakeJudge(NO_CONFLICT_JSON)
        verdict = await detect_answer_conflict(
            "报销流程如[1][2]所述", CITATIONS_TWO_DOCS, judge=judge
        )
        assert verdict.has_conflict is False

    async def test_judge_failure_fails_open(self) -> None:
        class BrokenJudge:
            async def ainvoke(self, messages: list) -> str:
                raise RuntimeError("judge unavailable")

        verdict = await detect_answer_conflict(
            "any", CITATIONS_TWO_DOCS, judge=BrokenJudge()
        )
        # Fail-open: detector outage must never block the grounded answer.
        assert verdict.has_conflict is False

    async def test_malformed_judge_output_fails_open(self) -> None:
        judge = FakeJudge("not json at all")
        verdict = await detect_answer_conflict(
            "any", CITATIONS_TWO_DOCS, judge=judge
        )
        assert verdict.has_conflict is False


# --- build_conflict_warning ---------------------------------------------------


class TestBuildConflictWarning:
    def test_warning_lists_sources(self) -> None:
        verdict = ConflictVerdict(
            has_conflict=True,
            subject="年假天数",
            reason="15 vs 20",
            sources=["员工手册.pdf", "2025政策公告.pdf"],
        )
        warning = build_conflict_warning(verdict)
        assert warning.startswith("⚠️ 检测到制度冲突")
        assert "员工手册.pdf" in warning
        assert "2025政策公告.pdf" in warning

    def test_warning_without_sources_uses_generic(self) -> None:
        verdict = ConflictVerdict(has_conflict=True)
        warning = build_conflict_warning(verdict)
        assert "多个来源" in warning


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('{"conflict": true}', True),
        ('prefix {"conflict": false} suffix', False),
    ],
)
def test_extract_json_parametrized(raw: str, expected: bool) -> None:
    assert _extract_json(raw).get("conflict") is expected
