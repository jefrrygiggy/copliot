"""Post-generation conflict detection over cited evidence.

Complements document-level governance (upload dedup, version supersession)
with a *fact-level* net: two chunks from DIFFERENT documents may state
conflicting values for the same institutional subject even when the
documents themselves are textually dissimilar. The only reliable point
where those two facts ever meet is the retrieval context, so the check
runs AFTER the answer is generated, over the citations the answer
actually used.

Detection is intentionally conservative and cheap:

* it only fires when the answer cites >= 2 distinct documents;
* a compact judge prompt classifies whether the cited evidence contains
  contradictory values/terms for the same subject;
* the answer itself is NEVER rewritten - on conflict a warning line is
  prepended and a knowledge gap is recorded for KNOWLEDGE_MANAGER
  adjudication. Machine high-recall, human high-precision.

The module imports no infrastructure; the LLM handle is injected by the
caller so the detector stays unit-testable with a fake judge.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

logger = logging.getLogger(__name__)

CONFLICT_WARNING_TEMPLATE = (
    "⚠️ 检测到制度冲突：以下引用来源对同一问题给出了不一致的规定"
    "（{sources}）。请以最新生效文件为准，并联系知识管理员核实。\n\n"
)

_CONFLICT_JUDGE_PROMPT = (
    "你是企业知识库的事实一致性检查器。仅根据给出的引用内容，判断不同引用之间"
    "对同一主题/条款是否给出了互相矛盾的规定（例如同一事项的不同数值、不同的"
    "流程步骤、互相排斥的条款）。\n\n"
    '只回答一个 JSON 对象：{{"conflict": true/false, "subject": "冲突主题(无冲突则为空)", "reason": "一句话依据"}}\n\n'
    "引用内容：\n"
    "{evidence}"
)


@dataclass(slots=True)
class ConflictVerdict:
    """Result of the post-generation conflict check."""

    has_conflict: bool = False
    subject: str = ""
    reason: str = ""
    sources: list[str] = field(default_factory=list)


class ConflictJudgePort(Protocol):
    """Minimal LLM surface the detector needs (satisfied by get_chat_llm())."""

    async def ainvoke(self, messages: list[Any]) -> Any: ...


def _distinct_doc_citations(citations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return citations whose cited chunks come from >= 2 distinct documents."""
    if not citations:
        return []
    doc_ids = {str(c.get("doc_id") or "") for c in citations if c.get("doc_id")}
    if len(doc_ids) < 2:
        return []
    return [c for c in citations if c.get("doc_id")]


async def detect_answer_conflict(
    answer: str,
    citations: list[dict[str, Any]],
    *,
    judge: ConflictJudgePort,
    evidence_getter: Any = None,
) -> ConflictVerdict:
    """Check cited evidence for cross-document factual conflicts.

    ``citations`` follows the shape written by AnswerGenerationNode into
    ``metadata["citations"]``: ``{index, chunk_id, source, doc_id, score}``.
    ``evidence_getter`` (optional) maps a citation to its chunk text; the
    default packs ``source`` + index which is what the packed context used.

    Fail-open by design: a detector failure must never block an otherwise
    grounded answer - it only loses one detection opportunity, logged as a
    warning. The adjudication queue is the safety net.
    """
    cited = _distinct_doc_citations(citations)
    if not cited:
        return ConflictVerdict()

    def _default_evidence(c: dict[str, Any]) -> str:
        return f"[{c.get('index')}] {c.get('source', '')}"

    getter = evidence_getter or _default_evidence
    try:
        evidence = "\n".join(getter(c) for c in cited)
        from langchain_core.messages import HumanMessage

        response = await judge.ainvoke([HumanMessage(content=_CONFLICT_JUDGE_PROMPT.format(evidence=evidence))])
        raw = _extract_json(str(response))
        if raw.get("conflict") is True:
            sources = sorted(
                {
                    str(c.get("source") or c.get("doc_id") or "")
                    for c in cited
                }
            )
            return ConflictVerdict(
                has_conflict=True,
                subject=str(raw.get("subject") or ""),
                reason=str(raw.get("reason") or ""),
                sources=[s for s in sources if s],
            )
    except Exception as exc:  # noqa: BLE001 - fail-open by contract
        logger.warning("conflict detection failed (fail-open): %s", exc)
    return ConflictVerdict()


def _extract_json(text: str) -> dict[str, Any]:
    """Parse the first JSON object from judge output (best-effort)."""
    import json
    import re

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def build_conflict_warning(verdict: ConflictVerdict) -> str:
    """Prepend-able warning line for a conflicting answer."""
    sources = "、".join(verdict.sources) if verdict.sources else "多个来源"
    return CONFLICT_WARNING_TEMPLATE.format(sources=sources)


async def record_conflict_gap(
    *,
    session_factory: Any,
    question: str,
    verdict: ConflictVerdict,
    answer: str,
    tenant_id: str = "default",
    user_id: str | None = None,
) -> str | None:
    """Persist a conflict gap for adjudication. Best-effort, never raises.

    The knowledge-gap queue is the adjudication surface for
    KNOWLEDGE_MANAGER; a persistence failure only loses one ticket and is
    logged, it must not fail the chat request.
    """
    from copilot.application.knowledge_gap.service import KnowledgeGapService

    try:
        async with session_factory() as session:
            service = KnowledgeGapService(session)
            gap = await service.record_gap(
                question,
                "content_conflict",
                tenant_id=tenant_id,
                source_type="system",
                source_id=None,
                user_id=user_id,
                answer_snapshot=answer[:2000],
                reason="cross-document factual conflict",
                details={
                    "subject": verdict.subject,
                    "judge_reason": verdict.reason,
                    "sources": verdict.sources,
                    "detector": "answer_conflict_v1",
                },
            )
            await session.commit()
            return str(gap.id)
    except Exception as exc:  # noqa: BLE001 - best-effort by contract
        logger.warning("failed to record conflict gap: %s", exc)
        return None
