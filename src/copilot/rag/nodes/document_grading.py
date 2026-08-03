"""Document grading node — evaluates whether retrieved docs are sufficient."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from copilot.config import settings
from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm
from copilot.rag.nodes.query_rewrite import MAX_REWRITES

GRADING_PROMPT = """评估检索到的文档是否足以回答用户问题。

评估维度：
- Relevance: 文档与问题的相关性 (0-1)
- Coverage: 文档覆盖问题关键点的程度 (0-1)
- Confidence: 综合信心分数 (0-1)

返回 JSON: {{"relevance": 0.8, "coverage": 0.7, "confidence": 0.75, "pass": true}}

pass 判定：confidence >= {threshold} → true, 否则 false"""


def _grading_threshold() -> float:
    """Confidence threshold below which retrieved docs are deemed insufficient.

    Configurable via ``GRADING_CONFIDENCE_THRESHOLD`` (default 0.5). The mimo
    judge tends to be conservative; 0.75 caused nearly every query to fail
    grading and fall through to the "not found" fallback even when relevant
    docs were retrieved. 0.5 keeps genuinely-off-topic queries failing while
    letting grounded answers through.
    """
    return float(getattr(settings, "GRADING_CONFIDENCE_THRESHOLD", 0.5))


class DocumentGradingNode:
    """Evidence gate between retrieval and generation.

    Basic/none strategies reuse the rerank signal and never call an LLM.
    Full strategies retain an LLM coverage judgement. Every strategy gets at
    most one bounded rewrite; after that, non-empty evidence is passed through
    as partial context while an empty result routes to safe fallback.
    """

    def __init__(self) -> None:
        self.llm = get_chat_llm(temperature=0)

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        docs = state.get("retrieved_docs", [])
        question = state.get("rewritten_question") or state.get("question", "")

        # If no docs retrieved, fail grading
        if not docs:
            return {
                **state,
                "graded_docs": [],
                "metadata": {
                    **state.get("metadata", {}),
                    "grading": {"confidence": 0, "status": "no_docs"},
                },
            }

        threshold = _grading_threshold()
        verification_level = str(
            state.get("metadata", {}).get("verification_level", "basic")
        )
        max_score = max((float(d.get("score", 0) or 0) for d in docs), default=0.0)
        fast_pass_score = float(getattr(settings, "GRADING_FAST_PASS_SCORE", 0.3))

        if verification_level != "full":
            # The cross-encoder has already compared the query with every
            # candidate. Reusing that score avoids a redundant serial LLM call.
            passed = max_score >= fast_pass_score
            result = {
                "confidence": max_score,
                "pass": passed,
                "method": "deterministic_evidence_gate",
                "threshold": fast_pass_score,
            }
        else:
            docs_text = "\n---\n".join(
                [d.get("content", "")[:500] for d in docs[:5]]
            )
            try:
                response = await self.llm.ainvoke(
                    [
                        SystemMessage(
                            content=GRADING_PROMPT.format(threshold=threshold)
                        ),
                        HumanMessage(content=f"问题: {question}\n\n文档:\n{docs_text}"),
                    ]
                )
                result = self._parse_json(extract_text(response))
                # The judge's boolean is not authoritative; use the calibrated
                # continuous confidence against the configured threshold.
                passed = float(result.get("confidence", 0) or 0) >= threshold
                result["method"] = "llm_coverage_gate"
                result["threshold"] = threshold
            except Exception:
                # Full mode degrades to the same deterministic evidence signal.
                passed = max_score >= fast_pass_score
                result = {
                    "confidence": max_score,
                    "pass": passed,
                    "method": "deterministic_gate_after_llm_failure",
                    "threshold": fast_pass_score,
                }

        # BC-015: when grading fails *and* retries are exhausted, keep the
        # best-effort retrieved docs as graded_docs (status="partial") instead
        # of clearing them. This routes to answer_generation, which honestly
        # cites what the docs *do* cover and marks what they don't -- restoring
        # the pre-LlamaIndex behaviour -- rather than falling through to the
        # fallback node's common-sense answer (which hallucinated generic
        # procedures/steps with no citations). Downstream nodes
        # (answer_generation / answer_verification / faithfulness_check) all
        # read graded_docs, so populating it here fixes grounded_ratio and
        # citation_coverage too. Fallback is now reached only when retries are
        # exhausted *and* nothing was retrieved at all.
        retry_count = state.get("retry_count", 0)
        if passed:
            graded_docs = docs
            grading_status = "pass"
        elif retry_count >= MAX_REWRITES:
            graded_docs = docs  # best-effort partial docs
            grading_status = "partial" if docs else "fail"
        else:
            graded_docs = []  # grading failed, retries remain -> query_rewrite
            grading_status = "fail"

        result["status"] = grading_status
        return {
            **state,
            "graded_docs": graded_docs,
            "metadata": {**state.get("metadata", {}), "grading": result},
        }

    def _parse_json(self, content: str) -> dict:
        """Parse JSON from LLM response, handling markdown code blocks."""
        # Strip markdown code blocks
        content = content.strip()
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*", "", content)
            content = re.sub(r"\s*```$", "", content)

        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return {"confidence": 0.5, "pass": False}
