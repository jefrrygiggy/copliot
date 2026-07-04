"""Document grading node — evaluates whether retrieved docs are sufficient."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm

GRADING_PROMPT = """评估检索到的文档是否足以回答用户问题。

评估维度：
- Relevance: 文档与问题的相关性 (0-1)
- Coverage: 文档覆盖问题关键点的程度 (0-1)
- Confidence: 综合信心分数 (0-1)

返回 JSON: {"relevance": 0.8, "coverage": 0.7, "confidence": 0.75, "pass": true}

pass 判定：confidence >= 0.75 → true, 否则 false"""


class DocumentGradingNode:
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
                "metadata": {**state.get("metadata", {}), "grading": {"confidence": 0}},
            }

        docs_text = "\n---\n".join([d.get("content", "")[:500] for d in docs[:5]])

        try:
            response = await self.llm.ainvoke(
                [
                    SystemMessage(content=GRADING_PROMPT),
                    HumanMessage(content=f"问题: {question}\n\n文档:\n{docs_text}"),
                ]
            )
            result = self._parse_json(extract_text(response))
        except Exception:
            # Fallback: pass if any docs have a high score
            max_score = max((d.get("score", 0) for d in docs), default=0)
            passed = max_score >= 0.75
            result = {"confidence": max_score, "pass": passed}

        passed = result.get("pass", False) and result.get("confidence", 0) >= 0.75
        graded_docs = docs if passed else []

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
