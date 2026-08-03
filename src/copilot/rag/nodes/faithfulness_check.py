"""Faithfulness check node — verifies answer is grounded in source documents."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm
from copilot.rag.answer_verification import verify_answer

FAITHFULNESS_PROMPT = """评估回答是否忠于提供的文档内容。

评分标准：
- 1.0: 完全基于文档内容，无编造
- 0.8-0.9: 大部分基于文档，少量推断合理
- 0.5-0.7: 部分内容缺少文档支持
- 0.0-0.4: 严重偏离文档内容，存在编造

返回 JSON: {"score": 0.85, "reason": "..."}"""

FAITHFULNESS_THRESHOLD = 0.8


class FaithfulnessCheckNode:
    def __init__(self) -> None:
        self.llm = get_chat_llm(temperature=0)

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        answer = state.get("answer", "")
        docs = state.get("graded_docs", [])

        if not docs or not answer:
            return {**state, "faithfulness_score": 0.0}

        metadata = state.get("metadata", {})
        verification_level = str(metadata.get("verification_level", "basic"))
        if verification_level != "full":
            verification = metadata.get("verification") or {}
            grounded_ratio = verification.get("grounded_ratio")
            if grounded_ratio is None:
                checked = verify_answer(
                    answer,
                    docs,
                    metadata.get("citations", []),
                )
                grounded_ratio = checked.grounded_ratio
            score = max(0.0, min(1.0, float(grounded_ratio)))
            metadata["faithfulness"] = {
                "method": "deterministic_grounding",
                "score": round(score, 3),
            }
            if score < FAITHFULNESS_THRESHOLD:
                metadata["knowledge_gap"] = {
                    "question": state.get("question", ""),
                    "gap_type": "hallucination",
                    "faithfulness_score": score,
                }
            return {
                **state,
                "faithfulness_score": score,
                "metadata": metadata,
            }

        docs_text = "\n---\n".join([d.get("content", "")[:1000] for d in docs])

        try:
            response = await self.llm.ainvoke(
                [
                    SystemMessage(content=FAITHFULNESS_PROMPT),
                    HumanMessage(content=f"文档:\n{docs_text}\n\n回答:\n{answer}"),
                ]
            )
            result = self._parse_json(extract_text(response))
            score = float(result.get("score", 0.5))
        except Exception:
            # If check fails, give a default moderate score
            score = 0.5

        # Below threshold: record Knowledge Gap
        if score < FAITHFULNESS_THRESHOLD:
            metadata["knowledge_gap"] = {
                "question": state.get("question", ""),
                "gap_type": "hallucination",
                "faithfulness_score": score,
            }

        return {**state, "faithfulness_score": score, "metadata": metadata}

    def _parse_json(self, content: str) -> dict:
        content = content.strip()
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*", "", content)
            content = re.sub(r"\s*```$", "", content)
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return {"score": 0.5}
