"""Fallback node — triggered when retrieval fails after max retries."""

from __future__ import annotations

from typing import Any

FALLBACK_ANSWER = (
    "知识库当前未覆盖这个问题，我不能基于常识推测或编造答案。"
    "请补充相关权威文档，或提供更具体的公司制度、政策或流程范围后重试。"
)


class FallbackNode:
    def __init__(self) -> None:
        pass

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        # Record Knowledge Gap
        metadata = state.get("metadata", {})
        metadata["knowledge_gap"] = {
            "question": state.get("question", ""),
            "gap_type": "no_result",
        }

        return {
            **state,
            "answer": FALLBACK_ANSWER,
            "faithfulness_score": 0.0,
            "metadata": metadata,
        }
