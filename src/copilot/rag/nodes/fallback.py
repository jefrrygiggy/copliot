"""Fallback node — triggered when retrieval fails after max retries."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from copilot.infrastructure.langchain.llm import get_chat_llm
from copilot.rag.failure_handlers import safe_generate

FALLBACK_PROMPT = "你是企业知识助手。抱歉，知识库中未找到相关内容。请根据你的常识尝试回答，并明确说明这不是基于知识库的回答。"


class FallbackNode:
    def __init__(self) -> None:
        self.llm = get_chat_llm(temperature=0.3)

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        messages = [
            SystemMessage(content=FALLBACK_PROMPT),
            HumanMessage(content=state.get("question", "")),
        ]
        answer = await safe_generate(messages, max_retries=1)

        # Record Knowledge Gap
        metadata = state.get("metadata", {})
        metadata["knowledge_gap"] = {
            "question": state.get("question", ""),
            "gap_type": "no_result",
        }

        return {
            **state,
            "answer": answer,
            "faithfulness_score": 0.0,
            "metadata": metadata,
        }
