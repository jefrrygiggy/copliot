"""Clarification node — handles ambiguous questions by asking for clarification."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm

CLARIFICATION_PROMPT = """用户的问题不明确。请生成一个澄清问题，列出可能的意图。

示例：
用户："报销怎么办"
回复："请问您想了解：\n1. 差旅报销\n2. 采购报销\n3. 招待费报销" """


class ClarificationNode:
    def __init__(self) -> None:
        self.llm = get_chat_llm(temperature=0.3)

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self.llm.ainvoke(
                [
                    SystemMessage(content=CLARIFICATION_PROMPT),
                    HumanMessage(content=state.get("question", "")),
                ]
            )
            answer = extract_text(response)
        except Exception:
            answer = "您的问题不太明确，请提供更详细的信息以便我更好地帮助您。"
        return {**state, "answer": answer, "faithfulness_score": 1.0}
