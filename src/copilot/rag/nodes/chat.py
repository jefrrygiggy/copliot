"""Chat node — handles non-knowledge questions (greetings, chitchat)."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm

CHAT_PROMPT = "你是一个友好的企业知识助手。请简洁地回答用户的闲聊问题。"


class ChatNode:
    def __init__(self) -> None:
        self.llm = get_chat_llm(temperature=0.7, streaming=True)

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self.llm.ainvoke(
                [
                    SystemMessage(content=CHAT_PROMPT),
                    HumanMessage(content=state.get("question", "")),
                ]
            )
            answer = extract_text(response)
        except Exception:
            answer = "你好！我是企业知识助手。有什么可以帮您？"
        return {**state, "answer": answer, "faithfulness_score": 1.0}
