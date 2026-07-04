"""Query rewrite node — improves question for better retrieval (max 2 retries)."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm

REWRITE_PROMPT = """你是一个查询改写专家。将用户的模糊或简短问题改写为更精确、更有利于检索的查询。

要求：
- 保留原始问题的核心意图
- 补充专业术语和关键词
- 使问题更具体明确

示例：
"怎么报销" → "员工差旅报销申请流程和审批要求"
"请假" → "员工请假申请流程、审批节点和注意事项"

只返回改写后的问题，不要其他内容。"""

MAX_REWRITES = 2


class QueryRewriteNode:
    def __init__(self) -> None:
        self.llm = get_chat_llm(temperature=0.3)

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        retry_count = state.get("retry_count", 0) + 1

        # Over the max retry, do not rewrite further
        if retry_count > MAX_REWRITES:
            return {**state, "retry_count": retry_count, "rewritten_question": state.get("question", "")}

        try:
            response = await self.llm.ainvoke(
                [
                    SystemMessage(content=REWRITE_PROMPT),
                    HumanMessage(content=state.get("question", "")),
                ]
            )
            rewritten = extract_text(response).strip()
        except Exception:
            rewritten = state.get("question", "")

        return {**state, "rewritten_question": rewritten, "retry_count": retry_count}
