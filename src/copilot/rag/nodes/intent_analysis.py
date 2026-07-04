"""Intent analysis node — classifies user question as chat/knowledge/ambiguous."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from copilot.config import settings
from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm

INTENT_PROMPT = """你是一个意图分类器。分析用户问题，判断意图类型：

- chat: 闲聊、问候、通用对话（不涉及知识库查询）
- knowledge: 需要查询知识库获取信息的问题
- action_required: 用户请求执行某个操作（如上传文档、修改权限、查看知识缺口、运行评估、列出文档等）
- ambiguous: 问题不明确，需要用户澄清

只返回意图类型：chat / knowledge / action_required / ambiguous

示例：
"你好" → chat
"报销流程是什么" → knowledge
"怎么办" → ambiguous
"列出所有文档" → action_required
"帮我上传一个 PDF" → action_required
"查看知识缺口" → action_required
"运行评估" → action_required
"把这个文档的 ACL 改成 HR 部门可看" → action_required"""


class IntentAnalysisNode:
    """Classifies the user's intent to route through the appropriate branch."""

    def __init__(self) -> None:
        self.llm = get_chat_llm(temperature=0)

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        question = state.get("question", "")
        try:
            response = await self.llm.ainvoke(
                [
                    SystemMessage(content=INTENT_PROMPT),
                    HumanMessage(content=question),
                ]
            )
            intent = extract_text(response).strip().lower()
            if intent not in ("chat", "knowledge", "ambiguous", "action_required"):
                intent = "chat"  # default to chat
        except Exception:
            intent = "chat"  # default to chat on LLM failure

        return {**state, "intent": intent}
