"""Capability router — selects fast RAG or the appropriate expert path."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm
from copilot.multi_agent.capabilities import canonical_agent_name

ROUTE_PROMPT = """判断用户请求应该进入哪条执行路径。只返回一个词：
rag_fast / ops / quality / multi_agent。

- rag_fast：单一知识问答、闲聊或澄清
- ops：单一知识库操作，例如列文档、查文档详情、上传文档、修改权限、解决知识缺口
- quality：单一评测、指标统计或知识缺口分析
- multi_agent：需要多个角色、多步骤协作，或操作后还要验证/分析结果

不要把单一操作或单一统计任务分到 rag_fast。

用户请求：{question}"""

_OPS_WORDS = (
    "列出文档",
    "文档列表",
    "查看文档",
    "文档详情",
    "上传文档",
    "删除文档",
    "修改权限",
    "更新权限",
    "权限改",
    "解决知识缺口",
)
_QUALITY_WORDS = (
    "统计知识缺口",
    "知识缺口统计",
    "运行评测",
    "执行评测",
    "评测结果",
    "数据概览",
    "指标统计",
)
_MULTI_STEP_WORDS = (
    "并检查",
    "并确认",
    "然后",
    "再分析",
    "再验证",
    "对比",
    "综合",
    "调研",
)


def classify_route_by_rule(question: str) -> str:
    """Fail-safe capability routing when the LLM route is unavailable."""
    normalized = " ".join(question.lower().split())
    if any(word in normalized for word in _MULTI_STEP_WORDS):
        return "multi_agent"
    if any(word in normalized for word in _QUALITY_WORDS):
        return "quality"
    if any(word in normalized for word in _OPS_WORDS):
        return "ops"
    return "rag_fast"


class ComplexityRouter:
    """Backward-compatible name for the request capability router."""

    def __init__(self) -> None:
        self.llm = get_chat_llm(temperature=0)

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        question = state.get("question", "")
        try:
            resp = await self.llm.ainvoke(
                [
                    SystemMessage(content=ROUTE_PROMPT.format(question=question)),
                    HumanMessage(content=question),
                ]
            )
            verdict = extract_text(resp).strip().lower()
            route = canonical_agent_name(verdict)
            if route not in {"rag_fast", "ops", "quality", "multi_agent"}:
                route = classify_route_by_rule(question)
        except Exception:
            route = classify_route_by_rule(question)

        complexity = "complex" if route == "multi_agent" else "simple"
        return {
            **state,
            "metadata": {
                **state.get("metadata", {}),
                "entry_route": route,
                "complexity": complexity,
            },
        }


def route_by_complexity(state: dict[str, Any]) -> str:
    metadata = state.get("metadata", {})
    route = metadata.get("entry_route")
    if canonical_agent_name(str(route)) in {"ops", "quality", "multi_agent"}:
        return "multi_agent"
    return "multi_agent" if metadata.get("complexity") == "complex" else "rag_fast"
