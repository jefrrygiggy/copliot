"""Intent analysis node — zero-LLM rule classification for graph routing."""

from __future__ import annotations

from typing import Any

_ACTION_PHRASES = (
    "上传文档",
    "删除文档",
    "修改权限",
    "设置权限",
    "列出所有文档",
    "查看知识缺口",
    "运行评估",
    "创建用户",
    "修改密码",
)
_AMBIGUOUS_EXACT = {
    "",
    "怎么办",
    "怎么弄",
    "那个规定",
    "那个流程",
    "你知道的",
}
_AMBIGUOUS_MARKERS = ("那个什么", "你懂的", "说不清", "忘了叫什么")
_CHAT_EXACT = {
    "你好",
    "您好",
    "嗨",
    "hello",
    "hi",
    "谢谢",
    "感谢",
    "再见",
}


def classify_intent_by_rule(question: str) -> str:
    """Classify common enterprise intents deterministically.

    The assistant is knowledge-first, so an otherwise well-formed question
    defaults to ``knowledge``. This removes one serial LLM round trip from
    every RAG request and makes routing reproducible.
    """
    normalized = " ".join(question.strip().lower().split())
    compact = normalized.rstrip("。！？!? ")
    if compact in _AMBIGUOUS_EXACT or any(
        marker in compact for marker in _AMBIGUOUS_MARKERS
    ):
        return "ambiguous"
    if any(phrase in compact for phrase in _ACTION_PHRASES):
        return "action_required"
    if compact in _CHAT_EXACT:
        return "chat"
    return "knowledge"


class IntentAnalysisNode:
    """Classifies the user's intent to route through the appropriate branch."""

    def __init__(self) -> None:
        pass

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        question = state.get("question", "")
        forced_intent = state.get("metadata", {}).get("forced_intent")
        intent = (
            forced_intent
            if forced_intent in {"knowledge", "chat", "ambiguous", "action_required"}
            else classify_intent_by_rule(question)
        )
        return {**state, "intent": intent}
