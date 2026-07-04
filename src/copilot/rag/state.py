"""LangGraph AgentState for the Agentic RAG workflow."""

from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict):
    user_id: str
    session_id: str
    question: str
    rewritten_question: str
    intent: str  # chat, knowledge, ambiguous, action_required
    retrieved_docs: list[dict]  # [{id, score, content, source}]
    graded_docs: list[dict]
    answer: str
    faithfulness_score: float
    retry_count: int
    action_result: dict | None  # tool execution result for action_required intent
    metadata: dict[str, Any]
