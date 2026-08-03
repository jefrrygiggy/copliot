"""LangGraph AgentState for the Agentic RAG workflow."""

from __future__ import annotations

from typing import Any, NotRequired, TypedDict


class AgentState(TypedDict):
    user_id: str
    session_id: str
    question: str
    rewritten_question: str
    intent: str  # chat, knowledge, ambiguous, action_required
    retrieved_docs: list[dict[str, Any]]  # [{id, score, content, source}]
    graded_docs: list[dict[str, Any]]
    answer: str
    faithfulness_score: float
    retry_count: int
    action_result: dict[str, Any] | None  # tool execution result for action_required intent
    # ACL snapshot resolved at the retrieval boundary. None -> admin/no filter;
    # [] -> access to nothing; [ids] -> the explicit accessible set. Carried
    # forward so the answer_generation node can re-filter cited docs against the
    # principal's ACL without a second DB hit (final Context Guard).
    accessible_document_ids: NotRequired[list[str] | None]
    metadata: dict[str, Any]
