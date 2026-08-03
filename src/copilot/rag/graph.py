"""LangGraph StateGraph definition for the Agentic RAG workflow.

Flow:
  START → intent_analysis → {chat | clarification | retrieval}
  retrieval → document_grading
    → {pass → answer_generation → answer_verification → faithfulness_check → END
       retry → query_rewrite → retrieval
       fail  → fallback → END}
  chat → END
  clarification → END
"""

from __future__ import annotations

import logging
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph

from copilot.rag.nodes.action_executor import ActionExecutorNode
from copilot.rag.nodes.answer_generation import AnswerGenerationNode
from copilot.rag.nodes.answer_verification import AnswerVerificationNode
from copilot.rag.nodes.chat import ChatNode
from copilot.rag.nodes.clarification import ClarificationNode
from copilot.rag.nodes.document_grading import DocumentGradingNode
from copilot.rag.nodes.faithfulness_check import FaithfulnessCheckNode
from copilot.rag.nodes.fallback import FallbackNode
from copilot.rag.nodes.intent_analysis import IntentAnalysisNode
from copilot.rag.nodes.query_rewrite import MAX_REWRITES, QueryRewriteNode
from copilot.rag.nodes.retrieval import RetrievalNode
from copilot.rag.state import AgentState

logger = logging.getLogger(__name__)

def build_rag_graph(checkpointer: Any = None) -> Any:
    # LangGraph nodes intentionally exchange partial dict patches, while the
    # third-party generic currently expects exact AgentState call signatures.
    # Keep the untyped boundary local rather than weakening node/application
    # types throughout the project.
    graph: Any = StateGraph(AgentState)

    # Add nodes
    graph.add_node("intent_analysis", IntentAnalysisNode())
    graph.add_node("chat", ChatNode())
    graph.add_node("clarification", ClarificationNode())
    graph.add_node("retrieval", RetrievalNode())
    graph.add_node("document_grading", DocumentGradingNode())
    graph.add_node("query_rewrite", QueryRewriteNode())
    graph.add_node("answer_generation", AnswerGenerationNode())
    graph.add_node("faithfulness_check", FaithfulnessCheckNode())
    graph.add_node("fallback", FallbackNode())
    graph.add_node("action_executor", ActionExecutorNode())
    graph.add_node("answer_verification", AnswerVerificationNode())

    # Set entry point
    graph.set_entry_point("intent_analysis")

    # Conditional routing: intent analysis → chat | clarification | retrieval | action_executor
    def route_by_intent(state: dict[str, Any]) -> str:
        intent = state.get("intent", "chat")
        return {
            "chat": "chat",
            "ambiguous": "clarification",
            "action_required": "action_executor",
        }.get(intent, "retrieval")

    graph.add_conditional_edges(
        "intent_analysis",
        route_by_intent,
        {
            "chat": "chat",
            "clarification": "clarification",
            "retrieval": "retrieval",
            "action_executor": "action_executor",
        },
    )

    # Chat, clarification, and action_executor end directly
    graph.add_edge("chat", END)
    graph.add_edge("clarification", END)
    graph.add_edge("action_executor", END)

    # Retrieval → document grading
    graph.add_edge("retrieval", "document_grading")

    # Conditional routing: grading → answer | rewrite | fallback
    def route_by_grading(state: dict[str, Any]) -> str:
        if state.get("graded_docs"):
            return "answer_generation"
        retry_count = state.get("retry_count", 0)
        if retry_count >= MAX_REWRITES:
            return "fallback"
        return "query_rewrite"

    graph.add_conditional_edges(
        "document_grading",
        route_by_grading,
        {
            "answer_generation": "answer_generation",
            "query_rewrite": "query_rewrite",
            "fallback": "fallback",
        },
    )

    # Query rewrite → retrieval (loop)
    graph.add_edge("query_rewrite", "retrieval")

    # Answer generation → answer verification (NEW)
    graph.add_edge("answer_generation", "answer_verification")

    # answer_verification returns either a plain dict (continue) or a
    # Command(goto="answer_generation") (regenerate).  LangGraph follows the
    # Command goto immediately when it is returned by the node; otherwise it
    # falls through to the static edge below.
    graph.add_edge("answer_verification", "faithfulness_check")

    # Faithfulness → end
    graph.add_edge("faithfulness_check", END)

    # Fallback → end
    graph.add_edge("fallback", END)

    return graph.compile(checkpointer=checkpointer)


_checkpointer: Any = InMemorySaver()
rag_graph = build_rag_graph(_checkpointer)
rag_checkpointer = _checkpointer


async def initialize_rag_checkpointer(redis_url: str) -> bool:
    """Install a durable Redis checkpointer, with in-memory continuity fallback."""
    global _checkpointer, rag_graph, rag_checkpointer
    try:
        from langgraph.checkpoint.redis.aio import AsyncRedisSaver

        saver = AsyncRedisSaver(redis_url=redis_url)
        await saver.__aenter__()
        _checkpointer = saver
        rag_checkpointer = saver
        rag_graph = build_rag_graph(saver)
        logger.info("Redis LangGraph checkpointer initialized")
        return True
    except Exception:
        logger.warning(
            "Redis LangGraph checkpointer unavailable; using process memory",
            exc_info=True,
        )
        _checkpointer = InMemorySaver()
        rag_checkpointer = _checkpointer
        rag_graph = build_rag_graph(_checkpointer)
        return False


async def close_rag_checkpointer() -> None:
    if hasattr(_checkpointer, "__aexit__"):
        await _checkpointer.__aexit__(None, None, None)
