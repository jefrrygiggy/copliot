"""LangGraph StateGraph definition for the Agentic RAG workflow.

Flow:
  START → intent_analysis → {chat | clarification | retrieval}
  retrieval → document_grading → {pass → answer_generation → faithfulness_check → END
                                  | retry → query_rewrite → retrieval
                                  | fail  → fallback → END}
  chat → END
  clarification → END
"""

from __future__ import annotations

import logging

from langgraph.graph import END, StateGraph

from copilot.rag.nodes.action_executor import ActionExecutorNode
from copilot.rag.nodes.answer_generation import AnswerGenerationNode
from copilot.rag.nodes.chat import ChatNode
from copilot.rag.nodes.clarification import ClarificationNode
from copilot.rag.nodes.document_grading import DocumentGradingNode
from copilot.rag.nodes.faithfulness_check import FaithfulnessCheckNode
from copilot.rag.nodes.fallback import FallbackNode
from copilot.rag.nodes.intent_analysis import IntentAnalysisNode
from copilot.rag.nodes.query_rewrite import QueryRewriteNode
from copilot.rag.nodes.query_understanding import QueryUnderstandingNode
from copilot.rag.nodes.retrieval import RetrievalNode
from copilot.rag.state import AgentState

logger = logging.getLogger(__name__)

MAX_REWRITES = 2


def _create_checkpointer():
    """Try to create a RedisSaver checkpointer; fall back to None (no checkpointing).

    Note: RedisSaver requires async setup which is not yet fully wired.
    Disabled by default until async initialization is implemented.
    """
    # TODO: Enable when RedisSaver async init is properly handled
    # try:
    #     from langgraph.checkpoint.redis import RedisSaver
    #     from copilot.config import settings
    #     checkpointer = RedisSaver(redis_url=settings.REDIS_URL)
    #     logger.info("LangGraph checkpointer initialized (RedisSaver)")
    #     return checkpointer
    # except Exception as e:
    #     logger.warning("RedisSaver unavailable, running without checkpointing: %s", e)
    #     return None
    return None


def build_rag_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("intent_analysis", IntentAnalysisNode())
    graph.add_node("chat", ChatNode())
    graph.add_node("clarification", ClarificationNode())
    graph.add_node("query_understanding", QueryUnderstandingNode())
    graph.add_node("retrieval", RetrievalNode())
    graph.add_node("document_grading", DocumentGradingNode())
    graph.add_node("query_rewrite", QueryRewriteNode())
    graph.add_node("answer_generation", AnswerGenerationNode())
    graph.add_node("faithfulness_check", FaithfulnessCheckNode())
    graph.add_node("fallback", FallbackNode())
    graph.add_node("action_executor", ActionExecutorNode())

    # Set entry point
    graph.set_entry_point("intent_analysis")

    # Conditional routing: intent analysis → chat | clarification | retrieval | action_executor
    def route_by_intent(state: dict) -> str:
        intent = state.get("intent", "chat")
        if intent == "chat":
            return "chat"
        elif intent == "ambiguous":
            return "clarification"
        elif intent == "action_required":
            return "action_executor"
        return "retrieval"

    graph.add_conditional_edges(
        "intent_analysis",
        route_by_intent,
        {
            "chat": "chat",
            "clarification": "clarification",
            "retrieval": "query_understanding",
            "action_executor": "action_executor",
        },
    )

    graph.add_edge("query_understanding", "retrieval")

    # Chat, clarification, and action_executor end directly
    graph.add_edge("chat", END)
    graph.add_edge("clarification", END)
    graph.add_edge("action_executor", END)

    # Retrieval → document grading
    graph.add_edge("retrieval", "document_grading")

    # Conditional routing: grading → answer | rewrite | fallback
    def route_by_grading(state: dict) -> str:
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

    # Answer generation → faithfulness check
    graph.add_edge("answer_generation", "faithfulness_check")

    # Faithfulness → end
    graph.add_edge("faithfulness_check", END)

    # Fallback → end
    graph.add_edge("fallback", END)

    # Compile with optional checkpointer
    checkpointer = _create_checkpointer()
    compile_kwargs = {}
    if checkpointer:
        compile_kwargs["checkpointer"] = checkpointer

    return graph.compile(**compile_kwargs)


# Compiled graph instance
rag_graph = build_rag_graph()

# Expose checkpointer for callers that need to pass config with thread_id
rag_checkpointer = rag_graph.checkpointer if hasattr(rag_graph, "checkpointer") else None
