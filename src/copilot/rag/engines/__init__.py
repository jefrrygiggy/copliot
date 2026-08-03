"""RAG engine factory — returns the configured engine (LangGraph or LlamaIndex)."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from copilot.rag.engines.base import RAGEngine

_engine: RAGEngine | None = None


def get_rag_engine() -> RAGEngine:
    """Return the singleton RAG engine based on ``settings.RAG_ENGINE``."""
    global _engine
    if _engine is not None:
        return _engine

    from copilot.config import settings

    provider = (settings.RAG_ENGINE or "langgraph").lower()

    if provider == "multi_agent":
        from copilot.multi_agent.engine import MultiAgentEngine

        _engine = MultiAgentEngine()
        return _engine

    if provider == "llamaindex":
        from copilot.rag.engines.llamaindex_engine import LlamaIndexRAGEngine

        _engine = LlamaIndexRAGEngine()
    else:
        from copilot.rag.engines.langgraph_engine import LangGraphRAGEngine

        _engine = LangGraphRAGEngine()

    return _engine
