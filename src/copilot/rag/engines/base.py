"""RAGEngine protocol and result types."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class RAGResult:
    """Unified result returned by any RAG engine."""

    answer: str
    sources: list[dict] = field(default_factory=list)
    faithfulness_score: float = 1.0
    metadata: dict = field(default_factory=dict)
    engine: str = ""  # "langgraph" or "llamaindex"
    trace_id: str | None = None


@dataclass
class RAGStreamEvent:
    """Structured event emitted during RAG streaming."""

    type: str
    data: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class RAGEngine(Protocol):
    """Protocol that both LangGraph and LlamaIndex engines implement."""

    async def query(
        self,
        question: str,
        user_id: str,
        session_id: str,
        strategy_name: str | None = None,
        *,
        tenant_id: str = "default",
        acl_fingerprint: str = "default",
        corpus_version: str | None = None,
        security_context_snapshot: dict[str, Any] | None = None,
        latency_budget: str = "normal",
    ) -> RAGResult:
        """Run the RAG pipeline and return an answer with sources."""
        ...

    async def stream_query(
        self,
        question: str,
        user_id: str,
        session_id: str,
        strategy_name: str | None = None,
        *,
        tenant_id: str = "default",
        acl_fingerprint: str = "default",
        corpus_version: str | None = None,
        security_context_snapshot: dict[str, Any] | None = None,
        latency_budget: str = "normal",
    ) -> AsyncIterator[RAGStreamEvent]:
        """Run the RAG pipeline and emit structured streaming events."""
        ...
