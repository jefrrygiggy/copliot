"""Regression tests for the resume-level architecture contracts."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

from copilot.rag.engines.langgraph_engine import LangGraphRAGEngine
from copilot.rag.orchestrator import HIGH_ACCURACY


class _Graph:
    def __init__(self) -> None:
        self.config: dict[str, Any] | None = None
        self.state: dict[str, Any] | None = None

    async def ainvoke(
        self, state: dict[str, Any], config: dict[str, Any]
    ) -> dict[str, Any]:
        self.state = state
        self.config = config
        return {
            **state,
            "intent": "knowledge",
            "answer": "grounded",
            "metadata": state["metadata"],
            "retrieved_docs": [],
            "graded_docs": [],
            "faithfulness_score": 1.0,
        }


async def test_langgraph_engine_routes_with_all_rule_dimensions() -> None:
    graph = _Graph()
    with patch("copilot.rag.graph.rag_graph", graph), patch(
        "copilot.rag.graph.rag_checkpointer", object()
    ), patch(
        "copilot.rag.engines.langgraph_engine.orchestrator.select_strategy",
        return_value=HIGH_ACCURACY,
    ) as select_strategy:
        engine = LangGraphRAGEngine()
        result = await engine.query(
            "请综合分析新旧制度的区别和风险",
            "employee-1",
            "session-1",
            tenant_id="tenant-1",
            latency_budget="unlimited",
        )

    kwargs = select_strategy.call_args.kwargs
    assert kwargs["intent"] == "knowledge"
    assert kwargs["complexity"] == "complex"
    assert kwargs["latency_budget"] == "unlimited"
    assert graph.config == {
        "configurable": {"thread_id": "tenant-1:employee-1:session-1"}
    }
    assert graph.state is not None
    assert graph.state["metadata"]["routing"]["zero_llm"] is True
    assert result.metadata["rag_strategy"] == "high_accuracy"
