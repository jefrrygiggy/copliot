"""Contract tests proving that RAG engines forward provider tokens as produced."""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

import pytest

from copilot.multi_agent.engine import MultiAgentEngine
from copilot.rag.engines.base import RAGResult
from copilot.rag.engines.llamaindex_engine import LlamaIndexRAGEngine

pytestmark = pytest.mark.asyncio


class _StreamingResponse:
    source_nodes: list[Any] = []

    def __init__(self) -> None:
        self.allow_second = asyncio.Event()
        self.completed = False

    async def async_response_gen(self):
        yield "first"
        await self.allow_second.wait()
        yield "second"
        self.completed = True


class _QueryEngine:
    def __init__(self, response: _StreamingResponse) -> None:
        self.response = response

    async def aquery(self, question: str) -> _StreamingResponse:
        assert question == "question"
        return self.response


async def test_llamaindex_forwards_first_token_before_generation_completes(monkeypatch) -> None:
    response = _StreamingResponse()
    captured: dict[str, Any] = {}

    def build_query_engine(**kwargs: Any) -> _QueryEngine:
        captured.update(kwargs)
        return _QueryEngine(response)

    monkeypatch.setattr(
        "copilot.infrastructure.llamaindex.query_engine.build_query_engine",
        build_query_engine,
    )
    stream = LlamaIndexRAGEngine().stream_query("question", "user", "session")

    assert (await stream.__anext__()).type == "step"
    assert (await stream.__anext__()).type == "step"
    first = await stream.__anext__()
    assert first.type == "token"
    assert first.data["content"] == "first"
    assert response.completed is False
    assert captured["streaming"] is True

    response.allow_second.set()
    remaining = [event async for event in stream]
    assert [event.data.get("content") for event in remaining if event.type == "token"] == ["second"]
    assert remaining[-1].type == "done"
    assert response.completed is True


async def test_multi_agent_forwards_tagged_synthesis_tokens(monkeypatch) -> None:
    engine = MultiAgentEngine()
    route_calls = 0

    async def complex_route(state: dict[str, Any]) -> dict[str, Any]:
        nonlocal route_calls
        route_calls += 1
        return {**state, "metadata": {"complexity": "complex"}}

    async def fake_query_multi_agent(**kwargs: Any) -> RAGResult:
        handler = kwargs["callbacks"][0]
        run_id = uuid4()
        await handler.on_chat_model_start({}, [], run_id=run_id, tags=["final_synthesis"])
        await handler.on_llm_new_token("first", run_id=run_id)
        await asyncio.sleep(0)
        await handler.on_llm_new_token("second", run_id=run_id)
        await handler.on_llm_end(None, run_id=run_id)
        return RAGResult(answer="firstsecond", engine="multi_agent")

    monkeypatch.setattr(engine, "router", complex_route)
    monkeypatch.setattr(engine, "_query_multi_agent", fake_query_multi_agent)

    events = [event async for event in engine.stream_query("question", "user", "session")]
    tokens = [event.data["content"] for event in events if event.type == "token"]
    assert tokens == ["first", "second"]
    assert route_calls == 1
    assert not any(event.type == "replace" for event in events)
    assert events[-1].type == "done"
