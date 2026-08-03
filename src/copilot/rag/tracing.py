"""Lightweight in-memory RAG tracing.

The first implementation keeps traces in process memory so debugging works
without adding migrations. A database-backed repository can later persist the
same serialized structure.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4


@dataclass
class RAGTraceStep:
    name: str
    input: dict[str, Any] = field(default_factory=dict)
    output: dict[str, Any] = field(default_factory=dict)
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    latency_ms: float = 0.0
    error: str | None = None


@dataclass
class RAGTrace:
    trace_id: str
    user_id: str
    session_id: str
    question: str
    engine: str
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    total_latency_ms: float = 0.0
    steps: list[RAGTraceStep] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "question": self.question,
            "engine": self.engine,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "total_latency_ms": self.total_latency_ms,
            "steps": [
                {
                    "name": step.name,
                    "input": step.input,
                    "output": step.output,
                    "started_at": step.started_at,
                    "ended_at": step.ended_at,
                    "latency_ms": step.latency_ms,
                    "error": step.error,
                }
                for step in self.steps
            ],
        }


_TRACE_STORE: dict[str, RAGTrace] = {}


async def persist_trace(trace: RAGTrace) -> None:
    """Store trace in Redis with 24h TTL."""
    try:
        import json

        from copilot.infrastructure.redis.client import redis_client
        await redis_client.client.set(
            f"rag:trace:{trace.trace_id}",
            json.dumps(trace.to_dict()),
            ex=86400,
        )
        # Also add to the recent traces list
        await redis_client.client.lpush("rag:traces:recent", trace.trace_id)
        await redis_client.client.ltrim("rag:traces:recent", 0, 499)
        await redis_client.client.expire("rag:traces:recent", 86400)
    except Exception:
        pass


class RAGTraceCollector:
    def __init__(self, user_id: str, session_id: str, question: str, engine: str) -> None:
        self.trace = RAGTrace(
            trace_id=str(uuid4()),
            user_id=user_id,
            session_id=session_id,
            question=question,
            engine=engine,
        )

    @property
    def trace_id(self) -> str:
        return self.trace.trace_id

    @contextmanager
    def step(self, name: str, input_data: dict[str, Any] | None = None):
        step = RAGTraceStep(name=name, input=_safe_payload(input_data or {}))
        self.trace.steps.append(step)
        try:
            yield step
        except Exception as exc:
            step.error = str(exc)
            raise
        finally:
            step.ended_at = time.time()
            step.latency_ms = round((step.ended_at - step.started_at) * 1000, 2)

    def finish(self) -> None:
        self.trace.ended_at = time.time()
        self.trace.total_latency_ms = round((self.trace.ended_at - self.trace.started_at) * 1000, 2)
        _TRACE_STORE[self.trace.trace_id] = self.trace
        # Persist to Redis (best-effort)
        try:
            import asyncio
            loop = asyncio.get_running_loop()
            loop.create_task(persist_trace(self.trace))
        except Exception:
            pass


def get_trace(trace_id: str) -> dict[str, Any] | None:
    trace = _TRACE_STORE.get(trace_id)
    return trace.to_dict() if trace else None


def list_traces(session_id: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
    traces = list(_TRACE_STORE.values())
    if session_id:
        traces = [trace for trace in traces if trace.session_id == session_id]
    traces.sort(key=lambda trace: trace.started_at, reverse=True)
    return [trace.to_dict() for trace in traces[:limit]]


async def get_trace_async(trace_id: str) -> dict[str, Any] | None:
    trace = _TRACE_STORE.get(trace_id)
    if trace:
        return trace.to_dict()
    # Try Redis
    try:
        import json

        from copilot.infrastructure.redis.client import redis_client
        data = await redis_client.client.get(f"rag:trace:{trace_id}")
        if data:
            return json.loads(data)
    except Exception:
        pass
    return None


async def list_traces_async(session_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
    # Combine in-memory + Redis
    traces = [t.to_dict() for t in _TRACE_STORE.values()]

    try:
        import json

        from copilot.infrastructure.redis.client import redis_client
        recent_ids = await redis_client.client.lrange("rag:traces:recent", 0, limit - 1)
        memory_ids = {t.get("trace_id") for t in traces}
        for tid in recent_ids:
            if tid not in memory_ids:
                data = await redis_client.client.get(f"rag:trace:{tid}")
                if data:
                    traces.append(json.loads(data))
    except Exception:
        pass

    if session_id:
        traces = [t for t in traces if t.get("session_id") == session_id]
    traces.sort(key=lambda t: t.get("started_at", 0), reverse=True)
    return traces[:limit]


def _safe_payload(payload: dict[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, str):
            safe[key] = value[:500]
        elif isinstance(value, list):
            safe[key] = value[:20]
        elif isinstance(value, dict):
            safe[key] = _safe_payload(value)
        else:
            safe[key] = value
    return safe
