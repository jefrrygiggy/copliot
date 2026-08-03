"""Regression tests for RAG cache key ACL/tenant/strategy/corpus isolation.

Covers requirement 4 of phase 1 (Security): two SecurityContexts with
different ``accessible_document_ids`` (or roles / admin flag) must produce
different cache keys, and an entry written under one ACL fingerprint must be a
cache miss for a different fingerprint. The fingerprint-in-key IS the
authorization decision, so a cache hit never bypasses a fresh authorization
check.

These tests mock ``redis_client`` so no live Redis is required. They do NOT
depend on the shared DB conftest; an explicit ``autouse=False`` session
isolation is used so this file can be run standalone without the repo-wide
DB fixtures.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from copilot.domain.auth.value_objects import SecurityContext
from copilot.rag.cache import (
    build_cache_key,
    get_cached_result,
    set_cached_result,
)


def _ctx(
    *,
    user_id: str = "user-a",
    tenant_id: str = "default",
    accessible_document_ids: tuple[str, ...] = ("doc1", "doc2"),
    roles: tuple[str, ...] = ("viewer",),
    is_admin: bool = False,
) -> SecurityContext:
    return SecurityContext(
        user_id=user_id,
        tenant_id=tenant_id,
        accessible_document_ids=accessible_document_ids,
        roles=roles,
        is_admin=is_admin,
    )


class _FakeRedis:
    """Minimal in-memory async redis substitute keyed by full key string."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self.get = AsyncMock(side_effect=self._get)
        self.set = AsyncMock(side_effect=self._set)

    async def _get(self, key: str) -> str | None:
        return self.store.get(key)

    async def _set(self, key: str, value: str, ex: int | None = None) -> None:
        self.store[key] = value


@pytest.fixture
def fake_redis() -> _FakeRedis:
    fake = _FakeRedis()
    with patch("copilot.rag.cache.redis_client") as mock_client:
        mock_client.client = fake
        yield fake


class TestBuildCacheKeyShape:
    def test_full_versioned_key_layout(self) -> None:
        key = build_cache_key(
            "什么是差旅报销？",
            tenant_id="tenant-1",
            acl_fingerprint="abcd1234abcd1234",
            corpus_version="7",
            strategy="standard",
        )
        # rag:cache:{version}:{tenant}:{fp}:{corpus}:{strategy}:{qhash}
        assert key.startswith("rag:cache:v3:tenant-1:abcd1234abcd1234:7:standard:")
        # question hash is the final 16-hex segment
        suffix = key.rsplit(":", 1)[-1]
        assert len(suffix) == 16
        int(suffix, 16)  # is hex

    def test_version_bump_changes_key(self) -> None:
        from copilot.rag import cache as cache_mod

        k = build_cache_key("q", tenant_id="t", acl_fingerprint="f", strategy="s")
        assert ":v3:" in k
        assert cache_mod.CACHE_KEY_VERSION == "v3"

    def test_question_normalization(self) -> None:
        k1 = build_cache_key("  Hello WORLD  ", tenant_id="t", acl_fingerprint="f", strategy="s")
        k2 = build_cache_key("hello world", tenant_id="t", acl_fingerprint="f", strategy="s")
        assert k1 == k2

    def test_corpus_version_default_when_settings_absent(self) -> None:
        # Force settings to not expose RAG_CORPUS_VERSION -> default "1".
        from copilot.rag import cache as cache_mod

        with patch.object(cache_mod, "_resolve_corpus_version", return_value="1"):
            key = build_cache_key(
                "q",
                tenant_id="t",
                acl_fingerprint="f",
                corpus_version=None,
                strategy="s",
            )
        assert ":1:s:" in key


class TestACLFingerprintIsolation:
    def test_different_accessible_documents_yield_different_keys(self) -> None:
        ctx_a = _ctx(accessible_document_ids=("doc1", "doc2"))
        ctx_b = _ctx(accessible_document_ids=("doc1", "doc3"))
        assert ctx_a.acl_fingerprint() != ctx_b.acl_fingerprint()

        key_a = build_cache_key(
            "question", tenant_id="default", acl_fingerprint=ctx_a.acl_fingerprint(), strategy="standard"
        )
        key_b = build_cache_key(
            "question", tenant_id="default", acl_fingerprint=ctx_b.acl_fingerprint(), strategy="standard"
        )
        assert key_a != key_b

    def test_admin_vs_non_admin_differ(self) -> None:
        ctx_user = _ctx(is_admin=False)
        ctx_admin = _ctx(is_admin=True, user_id="user-a")
        assert ctx_user.acl_fingerprint() != ctx_admin.acl_fingerprint()

        key_user = build_cache_key("q", tenant_id="t", acl_fingerprint=ctx_user.acl_fingerprint(), strategy="s")
        key_admin = build_cache_key("q", tenant_id="t", acl_fingerprint=ctx_admin.acl_fingerprint(), strategy="s")
        assert key_user != key_admin

    def test_different_roles_yield_different_keys(self) -> None:
        ctx_viewer = _ctx(roles=("viewer",))
        ctx_editor = _ctx(roles=("editor",))
        assert ctx_viewer.acl_fingerprint() != ctx_editor.acl_fingerprint()


class TestTenantIsolation:
    def test_different_tenants_yield_different_keys(self) -> None:
        fp = _ctx().acl_fingerprint()
        key_t1 = build_cache_key("q", tenant_id="tenant-1", acl_fingerprint=fp, strategy="s")
        key_t2 = build_cache_key("q", tenant_id="tenant-2", acl_fingerprint=fp, strategy="s")
        assert key_t1 != key_t2


class TestStrategyIsolation:
    def test_different_strategies_yield_different_keys(self) -> None:
        fp = _ctx().acl_fingerprint()
        key_std = build_cache_key("q", tenant_id="t", acl_fingerprint=fp, strategy="standard")
        key_ha = build_cache_key("q", tenant_id="t", acl_fingerprint=fp, strategy="high_accuracy")
        assert key_std != key_ha


class TestCacheHitMissIsolation:
    """A cached entry written under fingerprint A must be a miss for B."""

    @pytest.mark.asyncio
    async def test_write_under_fp_a_is_miss_for_fp_b(self, fake_redis: _FakeRedis) -> None:
        question = "How do I submit an expense report?"
        fp_a = _ctx(accessible_document_ids=("doc1", "doc2")).acl_fingerprint()
        fp_b = _ctx(accessible_document_ids=("doc1", "doc3")).acl_fingerprint()
        assert fp_a != fp_b

        payload = {"answer": "A", "sources": [], "faithfulness_score": 1.0}
        await set_cached_result(
            question, payload, tenant_id="default", acl_fingerprint=fp_a, strategy="standard"
        )

        # Same tenant + strategy + question but DIFFERENT fingerprint -> miss.
        hit = await get_cached_result(
            question, tenant_id="default", acl_fingerprint=fp_b, strategy="standard"
        )
        assert hit is None

        # Same fingerprint -> hit, and the payload is intact.
        hit = await get_cached_result(
            question, tenant_id="default", acl_fingerprint=fp_a, strategy="standard"
        )
        assert hit is not None
        assert hit["answer"] == "A"

    @pytest.mark.asyncio
    async def test_different_tenant_is_miss_even_same_fingerprint(self, fake_redis: _FakeRedis) -> None:
        question = "shared question?"
        fp = _ctx().acl_fingerprint()
        await set_cached_result(
            question, {"answer": "x"}, tenant_id="tenant-1", acl_fingerprint=fp, strategy="standard"
        )
        hit = await get_cached_result(
            question, tenant_id="tenant-2", acl_fingerprint=fp, strategy="standard"
        )
        assert hit is None

    @pytest.mark.asyncio
    async def test_different_strategy_is_miss(self, fake_redis: _FakeRedis) -> None:
        question = "shared question?"
        fp = _ctx().acl_fingerprint()
        await set_cached_result(
            question, {"answer": "x"}, tenant_id="t", acl_fingerprint=fp, strategy="standard"
        )
        hit = await get_cached_result(
            question, tenant_id="t", acl_fingerprint=fp, strategy="low_latency"
        )
        assert hit is None

    @pytest.mark.asyncio
    async def test_corpus_version_change_invalidates(self, fake_redis: _FakeRedis) -> None:
        question = "q"
        fp = _ctx().acl_fingerprint()
        # Write under corpus version "1".
        with patch("copilot.rag.cache._resolve_corpus_version", return_value="1"):
            await set_cached_result(question, {"answer": "x"}, tenant_id="t", acl_fingerprint=fp, strategy="s")
            hit_v1 = await get_cached_result(question, tenant_id="t", acl_fingerprint=fp, strategy="s")
        assert hit_v1 is not None

        # Bump corpus version -> the old entry is now unreachable (different key).
        with patch("copilot.rag.cache._resolve_corpus_version", return_value="2"):
            hit_v2 = await get_cached_result(question, tenant_id="t", acl_fingerprint=fp, strategy="s")
        assert hit_v2 is None


class TestCacheFailureSafety:
    """Cache failures must never raise into the request path."""

    @pytest.mark.asyncio
    async def test_get_returns_none_on_redis_error(self) -> None:
        broken = AsyncMock()
        broken.get = AsyncMock(side_effect=RuntimeError("redis down"))
        with patch("copilot.rag.cache.redis_client") as mock_client:
            mock_client.client = broken
            result = await get_cached_result("q", tenant_id="t", acl_fingerprint="f", strategy="s")
        assert result is None

    @pytest.mark.asyncio
    async def test_set_swallows_redis_error(self) -> None:
        broken = AsyncMock()
        broken.set = AsyncMock(side_effect=RuntimeError("redis down"))
        with patch("copilot.rag.cache.redis_client") as mock_client:
            mock_client.client = broken
            # Must not raise.
            await set_cached_result("q", {"answer": "x"}, tenant_id="t", acl_fingerprint="f", strategy="s")


class TestEngineAuthContextPassthrough:
    """The engine forwards tenant_id + acl_fingerprint into the cache calls."""

    @pytest.mark.asyncio
    async def test_query_passes_auth_context_to_cache(self, fake_redis: _FakeRedis) -> None:
        from copilot.rag.engines.langgraph_engine import LangGraphRAGEngine

        # Use a use_cache=True strategy so cache read/write fire. Stub the
        # heavy graph invocation so we isolate cache behaviour only.
        fp = _ctx().acl_fingerprint()

        captured_get: dict[str, Any] = {}
        captured_set: dict[str, Any] = {}

        async def fake_get_cached_result(question, *, tenant_id, acl_fingerprint, strategy):
            captured_get.update(
                {"tenant_id": tenant_id, "acl_fingerprint": acl_fingerprint, "strategy": strategy}
            )
            return None

        async def fake_set_cached_result(question, result, *, tenant_id, acl_fingerprint, strategy):
            captured_set.update(
                {"tenant_id": tenant_id, "acl_fingerprint": acl_fingerprint, "strategy": strategy}
            )

        with (
            patch("copilot.rag.engines.langgraph_engine.get_cached_result", fake_get_cached_result),
            patch("copilot.rag.engines.langgraph_engine.set_cached_result", fake_set_cached_result),
            patch("copilot.rag.engines.langgraph_engine.record_cache_hit", AsyncMock()),
            patch("copilot.rag.engines.langgraph_engine.record_cache_miss", AsyncMock()),
            patch("copilot.rag.engines.langgraph_engine.rag_queries_total") as m_total,
            patch("copilot.rag.engines.langgraph_engine.rag_latency_seconds") as m_lat,
            patch("copilot.rag.engines.langgraph_engine.rag_strategy_latency_seconds") as m_slat,
            patch("copilot.rag.engines.langgraph_engine.rag_strategy_selections_total") as m_sel,
        ):
            for m in (m_total, m_lat, m_slat, m_sel):
                m.labels.return_value.inc = lambda *a, **k: None
                m.labels.return_value.observe = lambda *a, **k: None

            engine = LangGraphRAGEngine()

            # Stub the LangGraph invocation: import-time graph build is
            # expensive and network-dependent, so patch it out entirely.
            async def fake_ainvoke(state, config=None):  # noqa: ANN001
                return {
                    "intent": "knowledge",
                    "retrieved_docs": [],
                    "graded_docs": [],
                    "answer": "answer",
                    "faithfulness_score": 1.0,
                    "metadata": {"rag_strategy": "standard"},
                }

            with (
                patch("copilot.rag.graph.rag_graph") as fake_graph,
                patch("copilot.rag.graph.rag_checkpointer", None),
            ):
                fake_graph.ainvoke = fake_ainvoke
                await engine.query(
                    question="question",
                    user_id="user-a",
                    session_id="sess-1",
                    tenant_id="tenant-9",
                    acl_fingerprint=fp,
                )

        assert captured_get["tenant_id"] == "tenant-9"
        assert captured_get["acl_fingerprint"] == fp
        assert captured_get["strategy"] == "standard"
        assert captured_set["tenant_id"] == "tenant-9"
        assert captured_set["acl_fingerprint"] == fp
        assert captured_set["strategy"] == "standard"

    @pytest.mark.asyncio
    async def test_stream_query_forwards_auth_context(self) -> None:
        from copilot.rag.engines.langgraph_engine import LangGraphRAGEngine

        engine = LangGraphRAGEngine()
        forwarded: dict[str, Any] = {}

        async def fake_query(
            self,  # noqa: ANN001
            question,
            user_id,
            session_id,
            strategy_name=None,
            *,
            tenant_id="default",
            acl_fingerprint="default",
            security_context_snapshot=None,
            _callbacks=None,
        ):
            del _callbacks, security_context_snapshot
            forwarded.update({"tenant_id": tenant_id, "acl_fingerprint": acl_fingerprint})
            from copilot.rag.engines.base import RAGResult

            return RAGResult(
                answer="a",
                sources=[],
                faithfulness_score=1.0,
                metadata={},
                engine="langgraph",
                trace_id="t",
            )

        with patch.object(LangGraphRAGEngine, "query", fake_query):
            events = []
            async for ev in engine.stream_query(
                question="q",
                user_id="u",
                session_id="s",
                tenant_id="tenant-x",
                acl_fingerprint="fp-x",
            ):
                events.append(ev)

        assert forwarded["tenant_id"] == "tenant-x"
        assert forwarded["acl_fingerprint"] == "fp-x"
        assert events  # streaming produced events

    @pytest.mark.asyncio
    async def test_stream_emits_model_token_before_query_finishes(self) -> None:
        from copilot.rag.engines.base import RAGResult
        from copilot.rag.engines.langgraph_engine import LangGraphRAGEngine

        engine = LangGraphRAGEngine()
        release_query = asyncio.Event()
        query_finished = False
        answer = "预算" * 35

        async def fake_query(
            self,  # noqa: ANN001
            question,
            user_id,
            session_id,
            strategy_name=None,
            *,
            tenant_id="default",
            acl_fingerprint="default",
            security_context_snapshot=None,
            _callbacks=None,
        ):
            del (
                self,
                question,
                user_id,
                session_id,
                strategy_name,
                tenant_id,
                acl_fingerprint,
                security_context_snapshot,
            )
            nonlocal query_finished
            handler = _callbacks[0]
            run_id = uuid4()
            await handler.on_chat_model_start(
                {},
                [[]],
                run_id=run_id,
                metadata={"langgraph_node": "answer_generation"},
            )
            await handler.on_llm_new_token(answer, run_id=run_id)
            await release_query.wait()
            await handler.on_llm_end(None, run_id=run_id)
            query_finished = True
            return RAGResult(answer=answer, engine="langgraph", trace_id="trace-live")

        with patch.object(LangGraphRAGEngine, "query", fake_query):
            stream = engine.stream_query("q", "u", "s")
            first = await anext(stream)
            assert first.type == "step"

            token = await asyncio.wait_for(anext(stream), timeout=1.0)
            assert token.type == "token"
            assert token.data["content"] == answer[:50]
            assert query_finished is False

            release_query.set()
            remaining = [event async for event in stream]

        assert query_finished is True
        assert "".join(
            event.data.get("content", "") for event in [token, *remaining] if event.type == "token"
        ) == answer

    @pytest.mark.asyncio
    async def test_stream_masks_email_across_token_boundaries(self) -> None:
        from copilot.rag.engines.langgraph_engine import _AnswerTokenHandler

        queue: asyncio.Queue[str] = asyncio.Queue()
        handler = _AnswerTokenHandler(queue)
        run_id = uuid4()
        await handler.on_chat_model_start(
            {},
            [[]],
            run_id=run_id,
            metadata={"langgraph_node": "answer_generation"},
        )
        await handler.on_llm_new_token("请联系 very.long.finance.user", run_id=run_id)
        await handler.on_llm_new_token("@example-enterprise.com 获取详情。", run_id=run_id)
        await handler.on_llm_end(None, run_id=run_id)

        streamed = "".join(handler.emitted_parts)
        assert "very.long.finance.user@example-enterprise.com" not in streamed
        assert "v***r@example-enterprise.com" in streamed
