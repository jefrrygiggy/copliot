from __future__ import annotations

from types import SimpleNamespace

import pytest

from copilot.rag.nodes.retrieval import (
    _apply_document_diversity,
    _deduplicate_chunks,
    _expand_parent_context,
)

pytestmark = pytest.mark.asyncio


class _SessionContext:
    async def __aenter__(self):
        return object()

    async def __aexit__(self, *args):
        return None


async def test_parent_expansion_keeps_match_provenance_and_deduplicates(monkeypatch) -> None:
    parent = SimpleNamespace(id="parent-1", document_id="doc-1", chunk_text="完整父级上下文")

    class Repo:
        def __init__(self, session):
            del session

        async def get_chunks_by_ids(self, ids):
            assert ids == ["parent-1"]
            return [parent]

    monkeypatch.setattr("copilot.infrastructure.database.connection.async_session_factory", lambda: _SessionContext())
    monkeypatch.setattr("copilot.infrastructure.repositories.document.DocumentRepository", Repo)
    docs = [
        {"id": "child-1", "document_id": "doc-1", "parent_chunk_id": "parent-1", "content": "命中一", "score": 0.9},
        {"id": "child-2", "document_id": "doc-1", "parent_chunk_id": "parent-1", "content": "命中二", "score": 0.8},
    ]
    result = await _expand_parent_context(docs)
    assert len(result) == 1
    assert result[0]["content"] == "完整父级上下文"
    assert result[0]["matched_chunk_content"] == "命中一"
    assert result[0]["context_expanded"] is True


async def test_parent_expansion_rejects_parent_from_old_version(monkeypatch) -> None:
    parent = SimpleNamespace(
        id="parent-1",
        document_id="doc-1",
        document_version=1,
        chunk_text="旧版父级上下文",
    )

    class Repo:
        def __init__(self, session):
            del session

        async def get_chunks_by_ids(self, ids):
            return [parent]

    monkeypatch.setattr("copilot.infrastructure.database.connection.async_session_factory", lambda: _SessionContext())
    monkeypatch.setattr("copilot.infrastructure.repositories.document.DocumentRepository", Repo)
    child = {
        "id": "child-2",
        "document_id": "doc-1",
        "document_version": 2,
        "parent_chunk_id": "parent-1",
        "content": "新版命中",
        "score": 0.9,
    }

    result = await _expand_parent_context([child])

    assert result == [child]


async def test_global_chunk_dedup_keeps_first_reranked_occurrence() -> None:
    docs = [
        {"id": "chunk-1", "document_id": "doc-1", "content": "高分", "score": 0.9},
        {"id": "chunk-1", "document_id": "doc-1", "content": "重复", "score": 0.8},
        {"id": "chunk-2", "document_id": "doc-2", "content": "其他", "score": 0.7},
    ]

    result = _deduplicate_chunks(docs)

    assert [doc["id"] for doc in result] == ["chunk-1", "chunk-2"]
    assert result[0]["content"] == "高分"


async def test_document_diversity_backfills_and_caps_each_document_at_two() -> None:
    docs = [
        {"id": "a-1", "document_id": "doc-a", "score": 1.0},
        {"id": "a-2", "document_id": "doc-a", "score": 0.9},
        {"id": "a-3", "document_id": "doc-a", "score": 0.8},
        {"id": "b-1", "document_id": "doc-b", "score": 0.7},
        {"id": "c-1", "document_id": "doc-c", "score": 0.6},
    ]

    result = _apply_document_diversity(
        docs,
        top_k=4,
        max_chunks_per_document=2,
    )

    assert [doc["id"] for doc in result] == ["a-1", "a-2", "b-1", "c-1"]


async def test_document_diversity_supports_one_chunk_fast_strategy() -> None:
    docs = [
        {"id": "a-1", "document_id": "doc-a"},
        {"id": "a-2", "document_id": "doc-a"},
        {"id": "b-1", "document_id": "doc-b"},
    ]

    result = _apply_document_diversity(
        docs,
        top_k=3,
        max_chunks_per_document=1,
    )

    assert [doc["id"] for doc in result] == ["a-1", "b-1"]
