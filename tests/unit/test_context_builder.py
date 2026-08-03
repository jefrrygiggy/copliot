"""Tests for the intentionally thin context-packing boundary."""

from __future__ import annotations

from copilot.rag.context_builder import pack_context


def test_pack_context_preserves_rerank_order_and_contiguous_citations() -> None:
    docs = [
        {"id": "first", "content": "first evidence", "source": "a", "score": 0.9},
        {"id": "empty", "content": "", "source": "b", "score": 0.8},
        {"id": "third", "content": "third evidence", "source": "c", "score": 0.7},
    ]

    packed = pack_context(docs, max_tokens=100)

    assert [item.chunk_id for item in packed.citations] == ["first", "third"]
    assert [item.index for item in packed.citations] == [1, 2]
    assert packed.text.startswith("[1] first evidence")
    assert "[2] third evidence" in packed.text


def test_pack_context_drops_over_budget_tail_without_reordering() -> None:
    docs = [
        {"id": "first", "content": "甲乙", "source": "a", "score": 0.9},
        {"id": "second", "content": "丙丁戊", "source": "b", "score": 0.8},
        {"id": "third", "content": "己", "source": "c", "score": 0.7},
    ]

    packed = pack_context(docs, max_tokens=3)

    assert [item.chunk_id for item in packed.citations] == ["first", "third"]
    assert packed.dropped_count == 1
