"""Tests for Query Understanding Layer."""

from copilot.rag.query_understanding import (
    expand_queries,
    classify_subtype,
    _parse_json_array,
    _parse_json,
)


def test_parse_json_array_valid():
    result = _parse_json_array('["query1", "query2"]')
    assert result == ["query1", "query2"]


def test_parse_json_array_with_markdown():
    result = _parse_json_array('```json\n["a", "b"]\n```')
    assert result == ["a", "b"]


def test_parse_json_array_invalid():
    result = _parse_json_array("not json")
    assert result == []


def test_parse_json_valid():
    result = _parse_json('{"subtype": "factual"}')
    assert result == {"subtype": "factual"}


async def test_expand_queries_simple():
    """Simple question should return single query expansion result."""
    from copilot.infrastructure.langchain.llm import get_chat_llm

    llm = get_chat_llm(temperature=0.3)
    result = await expand_queries("你好", "chat", llm)
    assert len(result) >= 1


async def test_expand_queries_knowledge():
    """Knowledge question may be expanded."""
    from copilot.infrastructure.langchain.llm import get_chat_llm

    llm = get_chat_llm(temperature=0.3)
    result = await expand_queries("什么是RAG", "knowledge", llm)
    assert len(result) >= 1
