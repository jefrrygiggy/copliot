"""Query Understanding Node - decomposes questions before retrieval."""

from __future__ import annotations

import logging
from typing import Any

from copilot.infrastructure.langchain.llm import get_chat_llm
from copilot.rag.query_understanding import expand_queries, classify_subtype

logger = logging.getLogger(__name__)


class QueryUnderstandingNode:
    """Expands complex questions into sub-queries and classifies subtypes."""

    def __init__(self) -> None:
        self.llm = get_chat_llm(temperature=0.3)

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        question = state.get("question", "")
        intent = state.get("intent", "knowledge")

        if intent != "knowledge":
            return {
                **state,
                "expanded_queries": [question],
                "query_subtype": {"subtype": "chat", "complexity": "simple"},
            }

        # Run expansion + classification in parallel
        import asyncio
        expanded, subtype = await asyncio.gather(
            expand_queries(question, intent, self.llm),
            classify_subtype(question, intent, self.llm),
        )

        return {
            **state,
            "expanded_queries": expanded,
            "query_subtype": subtype,
        }
