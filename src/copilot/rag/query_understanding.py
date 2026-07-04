"""Query Understanding Layer - multi-query expansion + intent sub-classification.

Improves recall by decomposing complex questions into semantic sub-queries
and running parallel retrieval for each.
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

EXPANSION_PROMPT = """你是查询分解专家。将用户复杂问题分解为2-4个语义子查询。

要求：
- 每个子查询检索不同的语义角度
- 子查询之间互补、不重复
- 返回 JSON 数组格式：["子查询1", "子查询2", ...]
- 如果问题是简单的单一问题，只需返回原问题作为唯一子查询

示例：
输入："这个系统怎么保证数据安全？"
输出：["系统安全机制", "数据保护措施", "权限控制方式"]

输入："你好"
输出：["你好"]

只返回 JSON 数组，不要其他内容。"""

INTENT_SUBTYPE_PROMPT = """分析用户问题的子类型：

意图知识类子类型：
- factual: 查找具体事实（"报销标准是多少"）
- procedural: 查询流程步骤（"如何申请报销"）
- comparison: 对比选项（"飞机和高铁哪个报销标准更高"）
- definition: 概念定义（"什么是RAG"）

意图对话类子类型：
- greeting: 问候
- thanks: 感谢
- smalltalk: 闲聊

返回格式：{"subtype": "factual", "complexity": "simple"|"moderate"|"complex"}

只返回 JSON，不要其他内容。"""


async def expand_queries(question: str, intent: str, llm) -> list[str]:
    """Decompose a question into semantic sub-queries for parallel retrieval.

    Returns [question] if the question is simple or expansion fails.
    """
    if intent != "knowledge":
        return [question]

    try:
        from copilot.infrastructure.langchain.llm import extract_text

        response = await llm.ainvoke(
            [
                {"role": "system", "content": EXPANSION_PROMPT},
                {"role": "user", "content": question},
            ]
        )
        text = extract_text(response).strip()
        # Parse JSON array
        queries = _parse_json_array(text)
        if queries:
            return queries[:4]  # max 4 expanded queries
    except Exception as e:
        logger.debug("Query expansion failed, using original: %s", e)

    return [question]


async def classify_subtype(question: str, intent: str, llm) -> dict[str, str]:
    """Classify the question subtype and complexity."""
    if intent != "knowledge":
        return {"subtype": "chat", "complexity": "simple"}

    try:
        from copilot.infrastructure.langchain.llm import extract_text

        response = await llm.ainvoke(
            [
                {"role": "system", "content": INTENT_SUBTYPE_PROMPT},
                {"role": "user", "content": question},
            ]
        )
        text = extract_text(response).strip()
        result = _parse_json(text)
        if result and "subtype" in result:
            return result
    except Exception:
        pass

    return {"subtype": "factual", "complexity": "moderate"}


def _parse_json_array(text: str) -> list[str]:
    """Parse a JSON array from LLM response."""
    text = text.strip()
    # Strip markdown code blocks
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        import json

        data = json.loads(text)
        if isinstance(data, list):
            return [str(item) for item in data if item]
    except Exception:
        pass
    return []


def _parse_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from LLM response."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        import json

        return json.loads(text)
    except Exception:
        return {}
