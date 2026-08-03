"""Clarification node — handles ambiguous questions by asking for clarification."""

from __future__ import annotations

from typing import Any

CLARIFICATION_ANSWER = (
    "您的问题还不够明确。请补充想了解的业务范围，例如："
    "人事与休假、报销与差旅、IT账号与设备、信息安全、采购或研发发布流程。"
)


class ClarificationNode:
    def __init__(self) -> None:
        pass

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        return {
            **state,
            "answer": CLARIFICATION_ANSWER,
            "faithfulness_score": 1.0,
        }
