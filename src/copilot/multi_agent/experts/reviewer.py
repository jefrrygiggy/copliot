"""Reviewer agent — verifies factual grounding of a prior agent's output."""

from __future__ import annotations

from typing import Any

from langgraph.types import Command

from copilot.multi_agent.state import AgentOutput
from copilot.rag.nodes.faithfulness_check import FaithfulnessCheckNode

FAITHFULNESS_THRESHOLD = 0.8


class ReviewerAgent:
    """Applies the final policy gate to the latest research output."""

    def __init__(self) -> None:
        self.checker = FaithfulnessCheckNode()

    async def __call__(self, state: dict[str, Any]) -> Command:
        plan = state["plan"]
        step_idx = state["current_step"]
        task = plan["steps"][step_idx]["task"]
        outputs = state.get("agent_outputs", [])

        # 找到被 review 的最近 research 输出
        target = next((o for o in reversed(outputs) if o["agent"] == "research"), None)
        if not target:
            output: AgentOutput = {
                "agent": "reviewer", "task": task, "result": {},
                "summary": "无可校验内容", "success": True,
                "step_index": step_idx,
            }
            return Command(goto="supervisor",
                           update={"agent_outputs": [output], "handoff_count": 1})

        target_result = target["result"]
        score_value = target_result.get("faithfulness_score")
        if score_value is None:
            # Compatibility path for outputs produced before Research exposed
            # its RAG diagnostics. New requests never pay this duplicate check.
            check_state = {
                "answer": target_result.get("answer", ""),
                "graded_docs": target_result.get("sources", []),
            }
            result = await self.checker(check_state)
            score = float(result.get("faithfulness_score", 0.0))
        else:
            score = float(score_value)
        verdict = "pass" if score >= FAITHFULNESS_THRESHOLD else "warn"
        verification = target_result.get("verification")

        output = {
            "agent": "reviewer", "task": task,
            "result": {
                "faithfulness": score,
                "verdict": verdict,
                "verification": verification,
                "reviewed_agent": "research",
            },
            "summary": f"事实一致性校验：{verdict}（{score:.2f}）",
            "success": True,
            "step_index": step_idx,
        }
        return Command(goto="supervisor",
                       update={"agent_outputs": [output], "handoff_count": 1})
