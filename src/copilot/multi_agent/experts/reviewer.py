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

    async def __call__(self, state: dict[str, Any]) -> Command[Any]:
        plan = state["plan"]
        step_idx = state["current_step"]
        task = plan["steps"][step_idx]["task"]
        outputs = state.get("agent_outputs", [])

        dependencies = set(plan["steps"][step_idx].get("depends_on", []))
        targets = [
            output
            for output in outputs
            if output.get("agent") == "research"
            and (
                not dependencies
                or output.get("step_index") in dependencies
                # Legacy outputs may not carry step_index. They are still
                # eligible because older checkpoints must remain reviewable.
                or output.get("step_index") is None
            )
        ]
        if not targets:
            output: AgentOutput = {
                "agent": "reviewer", "task": task, "result": {},
                "summary": "无可校验内容", "success": True,
                "step_index": step_idx,
            }
            return Command(goto="supervisor",
                           update={"agent_outputs": [output], "handoff_count": 1})

        scores: list[float] = []
        verifications: list[Any] = []
        reviewed_steps: list[int] = []
        for target in targets:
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
                score_value = result.get("faithfulness_score", 0.0)
            scores.append(float(score_value))
            verification = target_result.get("verification")
            if verification is not None:
                verifications.append(verification)
            target_step = target.get("step_index")
            if isinstance(target_step, int):
                reviewed_steps.append(target_step)

        score = min(scores) if scores else 0.0
        verification_verdicts = {
            str(item.get("verdict"))
            for item in verifications
            if isinstance(item, dict)
        }
        if "fail" in verification_verdicts:
            verdict = "fail"
        elif score >= FAITHFULNESS_THRESHOLD and "warn" not in verification_verdicts:
            verdict = "pass"
        else:
            verdict = "warn"

        output = {
            "agent": "reviewer", "task": task,
            "result": {
                "faithfulness": score,
                "verdict": verdict,
                "verifications": verifications,
                "reviewed_agent": "research",
                "reviewed_steps": reviewed_steps,
            },
            "summary": f"事实一致性校验：{verdict}（{score:.2f}）",
            "success": True,
            "step_index": step_idx,
        }
        return Command(goto="supervisor",
                       update={"agent_outputs": [output], "handoff_count": 1})
