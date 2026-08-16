"""Quality and governance capability for RAG evaluation and gap analysis."""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Command

from copilot.application.evaluation.service import EvaluationService
from copilot.application.knowledge_gap.service import KnowledgeGapService
from copilot.infrastructure.database.connection import async_session_factory
from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm
from copilot.multi_agent.state import AgentOutput, MultiAgentState

QualityTaskType = Literal["evaluation", "gap_stats", "both"]

QUALITY_ROUTE_PROMPT = """判断质量治理任务类型，只返回一个词：evaluation / gap_stats / both。
任务：{task}"""


class QualityGovernanceAgent:
    """Read-only quality capability used by the multi-agent workflow.

    The class deliberately owns no document mutation tools.  It evaluates RAG
    quality and summarizes knowledge gaps; Knowledge Ops owns state changes.
    """

    def __init__(self) -> None:
        self.llm = get_chat_llm(temperature=0)

    async def __call__(self, state: MultiAgentState) -> Command[Any]:
        plan = state["plan"]
        if plan is None:
            raise ValueError("Quality agent requires a plan")
        step_idx = state["current_step"]
        task = plan["steps"][step_idx]["task"]
        user_id = state["user_id"]
        task_type = await self._classify_task(task)

        result: dict[str, Any] = {"task_type": task_type}
        summaries: list[str] = []
        metadata = state.get("metadata", {})
        tenant_id = str(metadata.get("tenant_id") or "default")
        acl_fingerprint = str(metadata.get("acl_fingerprint") or "default")
        try:
            async with async_session_factory() as session:
                if task_type in {"evaluation", "both"}:
                    records = await EvaluationService(session).run_evaluation(
                        user_id,
                        tenant_id=tenant_id,
                        acl_fingerprint=acl_fingerprint,
                    )
                    average = (
                        sum(record.faithfulness for record in records) / len(records)
                        if records
                        else 0
                    )
                    result["evaluation"] = {
                        "total": len(records),
                        "avg_faithfulness": average,
                    }
                    summaries.append(
                        f"评测完成：{len(records)} 条记录，平均忠实度 {average:.2f}"
                    )
                if task_type in {"gap_stats", "both"}:
                    stats = await KnowledgeGapService(session).get_statistics(tenant_id)
                    result["gap_stats"] = stats
                    summaries.append(f"知识缺口统计：{stats}")
        except Exception as exc:
            summaries.append(f"质量分析失败：{exc}")

        output: AgentOutput = {
            "agent": "quality",
            "task": task,
            "result": result,
            "summary": "；".join(summaries),
            "success": len(result) > 1,
            "step_index": step_idx,
        }
        return Command(
            goto="supervisor",
            update={"agent_outputs": [output], "handoff_count": 1},
        )

    async def _classify_task(self, task: str) -> QualityTaskType:
        try:
            response = await self.llm.ainvoke(
                [
                    SystemMessage(content=QUALITY_ROUTE_PROMPT.format(task=task)),
                    HumanMessage(content=task),
                ]
            )
            mode = extract_text(response).strip().lower()
            if mode in {"evaluation", "gap_stats", "both"}:
                return mode  # type: ignore[return-value]
        except Exception:
            pass

        lowered = task.lower()
        wants_evaluation = any(
            marker in lowered
            for marker in ("评测", "评估", "faithfulness", "recall", "evaluation")
        )
        wants_gaps = any(marker in lowered for marker in ("知识缺口", "缺口", "gap"))
        if wants_evaluation and wants_gaps:
            return "both"
        if wants_evaluation:
            return "evaluation"
        if wants_gaps:
            return "gap_stats"
        return "both"
