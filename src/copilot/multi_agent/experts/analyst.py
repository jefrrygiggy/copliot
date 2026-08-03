"""Analyst agent — runs evaluation and knowledge-gap statistics."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Command

from copilot.application.evaluation.service import EvaluationService
from copilot.application.knowledge_gap.service import KnowledgeGapService
from copilot.infrastructure.database.connection import async_session_factory
from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm
from copilot.multi_agent.state import AgentOutput

ANALYST_ROUTE_PROMPT = """判断分析任务类型，只返回一个词：evaluation / gap_stats / both。
任务：{task}"""


class AnalystAgent:
    def __init__(self) -> None:
        self.llm = get_chat_llm(temperature=0)

    async def __call__(self, state: dict[str, Any]) -> Command:
        plan = state["plan"]
        step_idx = state["current_step"]
        task = plan["steps"][step_idx]["task"]
        user_id = state["user_id"]

        # 路由子任务
        try:
            resp = await self.llm.ainvoke(
                [
                    SystemMessage(content=ANALYST_ROUTE_PROMPT.format(task=task)),
                    # Anthropic-compatible /messages endpoints require at
                    # least one non-system message.
                    HumanMessage(content=task),
                ]
            )
            mode = extract_text(resp).strip().lower()
        except Exception:
            if any(word in task for word in ("评测", "评估", "evaluation")):
                mode = "evaluation"
            elif any(word in task for word in ("知识缺口", "缺口", "gap")):
                mode = "gap_stats"
            else:
                mode = "both"

        result_data: dict = {}
        summaries: list[str] = []
        metadata = state.get("metadata", {})
        tenant_id = str(metadata.get("tenant_id") or "default")
        acl_fingerprint = str(metadata.get("acl_fingerprint") or "default")
        try:
            async with async_session_factory() as session:
                if mode in ("evaluation", "both"):
                    records = await EvaluationService(session).run_evaluation(
                        user_id,
                        tenant_id=tenant_id,
                        acl_fingerprint=acl_fingerprint,
                    )
                    result_data["evaluation"] = {
                        "total": len(records),
                        "avg_faithfulness": (
                            sum(r.faithfulness for r in records) / len(records) if records else 0),
                    }
                    summaries.append(f"评测完成：{len(records)} 条记录，平均忠实度 "
                                     f"{result_data['evaluation']['avg_faithfulness']:.2f}")
                if mode in ("gap_stats", "both"):
                    stats = await KnowledgeGapService(session).get_statistics(tenant_id)
                    result_data["gap_stats"] = stats
                    summaries.append(f"知识缺口统计：{stats}")
        except Exception as e:
            summaries.append(f"分析失败：{e}")

        output: AgentOutput = {
            "agent": "analyst", "task": task, "result": result_data,
            "summary": "；".join(summaries), "success": bool(result_data),
            "step_index": step_idx,
        }
        return Command(goto="supervisor",
                       update={"agent_outputs": [output], "handoff_count": 1})
