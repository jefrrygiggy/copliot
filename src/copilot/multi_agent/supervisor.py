"""Supervisor — plans the task decomposition and synthesizes final answer."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Command, Send

from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm
from copilot.multi_agent.state import Plan

PLAN_PROMPT = """你是任务规划器。把用户请求分解成可由专家 agent 执行的步骤。

可用专家：
- research: 检索知识库回答问题（基于 RAG）
- ops: 执行操作（上传/删除/改权限文档、解决知识缺口、运行评估）
- analyst: 跑评测、统计知识缺口、出数据洞察
- reviewer: 校验答案的事实一致性与引用覆盖

规则：
1. 步骤数 1-5 步，能少则少
2. 标注每步依赖哪些前序步骤（下标从0开始，空数组表示可立即执行）
3. 标出可并行的步骤组
4. 若含 ops 的 HIGH 风险操作（删除/改权限），设 needs_human_approval=true

返回 JSON：
{{"steps":[{{"agent":"...","task":"...","depends_on":[]}}],
 "parallel_groups":[[0],[1,2]],
 "needs_human_approval":false}}

只返回 JSON。用户请求：{question}"""

SYNTHESIS_PROMPT = """你是综合者。根据各专家 agent 的输出，给用户一个连贯的最终回答。

原始问题：{question}

各 agent 输出：
{agent_outputs}

要求：综合所有信息，不要遗漏关键结论，不要重复。直接回答用户，不要加"根据各 agent"之类的元叙述。"""


class SupervisorNode:
    MAX_HANDOFFS = 6  # 全局防环上限

    def __init__(self) -> None:
        self.llm = get_chat_llm(temperature=0)
        self.synthesis_llm = get_chat_llm(temperature=0, streaming=True)

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any] | Command:
        # 防环
        handoff_count = state.get("handoff_count", 0)
        if handoff_count >= self.MAX_HANDOFFS:
            return {"final_answer": "抱歉，该任务过于复杂，已达到最大处理步数。"}

        # 阶段 1：规划（plan 还没生成）
        # NOTE: 用赋值而非 return，让规划完成后落到下面的综合/派发逻辑，
        # 否则静态边 supervisor->END 会在派发前就退出图。
        plan_update: dict[str, Any] = {}
        if state.get("plan") is None:
            plan_update = await self._plan(state)
            state = {**state, **plan_update}

        # 阶段 2：综合（所有 step 执行完）
        outputs = state.get("agent_outputs", [])
        plan = state["plan"]
        if len(self._completed_indices(outputs)) >= len(plan["steps"]):
            return await self._synthesize(state)

        # 阶段 3：派发下一步
        return await self._dispatch(state, persist_update=plan_update)

    async def _plan(self, state: dict[str, Any]) -> dict[str, Any]:
        question = state["question"]
        try:
            resp = await self.llm.ainvoke(
                [SystemMessage(content=PLAN_PROMPT.format(question=question)),
                 HumanMessage(content=question)]
            )
            plan = self._parse_plan(extract_text(resp))
        except Exception:
            # 规划失败 → 降级为单 research
            plan = Plan(steps=[{"agent": "research", "task": question, "depends_on": []}],
                        parallel_groups=[[0]], needs_human_approval=False)
        return {"plan": plan, "current_step": 0}

    @staticmethod
    def _completed_indices(outputs: list[dict[str, Any]]) -> set[int]:
        """Map concurrent expert results back to their original plan steps."""
        completed: set[int] = set()
        for fallback_index, output in enumerate(outputs):
            step_index = output.get("step_index", fallback_index)
            if isinstance(step_index, int):
                completed.add(step_index)
        return completed

    async def _dispatch(
        self,
        state: dict[str, Any],
        *,
        persist_update: dict[str, Any] | None = None,
    ) -> dict[str, str] | Command:
        """Dispatch one ready parallel group using LangGraph ``Send`` packets."""
        plan = state["plan"]
        outputs = state.get("agent_outputs", [])
        done_indices = self._completed_indices(outputs)
        ready = [
            i
            for i, step in enumerate(plan["steps"])
            if i not in done_indices
            and all(dependency in done_indices for dependency in step["depends_on"])
        ]

        if not ready:
            # A malformed dependency graph should not hot-loop forever. The
            # parser removes forward/cyclic dependencies, so this is defensive.
            return {"final_answer": "任务计划存在无法满足的依赖，已安全终止。"}

        selected = [ready[0]]
        for group in plan.get("parallel_groups", []):
            if ready[0] in group:
                selected = [index for index in group if index in ready]
                break

        sends = [
            Send(
                plan["steps"][index]["agent"],
                {**state, "current_step": index},
            )
            for index in selected
        ]
        return Command(goto=sends, update=persist_update or None)

    async def _synthesize(self, state: dict[str, Any]) -> dict[str, Any]:
        outputs = sorted(
            state["agent_outputs"],
            key=lambda output: int(output.get("step_index", 0)),
        )
        agent_text = "\n\n".join(f"[{o['agent']}] {o['summary']}" for o in outputs)
        try:
            resp = await self.synthesis_llm.ainvoke(
                [SystemMessage(content=SYNTHESIS_PROMPT.format(
                    question=state["question"], agent_outputs=agent_text)),
                 HumanMessage(content=state["question"])],
                config={"tags": ["final_synthesis"]},
            )
            answer = extract_text(resp)
        except Exception:
            answer = "\n\n".join(o["summary"] for o in outputs)
        return {"final_answer": answer}

    def _parse_plan(self, text: str) -> Plan:
        text = text.strip()
        if "```" in text:
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        data = json.loads(text)
        raw_steps = data["steps"][:5]
        allowed_agents = {"research", "ops", "analyst", "reviewer"}
        steps = []
        for index, raw_step in enumerate(raw_steps):
            agent = str(raw_step.get("agent", "research")).lower()
            dependencies = [
                dependency
                for dependency in raw_step.get("depends_on", [])
                if isinstance(dependency, int) and 0 <= dependency < index
            ]
            steps.append(
                {
                    "agent": agent if agent in allowed_agents else "research",
                    "task": str(raw_step.get("task") or ""),
                    "depends_on": dependencies,
                }
            )
        if not steps:
            raise ValueError("Supervisor returned an empty plan")

        groups: list[list[int]] = []
        assigned: set[int] = set()
        for raw_group in data.get("parallel_groups", []):
            group = [
                index
                for index in raw_group
                if isinstance(index, int)
                and 0 <= index < len(steps)
                and index not in assigned
            ]
            if group:
                groups.append(group)
                assigned.update(group)
        groups.extend([[index] for index in range(len(steps)) if index not in assigned])

        return Plan(
            steps=steps,
            parallel_groups=groups,
            needs_human_approval=bool(data.get("needs_human_approval", False)),
        )
