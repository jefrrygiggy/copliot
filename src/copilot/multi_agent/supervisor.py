"""Supervisor — plans the task decomposition and synthesizes final answer."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Command, Send

from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm
from copilot.multi_agent.capabilities import (
    canonical_agent_name,
    is_plannable_agent,
    planner_capabilities_prompt,
    requires_ops_agent,
)
from copilot.multi_agent.state import Plan, PlanStep

# Explicit user-side verification requests force a reviewer step (see
# _parse_plan's code-level reviewer guarantee).
_REVIEW_REQUESTED = re.compile(r"(复核|核查|交叉检查|验证结论|请验证)")

PLAN_PROMPT = """你是任务规划器。把用户请求分解成可由专家 agent 执行的步骤。

可用能力：
{capabilities}

规则：
1. 步骤数 1-5 步，能少则少
2. 标注每步依赖哪些前序步骤（下标从0开始，空数组表示可立即执行）
3. 标出可并行的步骤组
4. 若含 ops 的 HIGH 风险操作（例如修改文档 ACL），设 needs_human_approval=true
5. 简单FAQ不要使用 reviewer；但用户明确要求"复核/核查/交叉检查/验证结论"时必须加入 reviewer
6. reviewer 必须依赖它要复核的 research 步骤
7. 步骤类型归属：
   - 针对**具体文档对象**的动作（查看某文档详情、上传、修改ACL、列出文档）→ ops
   - 回答内容问题、检索证据、**验证/复核操作结果或访问范围**→ research 或 reviewer，绝不要排给 ops

返回 JSON：
{{"steps":[{{"agent":"...","task":"...","depends_on":[]}}],
 "parallel_groups":[[0],[1,2]],
 "needs_human_approval":false}}

只返回 JSON。用户请求：{question}"""

SYNTHESIS_PROMPT = """你是综合者。根据各能力节点的输出，给用户一个连贯的最终回答。

原始问题：{question}

各能力节点输出：
{agent_outputs}

要求：
1. 只使用输出中已有的事实，不补充未经检索的新事实
2. 保留 Research 输出中的 [N] 引用标记
3. 综合所有信息，不遗漏关键结论，不重复
4. 直接回答用户，不要加"根据各 agent"之类的元叙述
"""


class SupervisorNode:
    MAX_HANDOFFS = 6  # 全局防环上限

    def __init__(self) -> None:
        self.llm = get_chat_llm(temperature=0)
        self.synthesis_llm = get_chat_llm(temperature=0, streaming=True)

    async def __call__(
        self,
        state: dict[str, Any],
    ) -> dict[str, Any] | Command[Any]:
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
                [SystemMessage(content=PLAN_PROMPT.format(
                    question=question,
                    capabilities=planner_capabilities_prompt(),
                )),
                 HumanMessage(content=question)]
            )
            plan = self._parse_plan(extract_text(resp), question=question)
        except Exception:
            # 规划失败 → 降级为单 research
            plan = Plan(steps=[{"agent": "research", "task": question, "depends_on": []}],
                        parallel_groups=[[0]], needs_human_approval=False)
            # The degraded plan bypasses _parse_plan's reviewer guarantee —
            # apply it here too (same contract, same failure mode).
            if question and _REVIEW_REQUESTED.search(question):
                plan["steps"].append({
                    "agent": "reviewer",
                    "task": "复核上述结论",
                    "depends_on": [0],
                })
                plan["parallel_groups"].append([1])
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
    ) -> dict[str, str] | Command[Any]:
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

    def _parse_plan(self, text: str, *, question: str | None = None) -> Plan:
        text = text.strip()
        if "```" in text:
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        data = json.loads(text)
        raw_steps = data["steps"][:5]
        retained: list[tuple[int, dict[str, Any], str]] = []
        index_map: dict[int, int] = {}
        for old_index, raw_step in enumerate(raw_steps):
            raw_agent = str(raw_step.get("agent", "research")).lower()
            agent = canonical_agent_name(raw_agent)
            if not is_plannable_agent(agent):
                agent = "research"
            # Code-level ownership check (prompt-independent): a document-
            # object operation step must run on ops regardless of what the
            # LLM planner chose. E.g. "查看company_handbook的详情" planned as
            # research is reassigned to ops (ops_then_verify failure mode).
            task_text = str(raw_step.get("task") or "")
            if agent != "ops" and requires_ops_agent(task_text):
                agent = "ops"
            index_map[old_index] = len(retained)
            retained.append((old_index, raw_step, agent))

        steps: list[PlanStep] = []
        for old_index, raw_step, agent in retained:
            dependencies = []
            for dependency in raw_step.get("depends_on", []):
                if (
                    isinstance(dependency, int)
                    and dependency < old_index
                    and dependency in index_map
                ):
                    dependencies.append(index_map[dependency])
            if agent == "reviewer":
                research_dependencies = [
                    new_index
                    for new_index, (_, _, prior_agent) in enumerate(retained)
                    if new_index < index_map[old_index] and prior_agent == "research"
                ]
                dependencies = sorted(set(dependencies + research_dependencies))
            step: PlanStep = {
                "agent": agent,
                "task": str(raw_step.get("task") or ""),
                "depends_on": dependencies,
            }
            steps.append(step)
        if not steps:
            raise ValueError("Supervisor returned an empty plan")

        # Code-level reviewer guarantee (prompt-independent): when the user
        # explicitly asks for verification ("请检索并复核结论" …) the plan MUST
        # contain a reviewer step. The LLM planner frequently drops it on
        # "simple FAQ" grounds (research_reviewer regression, fix iteration 2).
        if question and _REVIEW_REQUESTED.search(question) and not any(
            step["agent"] == "reviewer" for step in steps
        ):
            research_indices = [
                index for index, step in enumerate(steps) if step["agent"] == "research"
            ]
            reviewer_deps = research_indices or [len(steps) - 1]
            steps.append({
                "agent": "reviewer",
                "task": "复核上述结论",
                "depends_on": sorted(reviewer_deps),
            })
        elif any(step["agent"] == "quality" for step in steps) and not any(
            step["agent"] == "reviewer" for step in steps
        ):
            # Evaluation conclusions should be reviewer-checked before they
            # reach the user (research_quality_parallel failure mode).
            quality_indices = [
                index for index, step in enumerate(steps) if step["agent"] == "quality"
            ]
            steps.append({
                "agent": "reviewer",
                "task": "复核评测结论",
                "depends_on": sorted(quality_indices),
            })

        groups: list[list[int]] = []
        assigned: set[int] = set()
        for raw_group in data.get("parallel_groups", []):
            group = [
                index_map[index]
                for index in raw_group
                if isinstance(index, int)
                and index in index_map
                and index_map[index] not in assigned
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
