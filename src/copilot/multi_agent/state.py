"""Multi-agent orchestration state."""

from __future__ import annotations

import operator
from typing import Annotated, Any, NotRequired, TypedDict


class PlanStep(TypedDict):
    agent: str            # "research" | "ops" | "quality" | "reviewer"
    task: str             # 该 agent 要完成的具体子任务（自然语言）
    depends_on: list[int] # 依赖哪些前序 step 的下标（空=可立即跑）


class Plan(TypedDict):
    steps: list[PlanStep]
    parallel_groups: list[list[int]]  # 可并行的 step 下标分组
    needs_human_approval: bool         # 是否含 HIGH 风险操作


class AgentOutput(TypedDict):
    agent: str
    task: str
    result: dict[str, Any]          # agent 返回的结构化结果
    summary: str          # 给 Supervisor 综合用的自然语言摘要
    success: bool
    step_index: NotRequired[int]  # 并行完成后仍可对应原计划步骤


class MultiAgentState(TypedDict):
    # 输入
    user_id: str
    session_id: str
    question: str

    # 编排
    plan: Plan | None
    current_step: int                    # 正在执行的 step 下标
    # Expert branches return one-item deltas; reducers merge concurrent
    # branches without overwriting or losing another agent's result.
    agent_outputs: Annotated[list[AgentOutput], operator.add]
    handoff_count: Annotated[int, operator.add]
    pending_approval: dict[str, Any] | None  # HITL 暂停时携带的审批单

    # 输出
    final_answer: str
    metadata: dict[str, Any]             # trace / metrics
