"""Ops agent — executes tools via the existing ToolExecutor."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Command, interrupt

from copilot.agent.executor import ToolExecutor
from copilot.agent.tools import register_builtin_tools
from copilot.agent.tools.base import RiskLevel
from copilot.agent.tools.registry import ToolRegistry
from copilot.application.agent.approval_service import compute_param_hash
from copilot.domain.auth.value_objects import SecurityContext
from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm
from copilot.multi_agent.capabilities import OPS_TOOL_NAMES
from copilot.multi_agent.state import AgentOutput

OPS_PARSE_PROMPT = """根据任务描述，选择工具并解析参数。

可用工具：
{tool_list}

任务：{task}

返回 JSON：{{"tool_name":"...","parameters":{{...}}}}，无法确定则 {{"tool_name":"","parameters":{{}}}}。"""


class OpsAgent:
    def __init__(self) -> None:
        self.llm = get_chat_llm(temperature=0)
        self.executor = ToolExecutor()

    async def __call__(self, state: dict[str, Any]) -> Command[Any]:
        plan = state["plan"]
        step_idx = state["current_step"]
        task = plan["steps"][step_idx]["task"]
        user_id = state["user_id"]

        # 解析工具调用
        register_builtin_tools()
        tools = [
            tool
            for tool in ToolRegistry.list_tools()
            if tool["name"] in OPS_TOOL_NAMES
        ]
        tool_list = "\n".join(f"- {t['name']}: {t['description']}" for t in tools)
        try:
            resp = await self.llm.ainvoke(
                [
                    SystemMessage(
                        content=OPS_PARSE_PROMPT.format(tool_list=tool_list, task=task)
                    ),
                    # Anthropic-compatible /messages endpoints reject a
                    # request containing only a system prompt.
                    HumanMessage(content=task),
                ]
            )
            text = extract_text(resp)
            if "```" in text:
                text = re.sub(r"^```(?:json)?\s*", "", text)
                text = re.sub(r"\s*```$", "", text)
            action = json.loads(text)
        except Exception:
            action = {"tool_name": "", "parameters": {}}

        tool_name = action.get("tool_name", "")
        if not tool_name:
            output: AgentOutput = {
                "agent": "ops",
                "task": task,
                "result": {},
                "summary": f"无法确定执行哪个工具：{task}",
                "success": False,
                "step_index": step_idx,
            }
            return Command(goto="supervisor",
                           update={"agent_outputs": [output], "handoff_count": 1})

        if tool_name not in OPS_TOOL_NAMES:
            output = {
                "agent": "ops",
                "task": task,
                "result": {
                    "error": "capability_boundary_violation",
                    "requested_tool": tool_name,
                },
                "summary": f"拒绝执行超出 Knowledge Ops 边界的工具：{tool_name}",
                "success": False,
                "step_index": step_idx,
            }
            return Command(
                goto="supervisor",
                update={"agent_outputs": [output], "handoff_count": 1},
            )

        parameters = action.get("parameters", {})
        tool = ToolRegistry.get(tool_name)
        if tool is not None and tool.spec.risk_level == RiskLevel.HIGH:
            approval = interrupt(
                {
                    "tool_name": tool_name,
                    "parameters": parameters,
                    "param_hash": compute_param_hash(parameters),
                    "risk_level": "high",
                    "step": plan["steps"][step_idx],
                    "question": state["question"],
                }
            )
            if not approval.get("approved"):
                output = {
                    "agent": "ops",
                    "task": task,
                    "result": {"cancelled": True},
                    "summary": "高风险操作已被审批人拒绝，未执行任何变更。",
                    "success": False,
                    "step_index": step_idx,
                }
                return Command(
                    goto="supervisor",
                    update={"agent_outputs": [output], "handoff_count": 1},
                )

        snapshot = state.get("metadata", {}).get("security_context", {})
        ctx = SecurityContext(
            user_id=user_id,
            tenant_id=snapshot.get("tenant_id", "default"),
            department_id=snapshot.get("department_id"),
            roles=tuple(snapshot.get("roles", ())),
            permissions=tuple(snapshot.get("permissions", ())),
            accessible_document_ids=tuple(snapshot.get("accessible_document_ids", ())),
            is_admin=bool(snapshot.get("is_admin", False)),
        )
        result = await self.executor.execute(tool_name, parameters, user_id, ctx=ctx)
        summary = (f"已执行 {tool_name}：成功" if result.success
                   else f"执行 {tool_name} 失败：{result.error}")
        result_payload = result.data if result.success else {"error": result.error}
        output = {
            "agent": "ops", "task": task,
            "result": {
                "operation": {
                    "tool_name": tool_name,
                    "risk_level": (
                        tool.spec.risk_level.value if tool is not None else "unknown"
                    ),
                    "parameter_hash": compute_param_hash(parameters),
                    "status": "succeeded" if result.success else "failed",
                },
                "data": result_payload,
            },
            "summary": summary, "success": result.success,
            "step_index": step_idx,
        }
        return Command(goto="supervisor",
                       update={"agent_outputs": [output], "handoff_count": 1})
