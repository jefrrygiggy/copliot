"""Action executor node - dispatches tool calls for action_required intent.

When the intent analysis node classifies a question as `action_required`,
the graph routes here. This node:
1. Uses the LLM to parse the question into a (tool_name, parameters) pair
2. Resolves an authenticated :class:`SecurityContext` from graph state
3. Executes the tool via :class:`ToolExecutor` (which enforces the tool's
   ``required_permission`` and, for HIGH-risk tools, a persisted explicit
   approval record)
4. Renders a natural-language response from the tool result

Security context resolution: the node reads a serialized security context from
``state['metadata']['security_context']`` (populated by the interface router).
When the metadata is absent the node degrades to a deny-by-default empty
context so that *missing identity == denied*, never auto-approved. The bare
``user_id`` from state is still threaded through for audit/identity only.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from copilot.agent.executor import ToolExecutor
from copilot.agent.tools.registry import ToolRegistry
from copilot.domain.auth.value_objects import SecurityContext
from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm

_ACTION_PARSE_PROMPT = """你是一个操作解析器。根据用户请求，判断要调用什么工具以及参数。

可用工具：
{tool_list}

返回 JSON 格式：
{{"tool_name": "工具名", "parameters": {{"参数名": "参数值"}}}}

如果无法确定工具或参数，返回：
{{"tool_name": "", "parameters": {{}}}}

只返回 JSON，不要其他文字。

用户请求：{question}"""


_ACTION_RESPONSE_PROMPT = """你是一个企业知识助手。根据工具执行结果，生成简洁的自然语言回复。

工具：{tool_name}
结果：{result}

请用一句话总结操作结果。"""


def _ctx_from_state(state: dict[str, Any]) -> SecurityContext | None:
    """Build a SecurityContext from graph state metadata, else return None.

    A serialized context may be present at
    ``state['metadata']['security_context']`` as a dict of the SecurityContext
    fields (user_id, tenant_id, department_id, roles, permissions,
    accessible_document_ids, is_admin). Returns ``None`` when absent or
    incomplete so the executor falls back to deny-by-default.
    """
    metadata = state.get("metadata") or {}
    ctx_dict = metadata.get("security_context")
    if not isinstance(ctx_dict, dict) or not ctx_dict.get("user_id"):
        return None
    roles = ctx_dict.get("roles") or ()
    permissions = ctx_dict.get("permissions") or ()
    accessible = ctx_dict.get("accessible_document_ids") or ()
    return SecurityContext(
        user_id=str(ctx_dict["user_id"]),
        tenant_id=str(ctx_dict.get("tenant_id") or "default"),
        department_id=(
            str(ctx_dict["department_id"]) if ctx_dict.get("department_id") else None
        ),
        roles=tuple(roles),
        permissions=tuple(permissions),
        accessible_document_ids=tuple(str(d) for d in accessible),
        is_admin=bool(ctx_dict.get("is_admin", False)),
    )


class ActionExecutorNode:
    """Executes MCP tools based on natural-language user requests."""

    def __init__(self) -> None:
        self.llm = get_chat_llm(temperature=0)
        self.executor = ToolExecutor()

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        question = state.get("question", "")
        user_id = state.get("user_id", "")

        # 1. Parse action from question
        action = await self._parse_action(question)
        tool_name = action.get("tool_name", "")
        parameters = action.get("parameters", {})

        if not tool_name:
            return {
                **state,
                "answer": "抱歉，我无法理解您要执行的操作。请尝试更具体的描述，如【列出所有文档】或【查看知识缺口】。",
                "action_result": None,
            }

        # 2. Resolve an authenticated SecurityContext from state metadata.
        #    When absent, execute with a deny-by-default empty permission set
        #    (the executor itself refuses missing identity) so missing context
        #    == denied, never auto-approved.
        ctx = _ctx_from_state(state)

        # 3. Execute tool with the authenticated actor context.
        result = await self.executor.execute(
            tool_name=tool_name,
            parameters=parameters,
            user_id=user_id,
            ctx=ctx,
        )

        # 4. Render response
        answer = await self._render_response(tool_name, result)

        return {
            **state,
            "answer": answer,
            "action_result": result.data if result.success else {"error": result.error},
        }

    async def _parse_action(self, question: str) -> dict:
        """Use LLM to parse question into (tool_name, parameters)."""
        tools = ToolRegistry.list_tools()
        tool_list = "\n".join(
            f"- {t['name']}: {t['description']}"
            for t in tools
        )
        prompt = _ACTION_PARSE_PROMPT.format(tool_list=tool_list, question=question)
        try:
            response = await self.llm.ainvoke(
                [SystemMessage(content=prompt), HumanMessage(content=question)]
            )
            text = extract_text(response).strip()
            import json
            # Extract JSON from response (handle markdown code blocks)
            if "```" in text:
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
                text = text.strip()
            return json.loads(text)
        except Exception:
            return {"tool_name": "", "parameters": {}}

    async def _render_response(self, tool_name: str, result) -> str:
        """Render a natural-language response from tool result."""
        result_str = str(result.data) if result.success else (result.error or "未知错误")
        # Keep response concise - truncate long results
        if len(result_str) > 500:
            result_str = result_str[:500] + "..."
        prompt = _ACTION_RESPONSE_PROMPT.format(tool_name=tool_name, result=result_str)
        try:
            response = await self.llm.ainvoke(
                [SystemMessage(content=prompt)]
            )
            return extract_text(response).strip()
        except Exception:
            if result.success:
                return f"操作 {tool_name} 执行成功。"
            return f"操作 {tool_name} 执行失败：{result.error}"
