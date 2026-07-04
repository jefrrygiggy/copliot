"""Action executor node — dispatches tool calls for action_required intent.

When the intent analysis node classifies a question as `action_required`,
the graph routes here. This node:
1. Uses the LLM to parse the question into a (tool_name, parameters) pair
2. Executes the tool via ToolExecutor
3. Renders a natural-language response from the tool result
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from copilot.agent.executor import ToolExecutor
from copilot.agent.tools.registry import ToolRegistry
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

        # 2. Execute tool
        result = await self.executor.execute(
            tool_name=tool_name,
            parameters=parameters,
            user_id=user_id,
        )

        # 3. Render response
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
        # Keep response concise — truncate long results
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
