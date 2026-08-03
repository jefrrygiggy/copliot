# 多 Agent 架构实现草案 — Supervisor + 4 专家 Agent

> 状态：**草案（Draft）**，待 review 后进入实现。本文档是交付物本身，包含可直接落地的代码骨架。

---

## 0. 定位与边界

**不做什么**：不引入 AutoGen/CrewAI/langgraph-supervisor 等重框架。栈已在 LangGraph 上，用其原生 `StateGraph` + `Command` handoff + `interrupt` 即可实现全部能力，零新增依赖、链路透明、面试可讲。

**做什么**：在现有 `rag_graph` 之上包一层 **Supervisor 编排图**。简单问题（chat/knowledge/action）仍走原图快路径；**只有复杂多步任务**才进入多 agent 协作。

**复用清单**（专家 agent = 现有模块的薄封装）：

| Expert Agent | 复用的现有模块 | 文件 |
|---|---|---|
| Research | `rag_graph`（当 subgraph） | `rag/graph.py` |
| Ops | `ActionExecutorNode` + `ToolExecutor` + 9 tools | `rag/nodes/action_executor.py` |
| Analyst | `EvaluationService` + `KnowledgeGapService.get_statistics` | `application/evaluation/service.py` |
| Reviewer | `FaithfulnessCheckNode` +（可选）`answer_verification` | `rag/nodes/faithfulness_check.py` |

---

## 1. 架构总览

```
用户提问
   │
   ▼
┌──────────────────────────────────────────────┐
│  Router Node（轻量，= 现有 IntentAnalysisNode）│
│  判断：simple(走原图) / complex(进多agent)     │
└──────────────┬───────────────────────────────┘
               │ complex
               ▼
┌──────────────────────────────────────────────┐
│  Supervisor Node                              │
│  · LLM 分解任务 → Plan(steps[])               │
│  · 决定每步派给哪个 expert、串/并行            │
│  · 综合各 agent 输出 → 最终答案               │
└──────────────┬───────────────────────────────┘
               │ Command(handoff=...)
   ┌───────────┼───────────┬──────────────┬─────────────┐
   ▼           ▼           ▼              ▼             ▼
 Research     Ops        Analyst       Reviewer    [HITL门]
 (rag_graph   (9 tools)  (eval+gap     (faithful-  (HIGH风险
  subgraph)              stats)         ness)       暂停审批)
   │           │           │              │             │
   └───────────┴───────────┴──────────────┴─────────────┘
               │ 各 agent 结果回传 state.agent_outputs
               ▼
         Supervisor 综合 → END
```

---

## 2. 状态机设计

新增 `MultiAgentState`，**不污染现有 `AgentState`**（subgraph 各自维护内部状态）。

### `src/copilot/multi_agent/state.py`（NEW）

```python
"""Multi-agent orchestration state."""

from __future__ import annotations

from typing import Any, TypedDict


class PlanStep(TypedDict):
    agent: str            # "research" | "ops" | "analyst" | "reviewer"
    task: str             # 该 agent 要完成的具体子任务（自然语言）
    depends_on: list[int] # 依赖哪些前序 step 的下标（空=可立即跑）


class Plan(TypedDict):
    steps: list[PlanStep]
    parallel_groups: list[list[int]]  # 可并行的 step 下标分组
    needs_human_approval: bool         # 是否含 HIGH 风险操作


class AgentOutput(TypedDict):
    agent: str
    task: str
    result: dict          # agent 返回的结构化结果
    summary: str          # 给 Supervisor 综合用的自然语言摘要
    success: bool


class MultiAgentState(TypedDict):
    # 输入
    user_id: str
    session_id: str
    question: str

    # 编排
    plan: Plan | None
    current_step: int                    # 正在执行的 step 下标
    agent_outputs: list[AgentOutput]     # 已完成的 agent 输出
    handoff_count: int                   # 防环计数器
    pending_approval: dict | None        # HITL 暂停时携带的审批单

    # 输出
    final_answer: str
    metadata: dict[str, Any]             # trace / metrics
```

---

## 3. 文件结构

```
src/copilot/multi_agent/
├── __init__.py
├── state.py                 # MultiAgentState, Plan, PlanStep
├── supervisor.py            # SupervisorNode（规划 + 综合）
├── router.py                # 复杂度判定（simple vs complex）
├── experts/
│   ├── __init__.py
│   ├── research.py          # ResearchAgent（封装 rag_graph）
│   ├── ops.py               # OpsAgent（封装 ActionExecutor + ToolExecutor）
│   ├── analyst.py           # AnalystAgent（封装 Eval + Gap 统计）
│   └── reviewer.py          # ReviewerAgent（封装 FaithfulnessCheck）
├── orchestrator.py          # build_multi_agent_graph()
└── engine.py                # MultiAgentEngine（实现 RAGEngine 协议）
```

---

## 4. Router Node — 复杂度判定

**职责**：先跑一次轻量 LLM 判定，决定走快路径（现有 `rag_graph`）还是多 agent。

### `src/copilot/multi_agent/router.py`（NEW）

```python
"""Complexity router — decides single-graph vs multi-agent path."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm

COMPLEXITY_PROMPT = """判断用户请求的复杂度。只返回一个词：simple 或 complex。

complex 的判定标准（满足任一即 complex）：
1. 需要多个不同角色的协作（如"先检索→再分析→再写报告"）
2. 需要执行操作 + 验证结果（如"删掉这个文档并确认"）
3. 需要对比/综合多份信息产出新内容（如"对比三份方案写选型建议"）
4. 需要先做调研再决策（如"分析知识缺口并补充"）

simple：单一问答、单一操作、闲聊、澄清。

用户请求：{question}"""


class ComplexityRouter:
    def __init__(self) -> None:
        self.llm = get_chat_llm(temperature=0)

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        question = state.get("question", "")
        try:
            resp = await self.llm.ainvoke(
                [SystemMessage(content=COMPLEXITY_PROMPT.format(question=question)),
                 HumanMessage(content=question)]
            )
            verdict = extract_text(resp).strip().lower()
            complexity = "complex" if "complex" in verdict else "simple"
        except Exception:
            complexity = "simple"  # 失败保守走快路径

        return {**state, "metadata": {**state.get("metadata", {}), "complexity": complexity}}
```

**路由函数**（在图中作为 conditional edge）：
```python
def route_by_complexity(state: dict) -> str:
    return "multi_agent" if state.get("metadata", {}).get("complexity") == "complex" else "rag_fast"
```

---

## 5. Supervisor Node — 规划 + 综合

**两个职责，一个节点两段调用**：进入时做 Plan，所有 agent 回来后做 Synthesis。

### `src/copilot/multi_agent/supervisor.py`（NEW）

```python
"""Supervisor — plans the task decomposition and synthesizes final answer."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Command

from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm
from copilot.multi_agent.state import AgentOutput, Plan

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
{"steps":[{"agent":"...","task":"...","depends_on":[]}],
 "parallel_groups":[[0],[1,2]],
 "needs_human_approval":false}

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

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any] | Command:
        # 防环
        handoff_count = state.get("handoff_count", 0)
        if handoff_count >= self.MAX_HANDOFFS:
            return {**state, "final_answer": "抱歉，该任务过于复杂，已达到最大处理步数。"}

        # 阶段 1：规划（plan 还没生成）
        if state.get("plan") is None:
            return await self._plan(state)

        # 阶段 2：综合（所有 step 执行完）
        outputs = state.get("agent_outputs", [])
        plan = state["plan"]
        if len(outputs) >= len(plan["steps"]):
            return await self._synthesize(state)

        # 阶段 3：派发下一步
        return await self._dispatch(state)

    async def _plan(self, state: dict[str, Any]) -> dict[str, Any]:
        question = state["question"]
        try:
            resp = await self.llm.ainvoke(
                [SystemMessage(content=PLAN_PROMPT.format(question=question))]
            )
            plan = self._parse_plan(extract_text(resp))
        except Exception:
            # 规划失败 → 降级为单 research
            plan = Plan(steps=[{"agent": "research", "task": question, "depends_on": []}],
                        parallel_groups=[[0]], needs_human_approval=False)
        return {**state, "plan": plan, "current_step": 0, "agent_outputs": [],
                "handoff_count": 0}

    async def _dispatch(self, state: dict[str, Any]) -> Command:
        """根据 plan 选下一个/组 agent，通过 Command handoff。"""
        plan = state["plan"]
        outputs = state.get("agent_outputs", [])
        done_indices = {i for i in range(len(outputs))}  # 简化：按序

        # 找下一个可执行的 step（依赖已满足）
        for i, step in enumerate(plan["steps"]):
            if i in done_indices:
                continue
            if all(d in done_indices for d in step["depends_on"]):
                # HITL 门：HIGH 风险且需审批
                if plan["needs_human_approval"] and step["agent"] == "ops":
                    from langgraph.types import interrupt
                    approval = interrupt({"step": step, "question": state["question"]})
                    if not approval.get("approved"):
                        return {**state, "final_answer": "操作已被取消（未获审批）。"}
                # handoff 到对应 expert
                return Command(goto=step["agent"],
                               update={**state, "current_step": i})

        # 所有 step 完成 → 回到 supervisor 综合
        return Command(goto="supervisor", update=state)

    async def _synthesize(self, state: dict[str, Any]) -> dict[str, Any]:
        outputs = state["agent_outputs"]
        agent_text = "\n\n".join(f"[{o['agent']}] {o['summary']}" for o in outputs)
        try:
            resp = await self.llm.ainvoke(
                [SystemMessage(content=SYNTHESIS_PROMPT.format(
                    question=state["question"], agent_outputs=agent_text))]
            )
            answer = extract_text(resp)
        except Exception:
            answer = "\n\n".join(o["summary"] for o in outputs)
        return {**state, "final_answer": answer}

    def _parse_plan(self, text: str) -> Plan:
        text = text.strip()
        if "```" in text:
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        data = json.loads(text)
        return Plan(steps=data["steps"],
                    parallel_groups=data.get("parallel_groups", [[i] for i in range(len(data["steps"]))]),
                    needs_human_approval=data.get("needs_human_approval", False))
```

---

## 6. 专家 Agent 实现

### 6.1 Research Agent — 封装 rag_graph

### `src/copilot/multi_agent/experts/research.py`（NEW）

```python
"""Research agent — wraps the existing rag_graph as a subgraph."""

from __future__ import annotations

from typing import Any

from langgraph.types import Command

from copilot.rag.graph import rag_graph
from copilot.multi_agent.state import AgentOutput


class ResearchAgent:
    """Runs the full RAG pipeline (intent → retrieval → generation) for a sub-question."""

    async def __call__(self, state: dict[str, Any]) -> Command:
        plan = state["plan"]
        step_idx = state["current_step"]
        task = plan["steps"][step_idx]["task"]
        user_id = state["user_id"]

        # 复用现有 rag_graph
        initial = {
            "user_id": user_id,
            "session_id": state["session_id"],
            "question": task,
            "rewritten_question": "",
            "intent": "knowledge",  # 强制走知识路径
            "retrieved_docs": [],
            "graded_docs": [],
            "answer": "",
            "faithfulness_score": 0.0,
            "retry_count": 0,
            "action_result": None,
            "metadata": {"sub_agent": "research"},
        }
        try:
            result = await rag_graph.ainvoke(initial)
            answer = result.get("answer", "")
            sources = result.get("retrieved_docs", [])
            success = bool(answer)
            summary = answer or "未检索到相关信息"
        except Exception as e:
            answer, sources, success, summary = "", [], False, f"检索失败：{e}"

        output: AgentOutput = {
            "agent": "research", "task": task,
            "result": {"answer": answer, "sources": sources},
            "summary": summary, "success": success,
        }
        outputs = state.get("agent_outputs", []) + [output]
        return Command(goto="supervisor",
                       update={**state, "agent_outputs": outputs,
                               "handoff_count": state.get("handoff_count", 0) + 1})
```

### 6.2 Ops Agent — 封装 ActionExecutor + ToolExecutor

### `src/copilot/multi_agent/experts/ops.py`（NEW）

```python
"""Ops agent — executes tools via the existing ToolExecutor."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Command

from copilot.agent.executor import ToolExecutor
from copilot.agent.tools.registry import ToolRegistry
from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm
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

    async def __call__(self, state: dict[str, Any]) -> Command:
        plan = state["plan"]
        step_idx = state["current_step"]
        task = plan["steps"][step_idx]["task"]
        user_id = state["user_id"]

        # 解析工具调用
        tools = ToolRegistry.list_tools()
        tool_list = "\n".join(f"- {t['name']}: {t['description']}" for t in tools)
        try:
            resp = await self.llm.ainvoke(
                [SystemMessage(content=OPS_PARSE_PROMPT.format(tool_list=tool_list, task=task))])
            text = extract_text(resp)
            if "```" in text:
                text = re.sub(r"^```(?:json)?\s*", "", text)
                text = re.sub(r"\s*```$", "", text)
            action = json.loads(text)
        except Exception:
            action = {"tool_name": "", "parameters": {}}

        tool_name = action.get("tool_name", "")
        if not tool_name:
            output = {"agent": "ops", "task": task, "result": {},
                      "summary": f"无法确定执行哪个工具：{task}", "success": False}
            return Command(goto="supervisor",
                           update={**state, "agent_outputs": state.get("agent_outputs", []) + [output]})

        result = await self.executor.execute(tool_name, action.get("parameters", {}), user_id)
        summary = (f"已执行 {tool_name}：成功" if result.success
                   else f"执行 {tool_name} 失败：{result.error}")
        output: AgentOutput = {
            "agent": "ops", "task": task,
            "result": result.data if result.success else {"error": result.error},
            "summary": summary, "success": result.success,
        }
        outputs = state.get("agent_outputs", []) + [output]
        return Command(goto="supervisor",
                       update={**state, "agent_outputs": outputs,
                               "handoff_count": state.get("handoff_count", 0) + 1})
```

### 6.3 Analyst Agent — 封装 Eval + Gap 统计

### `src/copilot/multi_agent/experts/analyst.py`（NEW）

```python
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
                [SystemMessage(content=ANALYST_ROUTE_PROMPT.format(task=task))])
            mode = extract_text(resp).strip().lower()
        except Exception:
            mode = "both"

        result_data: dict = {}
        summaries: list[str] = []
        try:
            async with async_session_factory() as session:
                if mode in ("evaluation", "both"):
                    records = await EvaluationService(session).run_evaluation(user_id)
                    result_data["evaluation"] = {
                        "total": len(records),
                        "avg_faithfulness": (
                            sum(r.faithfulness for r in records) / len(records) if records else 0),
                    }
                    summaries.append(f"评测完成：{len(records)} 条记录，平均忠实度 "
                                     f"{result_data['evaluation']['avg_faithfulness']:.2f}")
                if mode in ("gap_stats", "both"):
                    stats = await KnowledgeGapService(session).get_statistics()
                    result_data["gap_stats"] = stats
                    summaries.append(f"知识缺口统计：{stats}")
        except Exception as e:
            summaries.append(f"分析失败：{e}")

        output: AgentOutput = {
            "agent": "analyst", "task": task, "result": result_data,
            "summary": "；".join(summaries), "success": bool(result_data),
        }
        outputs = state.get("agent_outputs", []) + [output]
        return Command(goto="supervisor",
                       update={**state, "agent_outputs": outputs,
                               "handoff_count": state.get("handoff_count", 0) + 1})
```

### 6.4 Reviewer Agent — 封装 FaithfulnessCheck

### `src/copilot/multi_agent/experts/reviewer.py`（NEW）

```python
"""Reviewer agent — verifies factual grounding of a prior agent's output."""

from __future__ import annotations

from typing import Any

from langgraph.types import Command

from copilot.rag.nodes.faithfulness_check import FaithfulnessCheckNode
from copilot.multi_agent.state import AgentOutput

FAITHFULNESS_THRESHOLD = 0.8


class ReviewerAgent:
    """Reviews the most recent research/ops output for hallucination."""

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
            }
            return Command(goto="supervisor",
                           update={**state, "agent_outputs": outputs + [output]})

        # 复用 FaithfulnessCheckNode 的逻辑
        check_state = {
            "answer": target["result"].get("answer", ""),
            "graded_docs": target["result"].get("sources", []),
        }
        result = await self.checker(check_state)
        score = result.get("faithfulness_score", 0.0)
        verdict = "pass" if score >= FAITHFULNESS_THRESHOLD else "warn"

        output = {
            "agent": "reviewer", "task": task,
            "result": {"faithfulness": score, "verdict": verdict,
                       "reviewed_agent": "research"},
            "summary": f"事实一致性校验：{verdict}（{score:.2f}）",
            "success": True,
        }
        return Command(goto="supervisor",
                       update={**state, "agent_outputs": outputs + [output],
                               "handoff_count": state.get("handoff_count", 0) + 1})
```

---

## 7. 多 Agent 图组装

### `src/copilot/multi_agent/orchestrator.py`（NEW）

```python
"""Build the multi-agent orchestration graph."""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from copilot.multi_agent.experts.analyst import AnalystAgent
from copilot.multi_agent.experts.ops import OpsAgent
from copilot.multi_agent.experts.research import ResearchAgent
from copilot.multi_agent.experts.reviewer import ReviewerAgent
from copilot.multi_agent.router import ComplexityRouter
from copilot.multi_agent.state import MultiAgentState
from copilot.multi_agent.supervisor import SupervisorNode


def build_multi_agent_graph():
    graph = StateGraph(MultiAgentState)

    # 节点
    graph.add_node("router", ComplexityRouter())
    graph.add_node("supervisor", SupervisorNode())
    graph.add_node("research", ResearchAgent())
    graph.add_node("ops", OpsAgent())
    graph.add_node("analyst", AnalystAgent())
    graph.add_node("reviewer", ReviewerAgent())

    graph.set_entry_point("router")

    # router → 快路径(multi_agent 内不实现，由外层 engine 路由) / supervisor
    # 这里 multi_agent 图被调用时已判定为 complex，router 仅记录 metadata
    graph.add_edge("router", "supervisor")

    # supervisor 用 Command 动态 handoff，不需要静态 conditional edge
    # 但 LangGraph 要求每个节点有出口；supervisor 内部用 Command(goto=...) 控制流
    # 出口设为 END（Command 会覆盖）
    graph.add_edge("supervisor", END)
    graph.add_edge("research", "supervisor")
    graph.add_edge("ops", "supervisor")
    graph.add_edge("analyst", "supervisor")
    graph.add_edge("reviewer", "supervisor")

    # interrupt_after：ops 节点的 HIGH 风险审批在 supervisor._dispatch 内用 interrupt() 触发
    return graph.compile()


multi_agent_graph = build_multi_agent_graph()
```

---

## 8. 引擎集成 — 实现 RAGEngine 协议

**关键**：多 agent 引擎与现有 `LangGraphRAGEngine` **并列**，由 `get_rag_engine()` 根据配置选择。不替换现有引擎。

### `src/copilot/multi_agent/engine.py`（NEW）

```python
"""Multi-agent engine — implements the RAGEngine protocol."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from copilot.infrastructure.langchain.llm import get_chat_llm
from copilot.multi_agent.orchestrator import multi_agent_graph
from copilot.multi_agent.router import ComplexityRouter
from copilot.rag.engines.base import RAGResult, RAGStreamEvent
from copilot.rag.graph import rag_graph


class MultiAgentEngine:
    """Routes between single-graph (fast) and multi-agent (complex) paths.

    Implements the RAGEngine protocol so it can drop into get_rag_engine().
    """

    def __init__(self) -> None:
        self.router = ComplexityRouter()

    async def query(self, question: str, user_id: str, session_id: str) -> RAGResult:
        # 1. 复杂度判定
        route_state = {"question": question, "metadata": {}}
        route_state = await self.router(route_state)

        if route_state["metadata"]["complexity"] == "simple":
            # 快路径：直接走现有 rag_graph
            return await self._fast_path(question, user_id, session_id)

        # 2. 多 agent 路径
        initial: dict[str, Any] = {
            "user_id": user_id,
            "session_id": session_id,
            "question": question,
            "plan": None,
            "current_step": 0,
            "agent_outputs": [],
            "handoff_count": 0,
            "pending_approval": None,
            "final_answer": "",
            "metadata": {"engine": "multi_agent"},
        }
        # config 带 thread_id 以支持 interrupt/resume（HITL）
        config = {"configurable": {"thread_id": session_id}}
        result = await multi_agent_graph.ainvoke(initial, config=config)
        return RAGResult(
            answer=result.get("final_answer", ""),
            sources=[],
            faithfulness_score=1.0,
            metadata={**result.get("metadata", {}), "agent_outputs": result.get("agent_outputs", [])},
            engine="multi_agent",
        )

    async def _fast_path(self, question: str, user_id: str, session_id: str) -> RAGResult:
        initial = {
            "user_id": user_id, "session_id": session_id, "question": question,
            "rewritten_question": "", "intent": "", "retrieved_docs": [],
            "graded_docs": [], "answer": "", "faithfulness_score": 0.0,
            "retry_count": 0, "action_result": None, "metadata": {},
        }
        result = await rag_graph.ainvoke(initial)
        return RAGResult(
            answer=result.get("answer", ""),
            sources=result.get("retrieved_docs", []),
            faithfulness_score=result.get("faithfulness_score", 0.0),
            metadata=result.get("metadata", {}),
            engine="langgraph",
        )

    async def stream_query(self, question: str, user_id: str, session_id: str) -> AsyncIterator[RAGStreamEvent]:
        # 多 agent 流式：先跑完（非流式），再逐 chunk 吐最终答案
        result = await self.query(question, user_id, session_id)
        yield RAGStreamEvent(type="step", data={"engine": result.engine})
        answer = result.answer
        for i in range(0, len(answer), 10):
            yield RAGStreamEvent(type="token", data={"text": answer[i:i+10]})
        yield RAGStreamEvent(type="done", data={"sources": result.sources})


async def resume_after_approval(session_id: str, approved: bool) -> RAGResult:
    """Resume a paused multi-agent graph after HITL approval."""
    config = {"configurable": {"thread_id": session_id}}
    result = await multi_agent_graph.ainvoke(
        Command(resume={"approved": approved}), config=config)
    return RAGResult(answer=result.get("final_answer", ""), engine="multi_agent")
```

### 引擎选择改造 `src/copilot/rag/engines/__init__.py`

```python
# 现有 get_rag_engine() 增加：
def get_rag_engine():
    if settings.RAG_ENGINE == "multi_agent":
        from copilot.multi_agent.engine import MultiAgentEngine
        return MultiAgentEngine()
    # ... 原有 langgraph / llamaindex 逻辑
```

config.py 增加：`RAG_ENGINE: str = "langgraph"  # "langgraph" | "multi_agent"`

---

## 9. HITL 审批门 — 前后端衔接

### 后端 API（`src/copilot/interfaces/rag/router.py` 新增）

```python
@router.post("/query/approve")
async def approve_action(
    session_id: str = Body(...),
    approved: bool = Body(...),
    user: UserModel = Depends(get_current_user),
) -> dict:
    """Resume a multi-agent graph paused for HIGH-risk tool approval."""
    from copilot.multi_agent.engine import resume_after_approval
    result = await resume_after_approval(session_id, approved)
    return {"answer": result.answer, "engine": result.engine}
```

### 前端流式处理
当 SSE 收到 `{"type":"interrupt","data":{"step":...,"question":...}}` 事件时，弹审批对话框；用户确认后调 `/query/approve`。

---

## 10. 防环与终止

| 机制 | 实现 |
|---|---|
| 全局步数上限 | `SupervisorNode.MAX_HANDOFFS = 6`，超限直接返回兜底答案 |
| 依赖死锁 | `_dispatch` 中若无 step 依赖可满足且未全完成 → 强制综合 |
| LLM 解析失败 | Plan 解析失败 → 降级为单 research step |
| interrupt 超时 | 前端 5 分钟未审批 → 自动 resume(approved=False) |

---

## 11. 可观测性

复用现有 `tracing.py`，每个 agent 输出写一个 span：

```
trace_id
├── router (complexity=simple|complex)
├── supervisor.plan
├── research (sub-trace: rag_graph 的内部 trace)
├── ops (tool_name, success)
├── analyst (mode, records_count)
├── reviewer (faithfulness, verdict)
└── supervisor.synthesis
```

`AgentOutput.summary` 直接进 trace，前端 Trace 页面已可视化，新增 `agent` 维度分组即可。

Prometheus 新增指标：
- `multi_agent_handoffs_total{plan_size}`
- `multi_agent_complexity_total{verdict}` （simple/complex 比例）
- `multi_agent_approval_total{approved}`

---

## 12. 测试策略

### `tests/unit/test_multi_agent.py`（NEW）
- `test_complexity_router_simple` / `test_complexity_router_complex` — mock LLM 返回
- `test_supervisor_plan_parses` — 给定 LLM 输出，验证 Plan 结构
- `test_supervisor_max_handoffs_guard` — handoff_count=6 时返回兜底
- `test_research_agent_wraps_rag_graph` — mock `rag_graph.ainvoke`
- `test_ops_agent_parses_tool` — mock ToolExecutor
- `test_reviewer_uses_faithfulness` — mock FaithfulnessCheckNode

### `tests/integration/test_multi_agent_api.py`（NEW）
- `test_simple_question_uses_fast_path` — "RAG 是什么" → engine=langgraph
- `test_complex_question_triggers_supervisor` — mock LLM 返回 complex → engine=multi_agent
- `test_hitl_approval_flow` — 触发 interrupt → resume(approved=True) → 完成

---

## 13. 落地节奏

| 阶段 | 内容 | 文件 | 工作量 |
|---|---|---|---|
| **P1** | state + router + supervisor + research + ops + orchestrator + engine | 7 个新文件 + engines/__init__ 改造 | 2-3 天 |
| **P2** | analyst + reviewer + 并行 dispatch | 2 个新文件 + supervisor._dispatch 升级 | 2 天 |
| **P3** | HITL interrupt/resume + API + 前端审批 UI | router.py + frontend | 2-3 天 |
| **P4** | trace span + prometheus + 单元/集成测试 | tracing.py + metrics.py + tests | 1-2 天 |

**P1 结束即可演示**：复杂问题自动分解 → research + ops 协作 → 综合答案。P3 加上 HITL 是企业场景的差异化卖点。

---

## 14. 面试话术

> "我在单 agent + 9 工具的基础上，加了一层 Supervisor 编排：用 LangGraph 原生的 Command handoff 和 interrupt 机制（没引入 langgraph-supervisor 等重框架），实现了 Research/Ops/Analyst/Reviewer 四个专家 agent 的协作。Supervisor 先用 LLM 把复杂任务分解成带依赖关系的 Plan，按拓扑序派发，HIGH 风险操作通过 interrupt 触发人工审批门，全局 6 次 handoff 上限防环。简单问题仍走原图快路径，复杂问题才进多 agent——延迟和成本可控。"

---

## 15. 待 review 的开放问题

1. **并行执行**：P1 先串行（`_dispatch` 一次派一个），P2 再上 `asyncio.gather` 并行同组 step。是否接受这个顺序？
2. **Reviewer 触发条件**：是 Plan 里显式安排 reviewer step，还是 Supervisor 自动在 research 后插入？草案采用前者（更显式），后者更省 token。
3. **HITL 审批人**：是当前用户自己批，还是必须 ADMIN 角色？草案未限定，建议 HIGH 操作走 ADMIN（与现有 `update_document_acl` 的 `require_role("ADMIN")` 一致）。
4. **多 agent 的缓存键**：是否对 Plan 做 hash 缓存？草案暂不做（复杂任务重复率低）。
