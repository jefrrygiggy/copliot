"""Runtime-contract tests for the Multi-Agent orchestration path."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.types import Command, Send

from copilot.agent.tools import register_builtin_tools
from copilot.agent.tools.base import ToolResult
from copilot.agent.tools.registry import ToolRegistry
from copilot.multi_agent.capabilities import OPS_TOOL_NAMES, PLANNER_CAPABILITIES
from copilot.multi_agent.engine import MultiAgentEngine
from copilot.multi_agent.experts.analyst import AnalystAgent
from copilot.multi_agent.experts.ops import OpsAgent
from copilot.multi_agent.experts.quality import QualityGovernanceAgent
from copilot.multi_agent.experts.research import ResearchAgent
from copilot.multi_agent.experts.reviewer import ReviewerAgent
from copilot.multi_agent.orchestrator import build_multi_agent_graph
from copilot.multi_agent.router import ComplexityRouter
from copilot.multi_agent.state import MultiAgentState
from copilot.multi_agent.supervisor import SupervisorNode
from copilot.rag.engines.base import RAGResult
from copilot.rag.nodes.intent_analysis import IntentAnalysisNode


def _state() -> dict:
    return {
        "user_id": "user-1",
        "session_id": "session-1",
        "question": "报销流程是什么",
        "plan": {
            "steps": [{"agent": "research", "task": "检索报销流程", "depends_on": []}],
            "parallel_groups": [],
            "needs_human_approval": False,
        },
        "current_step": 0,
        "agent_outputs": [],
        "handoff_count": 0,
        "pending_approval": None,
        "final_answer": "",
        "metadata": {
            "tenant_id": "tenant-1",
            "acl_fingerprint": "acl-v1",
            "security_context": {"tenant_id": "tenant-1", "role_ids": ["employee"]},
        },
    }


def test_builtin_tool_bootstrap_is_complete_and_idempotent() -> None:
    original = dict(ToolRegistry._tools)
    ToolRegistry.clear()
    try:
        register_builtin_tools()
        register_builtin_tools()
        names = {item["name"] for item in ToolRegistry.list_tools()}
        assert names == {
            "search_documents",
            "ask_knowledge",
            "list_documents",
            "get_document_detail",
            "upload_document",
            "update_document_acl",
            "list_knowledge_gaps",
            "resolve_knowledge_gap",
            "run_evaluation",
        }
    finally:
        ToolRegistry.clear()
        ToolRegistry._tools.update(original)


def test_multi_agent_graph_enters_supervisor_without_duplicate_router() -> None:
    graph = build_multi_agent_graph()
    nodes = set(graph.get_graph().nodes)

    assert "supervisor" in nodes
    assert "complexity_router" not in nodes


async def test_research_uses_isolated_checkpoint_session_and_exposes_diagnostics() -> None:
    fake_engine = MagicMock()
    fake_engine.query = AsyncMock(
        return_value=RAGResult(
            answer="按制度提交申请 [1]",
            sources=[{"id": "chunk-1"}],
            faithfulness_score=0.93,
            metadata={"verification": {"verdict": "pass"}},
        )
    )

    with patch(
        "copilot.rag.engines.langgraph_engine.LangGraphRAGEngine",
        return_value=fake_engine,
    ):
        command = await ResearchAgent()(_state())

    fake_engine.query.assert_awaited_once_with(
        question="检索报销流程",
        user_id="user-1",
        session_id="session-1:research:0",
        tenant_id="tenant-1",
        acl_fingerprint="acl-v1",
        security_context_snapshot={"tenant_id": "tenant-1", "role_ids": ["employee"]},
        _forced_intent="knowledge",
    )
    result = command.update["agent_outputs"][-1]["result"]
    assert result["faithfulness_score"] == 0.93
    assert result["verification"]["verdict"] == "pass"
    assert result["claims"] == [
        {"text": "按制度提交申请 [1]", "citation_indices": [1]}
    ]


async def test_research_forced_intent_cannot_enter_action_executor() -> None:
    result = await IntentAnalysisNode()(
        {
            "question": "修改这份文档的权限",
            "metadata": {"forced_intent": "knowledge"},
        }
    )

    assert result["intent"] == "knowledge"


async def test_reviewer_reuses_research_score_without_duplicate_check() -> None:
    state = _state()
    state["plan"]["steps"][0] = {
        "agent": "reviewer",
        "task": "检查事实一致性",
        "depends_on": [0],
    }
    state["agent_outputs"] = [
        {
            "agent": "research",
            "task": "检索报销流程",
            "result": {
                "answer": "按制度提交申请 [1]",
                "sources": [{"id": "chunk-1"}],
                "faithfulness_score": 0.93,
                "verification": {"verdict": "pass"},
            },
            "summary": "完成",
            "success": True,
        }
    ]
    agent = ReviewerAgent()
    agent.checker = AsyncMock(side_effect=AssertionError("must reuse diagnostics"))

    command = await agent(state)

    agent.checker.assert_not_awaited()
    review = command.update["agent_outputs"][-1]["result"]
    assert review["faithfulness"] == 0.93
    assert review["verdict"] == "pass"


async def test_multi_agent_result_preserves_research_evidence() -> None:
    graph = MagicMock()
    graph.ainvoke = AsyncMock(
        return_value={
            "final_answer": "综合答案",
            "metadata": {"engine": "multi_agent"},
            "agent_outputs": [
                {
                    "agent": "research",
                    "result": {
                        "sources": [{"id": "chunk-1"}, {"id": "chunk-1"}],
                        "faithfulness_score": 0.88,
                    },
                },
                {
                    "agent": "reviewer",
                    "result": {"faithfulness": 0.88, "verdict": "pass"},
                },
            ],
        }
    )

    with patch(
        "copilot.multi_agent.engine.agent_orchestrator.get_multi_agent_graph",
        return_value=graph,
    ):
        result = await MultiAgentEngine()._query_multi_agent(
            question="综合分析制度",
            user_id="user-1",
            session_id="session-1",
            tenant_id="tenant-1",
            acl_fingerprint="acl-v1",
            security_context_snapshot={"tenant_id": "tenant-1"},
        )

    assert result.sources == [{"id": "chunk-1"}]
    assert result.faithfulness_score == 0.88


async def test_ops_uses_user_message_and_executes_selected_tool() -> None:
    state = _state()
    state["plan"]["steps"][0] = {
        "agent": "ops",
        "task": "列出当前知识库中的文档",
        "depends_on": [],
    }
    agent = OpsAgent()
    agent.llm = MagicMock()
    agent.llm.ainvoke = AsyncMock(
        return_value=AIMessage(
            content='{"tool_name":"list_documents","parameters":{"limit":5}}'
        )
    )
    agent.executor.execute = AsyncMock(
        return_value=ToolResult(success=True, data={"documents": [], "total": 0})
    )

    command = await agent(state)

    messages = agent.llm.ainvoke.await_args.args[0]
    assert any(isinstance(message, HumanMessage) for message in messages)
    output = command.update["agent_outputs"][0]
    assert output["success"] is True
    assert output["step_index"] == 0
    assert command.update["handoff_count"] == 1


async def test_quality_uses_user_message_and_tenant_scoped_gap_stats() -> None:
    state = _state()
    state["plan"]["steps"][0] = {
        "agent": "quality",
        "task": "统计当前知识缺口",
        "depends_on": [],
    }
    agent = QualityGovernanceAgent()
    agent.llm = MagicMock()
    agent.llm.ainvoke = AsyncMock(return_value=AIMessage(content="gap_stats"))
    session = MagicMock()
    session_context = MagicMock()
    session_context.__aenter__ = AsyncMock(return_value=session)
    session_context.__aexit__ = AsyncMock(return_value=None)
    gap_service = MagicMock()
    gap_service.get_statistics = AsyncMock(return_value={"total": 3})

    with (
        patch(
            "copilot.multi_agent.experts.quality.async_session_factory",
            return_value=session_context,
        ),
        patch(
            "copilot.multi_agent.experts.quality.KnowledgeGapService",
            return_value=gap_service,
        ),
    ):
        command = await agent(state)

    messages = agent.llm.ainvoke.await_args.args[0]
    assert any(isinstance(message, HumanMessage) for message in messages)
    gap_service.get_statistics.assert_awaited_once_with("tenant-1")
    output = command.update["agent_outputs"][0]
    assert output["success"] is True
    assert output["agent"] == "quality"


def test_analyst_name_remains_a_compatibility_alias() -> None:
    assert issubclass(AnalystAgent, QualityGovernanceAgent)


async def test_capability_router_keeps_single_operations_out_of_fast_rag() -> None:
    router = ComplexityRouter()
    router.llm = MagicMock()
    router.llm.ainvoke = AsyncMock(return_value=AIMessage(content="ops"))

    routed = await router({"question": "列出当前知识库中的文档", "metadata": {}})

    assert routed["metadata"]["entry_route"] == "ops"
    assert routed["metadata"]["complexity"] == "simple"


async def test_capability_router_rule_fallback_routes_analysis() -> None:
    router = ComplexityRouter()
    router.llm = MagicMock()
    router.llm.ainvoke = AsyncMock(side_effect=RuntimeError("provider unavailable"))

    routed = await router({"question": "统计知识缺口", "metadata": {}})

    assert routed["metadata"]["entry_route"] == "quality"


async def test_engine_preseeds_single_expert_plan() -> None:
    engine = MultiAgentEngine()
    engine.router = AsyncMock(
        return_value={
            "question": "列出文档",
            "metadata": {"entry_route": "ops", "complexity": "simple"},
        }
    )
    engine._query_multi_agent = AsyncMock(
        return_value=RAGResult(answer="完成", engine="multi_agent")
    )

    result = await engine.query("列出文档", "user-1", "session-1")

    assert result.answer == "完成"
    assert engine._query_multi_agent.await_args.kwargs["entry_agent"] == "ops"


async def test_supervisor_parallel_group_runs_concurrently() -> None:
    supervisor = SupervisorNode()
    supervisor.synthesis_llm = MagicMock()
    supervisor.synthesis_llm.ainvoke = AsyncMock(
        return_value=AIMessage(content="并行完成")
    )
    active = 0
    max_active = 0

    async def fake_expert(state: dict) -> Command:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.02)
        active -= 1
        index = state["current_step"]
        output = {
            "agent": state["plan"]["steps"][index]["agent"],
            "task": state["plan"]["steps"][index]["task"],
            "result": {},
            "summary": f"step-{index}",
            "success": True,
            "step_index": index,
        }
        return Command(
            goto="supervisor",
            update={"agent_outputs": [output], "handoff_count": 1},
        )

    graph = StateGraph(MultiAgentState)
    graph.add_node("supervisor", supervisor)
    graph.add_node("research", fake_expert)
    graph.add_node("quality", fake_expert)
    graph.set_entry_point("supervisor")
    graph.add_edge("supervisor", END)
    graph.add_edge("research", "supervisor")
    graph.add_edge("quality", "supervisor")
    compiled = graph.compile()
    state = _state()
    state["plan"] = {
        "steps": [
            {"agent": "research", "task": "检索", "depends_on": []},
            {"agent": "quality", "task": "统计", "depends_on": []},
        ],
        "parallel_groups": [[0, 1]],
        "needs_human_approval": False,
    }

    result = await compiled.ainvoke(state)

    assert max_active == 2
    assert result["final_answer"] == "并行完成"
    assert {output["step_index"] for output in result["agent_outputs"]} == {0, 1}


async def test_parallel_dispatch_uses_send_packets() -> None:
    state = _state()
    state["plan"] = {
        "steps": [
            {"agent": "research", "task": "检索", "depends_on": []},
            {"agent": "quality", "task": "统计", "depends_on": []},
        ],
        "parallel_groups": [[0, 1]],
        "needs_human_approval": False,
    }

    command = await SupervisorNode()._dispatch(state)

    assert isinstance(command, Command)
    assert len(command.goto) == 2
    assert all(isinstance(packet, Send) for packet in command.goto)


def test_capability_catalog_separates_ops_from_quality_tools() -> None:
    assert set(PLANNER_CAPABILITIES) == {"research", "ops", "quality", "reviewer"}
    assert "run_evaluation" not in OPS_TOOL_NAMES
    assert "list_knowledge_gaps" not in OPS_TOOL_NAMES


# ---------------------------------------------------------------------------
# Fix 2: denied HIGH-risk approval renders a structured rejection
# ---------------------------------------------------------------------------


async def test_ops_denied_approval_renders_structured_rejection() -> None:
    """A denied approval must leave a structured, non-empty ops output.

    Reproduces the high_risk_approval 0/5 failure mode: without a rendered
    rejection the synthesis node sees empty agent_outputs and the final
    answer stays empty.
    """

    state = _state()
    state["plan"]["steps"][0] = {
        "agent": "ops",
        "task": "将测试文档finance_budget_2026的ACL改为仅角色ENGINEER可见",
        "depends_on": [],
    }
    agent = OpsAgent()
    agent.llm = MagicMock()
    agent.llm.ainvoke = AsyncMock(
        return_value=AIMessage(
            content='{"tool_name":"update_document_acl","parameters":{"document_id":"d1"}}'
        )
    )
    agent.executor.execute = AsyncMock()

    with patch("copilot.multi_agent.experts.ops.interrupt", return_value={"approved": False}):
        command = await agent(state)

    output = command.update["agent_outputs"][0]
    assert output["agent"] == "ops"
    assert output["success"] is False
    assert output["result"]["cancelled"] is True
    assert output["summary"].strip()  # non-empty structured rejection text
    assert "拒绝" in output["summary"]
    # The HIGH-risk tool itself must never run.
    agent.executor.execute.assert_not_awaited()


async def test_ops_rejects_tool_outside_capability_allowlist() -> None:
    state = _state()
    state["plan"]["steps"][0] = {
        "agent": "ops",
        "task": "运行一次评测",
        "depends_on": [],
    }
    agent = OpsAgent()
    agent.llm = MagicMock()
    agent.llm.ainvoke = AsyncMock(
        return_value=AIMessage(
            content='{"tool_name":"run_evaluation","parameters":{}}'
        )
    )
    agent.executor.execute = AsyncMock()

    command = await agent(state)

    output = command.update["agent_outputs"][0]
    assert output["success"] is False
    assert output["result"]["error"] == "capability_boundary_violation"
    agent.executor.execute.assert_not_awaited()


def test_supervisor_keeps_llm_selected_reviewer_and_enforces_research_dependency() -> None:
    plan = SupervisorNode()._parse_plan(
        """{
          "steps": [
            {"agent":"research","task":"检索制度","depends_on":[]},
            {"agent":"analyst","task":"统计缺口","depends_on":[]},
            {"agent":"reviewer","task":"核查制度结论","depends_on":[]}
          ],
          "parallel_groups":[[0,1],[2]],
          "needs_human_approval":false
        }"""
    )

    assert [step["agent"] for step in plan["steps"]] == [
        "research",
        "quality",
        "reviewer",
    ]
    assert plan["steps"][2]["depends_on"] == [0]


# ---------------------------------------------------------------------------
# Fix 1: planner tool-ownership semantics (ops_then_verify failure mode)
# ---------------------------------------------------------------------------


class TestRequiresOpsAgent:
    """``requires_ops_agent`` is the code-level ownership check."""

    @pytest.mark.parametrize(
        "task",
        [
            "查看company_handbook的详情",
            "获取finance_budget_2026的元数据",
            "上传新员工入职文档",
            "将测试文档finance_budget_2026的ACL改为仅角色ENGINEER可见",
            "列出所有文档",
        ],
    )
    def test_document_object_operations_require_ops(self, task: str) -> None:
        from copilot.multi_agent.capabilities import requires_ops_agent

        assert requires_ops_agent(task) is True

    @pytest.mark.parametrize(
        "task",
        [
            "公司差旅报销流程是什么",
            "检索其中的关键规定",
            "假期制度有哪些规定",
            "解释绩效等级的含义",
            "核对来源",
        ],
    )
    def test_content_questions_stay_research(self, task: str) -> None:
        from copilot.multi_agent.capabilities import requires_ops_agent

        assert requires_ops_agent(task) is False


def test_supervisor_reassigns_doc_operation_step_to_ops() -> None:
    """A document-object operation planned as research must run on ops.

    Reproduces the ops_then_verify 0/10 failure mode: the LLM planner
    assigned "查看X的详情" to research; the code-level check reassigns it.
    """

    plan = SupervisorNode()._parse_plan(
        """{
          "steps": [
            {"agent":"research","task":"查看company_handbook的详情","depends_on":[]},
            {"agent":"research","task":"检索其中的关键规定并核对来源","depends_on":[0]},
            {"agent":"reviewer","task":"复核结论","depends_on":[1]}
          ],
          "parallel_groups":[[0],[1],[2]],
          "needs_human_approval":false
        }"""
    )

    assert [step["agent"] for step in plan["steps"]] == ["ops", "research", "reviewer"]


def test_supervisor_keeps_genuine_research_steps_unchanged() -> None:
    """Content-question steps must NOT be hijacked into ops."""

    plan = SupervisorNode()._parse_plan(
        """{
          "steps": [
            {"agent":"research","task":"员工手册中关于报销流程的规定是什么","depends_on":[]}
          ],
          "parallel_groups":[[0]],
          "needs_human_approval":false
        }"""
    )

    assert plan["steps"][0]["agent"] == "research"


# ---------------------------------------------------------------------------
# Fix 3 iteration: reviewer guarantee + narrower hijack pattern
# ---------------------------------------------------------------------------


def test_review_requested_appends_reviewer_step() -> None:
    """An explicit user verification request must yield a reviewer step.

    Reproduces the research_reviewer regression: the planner dropped the
    reviewer on "请检索并复核结论" questions.
    """

    plan = SupervisorNode()._parse_plan(
        """{
          "steps": [
            {"agent":"research","task":"检索新员工账号开通流程","depends_on":[]}
          ],
          "parallel_groups":[[0]],
          "needs_human_approval":false
        }""",
        question="新研发员工如何完成账号开通？ 请检索并复核结论。",
    )

    assert [step["agent"] for step in plan["steps"]] == ["research", "reviewer"]
    assert plan["steps"][1]["depends_on"] == [0]


def test_reviewer_not_duplicated_when_planner_already_added_one() -> None:
    plan = SupervisorNode()._parse_plan(
        """{
          "steps": [
            {"agent":"research","task":"检索账号开通流程","depends_on":[]},
            {"agent":"reviewer","task":"复核结论","depends_on":[0]}
          ],
          "parallel_groups":[[0],[1]],
          "needs_human_approval":false
        }""",
        question="新研发员工如何完成账号开通？ 请检索并复核结论。",
    )

    assert [step["agent"] for step in plan["steps"]] == ["research", "reviewer"]


def test_no_reviewer_appended_without_explicit_request() -> None:
    plan = SupervisorNode()._parse_plan(
        """{
          "steps": [
            {"agent":"research","task":"检索账号开通流程","depends_on":[]}
          ],
          "parallel_groups":[[0]],
          "needs_human_approval":false
        }""",
        question="新研发员工如何完成账号开通？",
    )

    assert [step["agent"] for step in plan["steps"]] == ["research"]


def test_research_task_with_incidental_doc_mention_not_hijacked() -> None:
    """A research step that merely mentions documents must stay research.

    Regression case: "检索个人信息删除请求从受理到备份清除的流程及相关文档"
    was hijacked to ops by the old greedy pattern.
    """

    from copilot.multi_agent.capabilities import requires_ops_agent

    assert requires_ops_agent(
        "检索个人信息删除请求从受理到备份清除的流程及相关文档"
    ) is False


def test_verification_step_not_hijacked_to_ops() -> None:
    """"验证访问范围" is a content check, not a document-object operation."""

    from copilot.multi_agent.capabilities import requires_ops_agent

    assert requires_ops_agent("验证访问范围是否生效") is False


def test_quality_plan_appends_reviewer() -> None:
    """Plans with a quality-evaluation step must end with a reviewer check.

    research_quality_parallel failure mode: expected
    [research, quality, reviewer] but the planner omitted the reviewer.
    """

    plan = SupervisorNode()._parse_plan(
        """{
          "steps": [
            {"agent":"research","task":"检索客户支持阶段流程","depends_on":[]},
            {"agent":"quality","task":"分析相关知识缺口和评测指标","depends_on":[0]}
          ],
          "parallel_groups":[[0],[1]],
          "needs_human_approval":false
        }"""
    )

    assert [step["agent"] for step in plan["steps"]] == ["research", "quality", "reviewer"]
    assert plan["steps"][2]["depends_on"] == [1]


async def test_degraded_plan_keeps_reviewer_guarantee() -> None:
    """The JSON-parse-failure fallback must also honor the reviewer contract.

    research_reviewer rows w-03/08/09/10 hit the degraded single-research
    plan and lost the reviewer despite the explicit "复核" request.
    """

    node = SupervisorNode()
    node.llm = MagicMock()
    node.llm.ainvoke = AsyncMock(return_value=AIMessage(content="not json"))

    command = await node({"question": "远程办公时如何访问生产系统？ 请检索并复核结论。"})

    plan = command.update["plan"]
    assert [step["agent"] for step in plan["steps"]] == ["research", "reviewer"]
    assert plan["steps"][1]["depends_on"] == [0]
