"""Build the multi-agent orchestration graph."""

from __future__ import annotations

import logging
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph

from copilot.multi_agent.experts.analyst import AnalystAgent
from copilot.multi_agent.experts.ops import OpsAgent
from copilot.multi_agent.experts.quality import QualityGovernanceAgent
from copilot.multi_agent.experts.research import ResearchAgent
from copilot.multi_agent.experts.reviewer import ReviewerAgent
from copilot.multi_agent.state import MultiAgentState
from copilot.multi_agent.supervisor import SupervisorNode

logger = logging.getLogger(__name__)


def build_multi_agent_graph(checkpointer: Any = None) -> Any:
    graph: Any = StateGraph(MultiAgentState)

    # 节点
    graph.add_node("supervisor", SupervisorNode())
    graph.add_node("research", ResearchAgent())
    graph.add_node("ops", OpsAgent())
    graph.add_node("quality", QualityGovernanceAgent())
    # Keep the legacy node so Redis checkpoints created before the rename can
    # still resume safely.
    graph.add_node("analyst", AnalystAgent())
    graph.add_node("reviewer", ReviewerAgent())

    # MultiAgentEngine already performed the simple/complex decision. Entering
    # through Supervisor avoids paying for the same LLM classification twice.
    graph.set_entry_point("supervisor")

    # supervisor 用 Command 动态 handoff，不需要静态 conditional edge
    # 但 LangGraph 要求每个节点有出口；supervisor 内部用 Command(goto=...) 控制流
    # 出口设为 END（Command 会覆盖）
    graph.add_edge("supervisor", END)
    graph.add_edge("research", "supervisor")
    graph.add_edge("ops", "supervisor")
    graph.add_edge("quality", "supervisor")
    graph.add_edge("analyst", "supervisor")
    graph.add_edge("reviewer", "supervisor")

    # interrupt_after：ops 节点的 HIGH 风险审批在 supervisor._dispatch 内用 interrupt() 触发
    return graph.compile(checkpointer=checkpointer)


_checkpointer: Any = InMemorySaver()
multi_agent_graph = build_multi_agent_graph(_checkpointer)


def get_multi_agent_graph() -> Any:
    """Return the active graph, which is swapped to Redis during startup."""
    return multi_agent_graph


async def initialize_multi_agent_checkpointer(redis_url: str) -> bool:
    """Use a durable Redis checkpointer, falling back to process memory."""
    global _checkpointer, multi_agent_graph
    try:
        from langgraph.checkpoint.redis.aio import AsyncRedisSaver

        saver = AsyncRedisSaver(redis_url=redis_url)
        await saver.__aenter__()
        _checkpointer = saver
        multi_agent_graph = build_multi_agent_graph(saver)
        return True
    except Exception:
        logger.warning("Redis multi-agent checkpointer unavailable; using memory", exc_info=True)
        _checkpointer = InMemorySaver()
        multi_agent_graph = build_multi_agent_graph(_checkpointer)
        return False


async def close_multi_agent_checkpointer() -> None:
    if hasattr(_checkpointer, "__aexit__"):
        await _checkpointer.__aexit__(None, None, None)
