"""Research agent — wraps the existing rag_graph as a subgraph."""

from __future__ import annotations

from typing import Any

from langgraph.types import Command

from copilot.multi_agent.state import AgentOutput


class ResearchAgent:
    """Runs the full RAG pipeline (intent → retrieval → generation) for a sub-question."""

    async def __call__(self, state: dict[str, Any]) -> Command:
        plan = state["plan"]
        step_idx = state["current_step"]
        task = plan["steps"][step_idx]["task"]
        user_id = state["user_id"]

        metadata = state.get("metadata", {})
        security_context = metadata.get("security_context") or {}
        tenant_id = str(
            metadata.get("tenant_id")
            or security_context.get("tenant_id")
            or "default"
        )
        # Each research step gets an isolated checkpoint namespace while still
        # remaining traceable to the parent conversation.
        research_session_id = f"{state['session_id']}:research:{step_idx}"
        try:
            # Resolve the engine lazily so startup can replace the in-memory
            # graph with the active Redis-checkpointed graph before execution.
            from copilot.rag.engines.langgraph_engine import LangGraphRAGEngine

            result = await LangGraphRAGEngine().query(
                question=task,
                user_id=user_id,
                session_id=research_session_id,
                tenant_id=tenant_id,
                acl_fingerprint=str(metadata.get("acl_fingerprint") or "default"),
                security_context_snapshot=security_context,
            )
            answer = result.answer
            sources = result.sources
            faithfulness_score = result.faithfulness_score
            verification = result.metadata.get("verification")
            success = bool(answer)
            summary = answer or "未检索到相关信息"
        except Exception as e:
            answer, sources, faithfulness_score = "", [], 0.0
            verification, success, summary = None, False, f"检索失败：{e}"

        output: AgentOutput = {
            "agent": "research", "task": task,
            "result": {
                "answer": answer,
                "sources": sources,
                "faithfulness_score": faithfulness_score,
                "verification": verification,
            },
            "summary": summary, "success": success, "step_index": step_idx,
        }
        return Command(goto="supervisor",
                       update={"agent_outputs": [output], "handoff_count": 1})
