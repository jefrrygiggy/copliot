"""Research agent — wraps the existing rag_graph as a subgraph."""

from __future__ import annotations

import re
from typing import Any

from langgraph.types import Command

from copilot.multi_agent.state import AgentOutput


class ResearchAgent:
    """Runs the full RAG pipeline (intent → retrieval → generation) for a sub-question."""

    async def __call__(self, state: dict[str, Any]) -> Command[Any]:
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
                _forced_intent="knowledge",
            )
            answer = result.answer
            sources = result.sources
            faithfulness_score = result.faithfulness_score
            verification = result.metadata.get("verification")
            citations = result.metadata.get("citations", [])
            success = bool(answer)
            summary = answer or "未检索到相关信息"
        except Exception as e:
            answer, sources, faithfulness_score = "", [], 0.0
            citations = []
            verification, success, summary = None, False, f"检索失败：{e}"

        output: AgentOutput = {
            "agent": "research", "task": task,
            "result": {
                "answer": answer,
                "sources": sources,
                "faithfulness_score": faithfulness_score,
                "verification": verification,
                "citations": citations,
                "claims": self._extract_claims(answer),
            },
            "summary": summary, "success": success, "step_index": step_idx,
        }
        return Command(goto="supervisor",
                       update={"agent_outputs": [output], "handoff_count": 1})

    @staticmethod
    def _extract_claims(answer: str) -> list[dict[str, Any]]:
        """Expose an auditable claim list without asking another LLM to parse it."""

        claims: list[dict[str, Any]] = []
        for sentence in re.split(r"(?<=[。！？!?；;])|\n+", answer):
            text = sentence.strip()
            if len(text) <= 2:
                continue
            citation_indices = [
                int(index) for index in re.findall(r"\[(\d+)]", text)
            ]
            claims.append(
                {
                    "text": text,
                    "citation_indices": citation_indices,
                }
            )
        return claims
