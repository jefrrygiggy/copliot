"""Capability boundaries for the multi-agent runtime.

The planner assigns capabilities rather than open-ended personas.  Keeping the
catalog in code gives us one place to validate plans and tool access instead of
relying solely on prompt instructions.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AgentCapability:
    """A capability exposed to the supervisor planner."""

    name: str
    purpose: str
    constraints: tuple[str, ...]


RESEARCH_TOOL_NAMES = frozenset(
    {
        "ask_knowledge",
        "search_documents",
        "get_document_detail",
    }
)

# Knowledge Ops may inspect document metadata in support of an operation, but it
# cannot run evaluations or browse knowledge gaps.  Those belong to Quality.
OPS_TOOL_NAMES = frozenset(
    {
        "list_documents",
        "get_document_detail",
        "upload_document",
        "update_document_acl",
        "resolve_knowledge_gap",
    }
)


PLANNER_CAPABILITIES: dict[str, AgentCapability] = {
    "research": AgentCapability(
        name="research",
        purpose="从企业知识库检索证据并回答事实性问题",
        constraints=(
            "只读，不修改文档、权限或系统状态",
            "结论必须来自检索证据，并保留引用",
        ),
    ),
    "ops": AgentCapability(
        name="ops",
        purpose="执行用户明确要求的知识库管理操作",
        constraints=(
            "仅调用受控的知识库管理工具",
            "高风险操作必须经过人工审批",
            "不负责RAG评测和知识缺口分析",
        ),
    ),
    "quality": AgentCapability(
        name="quality",
        purpose="运行RAG质量评测并分析知识缺口",
        constraints=(
            "只读分析，不修改文档和权限",
            "输出指标、问题归因和治理建议",
        ),
    ),
    "reviewer": AgentCapability(
        name="reviewer",
        purpose="在复杂或高风险问答中复核Research结论的证据一致性",
        constraints=(
            "只复核已有答案和证据，不检索新事实、不调用业务工具",
            "仅在跨文档、金额/制度/合规、结论冲突或用户明确要求核查时使用",
            "必须依赖需要复核的Research步骤",
        ),
    ),
}

LEGACY_AGENT_ALIASES = {"analyst": "quality"}


def canonical_agent_name(name: str) -> str:
    """Return the canonical capability name for current and legacy callers."""

    normalized = (name or "").strip().lower()
    return LEGACY_AGENT_ALIASES.get(normalized, normalized)


def planner_capabilities_prompt() -> str:
    """Render the code-owned capability catalog for the planning prompt."""

    lines: list[str] = []
    for capability in PLANNER_CAPABILITIES.values():
        constraints = "；".join(capability.constraints)
        lines.append(
            f"- {capability.name}: {capability.purpose}。边界：{constraints}。"
        )
    return "\n".join(lines)


def is_plannable_agent(name: str) -> bool:
    """Whether an agent may be selected by the LLM planner."""

    return canonical_agent_name(name) in PLANNER_CAPABILITIES
