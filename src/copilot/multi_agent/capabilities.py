"""Capability boundaries for the multi-agent runtime.

The planner assigns capabilities rather than open-ended personas.  Keeping the
catalog in code gives us one place to validate plans and tool access instead of
relying solely on prompt instructions.
"""

from __future__ import annotations

import re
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
        purpose="回答知识性问题并检索文档内容作为证据（按主题检索、解释制度、引用原文）",
        constraints=(
            "只读，不修改文档、权限或系统状态",
            "结论必须来自检索证据，并保留引用",
            "不执行文档对象操作（查看/上传/改ACL等用 ops）",
        ),
    ),
    "ops": AgentCapability(
        name="ops",
        purpose=(
            "执行针对文档对象的知识库管理操作（查看文档详情、上传、修改ACL、"
            "列表、处理知识缺口）；用户请求涉及具体文档对象的操作时必须首选 ops"
        ),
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


# Document-object operation verbs: when a step's task targets a specific
# document object with one of these verbs, ops owns it (see OPS_TOOL_NAMES).
# research answers questions ABOUT content; ops performs operations ON objects.
# The verb-object distance is bounded so a research step that merely MENTIONS
# a document in passing (e.g. "检索个人信息删除请求流程及相关文档") is not
# hijacked — only a tight verb+object phrase counts as an operation.
_DOC_OPERATION_PATTERN = re.compile(
    r"(查看|获取|调出|打开).{0,30}(详情|元数据|属性)"
    r"|(上传|导入|新建|创建|发布|删除|移除).{0,20}文档"
    r"|(修改|变更|更改|调整|设置|更新).{0,20}(ACL|权限|可见范围|访问控制)"
    r"|(ACL|权限|可见范围|访问控制).{0,8}(改|设|限制|调整|变更|更新)"
    r"|(列出|列举|罗列).{0,12}文档"
    r"|文档(列表|详情)"
)

# Research steps written by the planner almost always open with a
# content-seeking verb ("检索…/回答…/验证…"); an operation command never does.
_RESEARCH_TASK_PREFIX = re.compile(r"^(检索|查询|回答|解释|分析|复核|核对|检查|验证|汇总|研究|对比)")

# Explicit question/content-seeking markers: their presence means the step is
# genuinely a research question even if it mentions a document object.
_RESEARCH_MARKERS = re.compile(r"(是什么|什么是|哪些|多少|如何|怎么|为什么|含义|区别|规定|流程是|要求|标准)")


def requires_ops_agent(task: str) -> bool:
    """Whether a plan-step task is a document-object operation that ops owns.

    Heuristic contract (code-level, prompt-independent):
    a task requires ``ops`` when it matches a document-object operation verb
    AND does not carry question/content markers. ``查看X的详情`` matches the
    object-operation pattern; ``X的报销流程是什么`` does not (question marker).
    Steps opening with a content-seeking verb (检索/回答/验证…) are research
    regardless of any document mention.
    """

    normalized = (task or "").strip()
    if not normalized:
        return False
    if _RESEARCH_TASK_PREFIX.match(normalized):
        return False
    if _RESEARCH_MARKERS.search(normalized):
        return False
    return bool(_DOC_OPERATION_PATTERN.search(normalized))

