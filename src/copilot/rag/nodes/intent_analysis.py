"""Intent analysis node — zero-LLM rule classification for graph routing."""

from __future__ import annotations

from typing import Any

_ACTION_PHRASES = (
    "上传文档",
    "删除文档",
    "修改权限",
    "设置权限",
    "列出所有文档",
    "查看知识缺口",
    "运行评估",
    "创建用户",
    "修改密码",
)
# Imperative verbs operating on knowledge-base objects. A question containing
# one of these is an *action request* unless it also carries an interrogative
# marker ("修改密码的规则是什么？" is knowledge about the rule, not a request).
_ACTION_VERBS = (
    "上传",
    "删除",
    "移除",
    "修改",
    "更改",
    "变更",
    "改成",
    "重置",
    "创建",
    "新建",
    "收回",
    "撤销",
    "开放",
    "关闭",
    "授予",
    "设置",
    "设为",
    "标记",
    "建立索引",
    "解决",
    "执行",
    "运行",
    "列出",
    "导出",
    "导入",
    "分配",
    "开通",
)
_INTERROGATIVE_MARKERS = (
    "怎么",
    "怎样",
    "如何",
    "什么",
    "哪些",
    "哪个",
    "多少",
    "为什么",
    "多久",
    "谁",
    "吗",
    "呢",
    "是否",
    "能不能",
    "可不可以",
)
# Bare demonstratives without a resolvable referent make a question
# unanswerable without clarification ("这个怎么申请" — which one?).
_BARE_DEMONSTRATIVES = (
    "这个",
    "那个",
    "这事",
    "上次说的",
    "之前说的",
    "刚才说的",
    "忘了叫什么",
)
# Concrete business objects. Generic words (流程/制度/规定/额度) are
# deliberately excluded: they do not identify *which* policy is meant.
_DOMAIN_NOUNS = (
    "报销", "请假", "年假", "病假", "事假", "婚假", "调休", "加班",
    "工资", "薪资", "绩效", "考勤", "合同", "采购", "供应商", "入职",
    "离职", "试用期", "转正", "差旅", "出差", "预算", "发票", "文档",
    "知识库", "密码", "用户", "评估", "评测", "指标", "备份",
    "恢复", "事故", "故障", "客户", "培训", "会议", "办公室", "网络",
    "发布", "上线", "部署", "安全", "审计", "审批", "账号", "工位",
    "门禁", "班车", "食堂", "邮箱", "电脑", "设备", "工时", "核心时间",
    "隐私", "留存", "核验",
)
_AMBIGUOUS_EXACT = {
    "",
    "怎么办",
    "怎么弄",
    "那个规定",
    "那个流程",
    "你知道的",
}
_AMBIGUOUS_MARKERS = ("那个什么", "你懂的", "说不清")
_CHAT_EXACT = {
    "你好",
    "您好",
    "嗨",
    "hello",
    "hi",
    "谢谢",
    "感谢",
    "再见",
    "早上好",
    "中午好",
    "下午好",
    "晚上好",
    "晚安",
    "回头见",
    "收到",
    "好的",
    "好呢",
    "明白了",
    "明白",
    "没问题",
    "先这样",
    "辛苦了",
    "辛苦啦",
    "多谢",
    "周末愉快",
    "很高兴见到你",
    "见到你很高兴",
}
_CHAT_CONTAINS = (
    "你是谁",
    "你叫什么",
    "你能做什么",
    "讲个笑话",
    "说个笑话",
    "今天心情",
    "心情怎么样",
    "你还好吗",
    "你好吗",
    "非常感谢",
    "十分感谢",
    "太感谢了",
    "感谢你的",
    "谢谢你的",
)


def classify_intent_by_rule(question: str) -> str:
    """Classify common enterprise intents deterministically.

    The assistant is knowledge-first, so an otherwise well-formed question
    defaults to ``knowledge``. This removes one serial LLM round trip from
    every RAG request and makes routing reproducible.

    Rule order matters:
    1. exact ambiguous markers (empty / "怎么办" / …);
    2. chat greetings and acknowledgments;
    3. imperative action verbs *without* an interrogative marker —
       "删除这份文档" is a request, "删除文档需要什么权限？" is a question;
    4. bare demonstratives or short interrogatives without a concrete
       business object — unanswerable without clarification;
    5. default: knowledge.
    """
    normalized = " ".join(question.strip().lower().split())
    compact = normalized.rstrip("。！？!? ")
    has_interrogative = any(marker in compact for marker in _INTERROGATIVE_MARKERS)
    has_domain_noun = any(noun in compact for noun in _DOMAIN_NOUNS)

    if compact in _AMBIGUOUS_EXACT or any(
        marker in compact for marker in _AMBIGUOUS_MARKERS
    ):
        return "ambiguous"
    if compact in _CHAT_EXACT or any(phrase in compact for phrase in _CHAT_CONTAINS):
        return "chat"
    if not has_interrogative and (
        any(phrase in compact for phrase in _ACTION_PHRASES)
        or any(verb in compact for verb in _ACTION_VERBS)
    ):
        return "action_required"
    if not has_domain_noun and (
        any(demonstrative in compact for demonstrative in _BARE_DEMONSTRATIVES)
        or (has_interrogative and len(compact) <= 6)
        or compact.endswith("怎么办")
        or (compact.startswith("帮我") and len(compact) <= 8)
    ):
        return "ambiguous"
    return "knowledge"


class IntentAnalysisNode:
    """Classifies the user's intent to route through the appropriate branch."""

    def __init__(self) -> None:
        pass

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        question = state.get("question", "")
        forced_intent = state.get("metadata", {}).get("forced_intent")
        intent = (
            forced_intent
            if forced_intent in {"knowledge", "chat", "ambiguous", "action_required"}
            else classify_intent_by_rule(question)
        )
        return {**state, "intent": intent}
