"""RAG Orchestrator — strategy routing layer.

Analyzes the query (intent + complexity + latency budget) and selects a
``RAGStrategy`` that downstream graph nodes read from ``state["metadata"]``
to adapt their behaviour (retrieval mode, rerank, top-K, verification level).

This keeps the StateGraph itself strategy-agnostic: we only inject a
named strategy into metadata up front, no node graph changes required.
"""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Strategy dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RAGStrategy:
    """A complete RAG execution plan selected by the orchestrator.

    Fields are read by ``RetrievalNode``, the canonical rerank chain,
    ``AnswerGenerationNode`` and ``AnswerVerificationNode`` via
    ``state["metadata"]["rag_strategy"]`` and its individual keys.
    """

    name: str
    retrieval_mode: str  # currently always "hybrid"
    use_rerank: bool
    top_k_retrieval: int
    top_k_rerank: int
    use_cache: bool
    verification_level: str  # "none" | "basic" | "full"
    max_context_tokens: int
    max_chunks_per_document: int  # strategy-level source diversity cap (1-2)


# ---------------------------------------------------------------------------
# Strategy catalogue
# ---------------------------------------------------------------------------

FAST_FAQ = RAGStrategy(
    name="fast_faq",
    retrieval_mode="hybrid",
    use_rerank=True,
    top_k_retrieval=8,
    top_k_rerank=5,
    use_cache=True,
    verification_level="basic",
    max_context_tokens=1500,
    max_chunks_per_document=1,
)

STANDARD = RAGStrategy(
    name="standard",
    retrieval_mode="hybrid",
    use_rerank=True,
    top_k_retrieval=20,
    top_k_rerank=8,
    use_cache=True,
    verification_level="basic",
    max_context_tokens=3000,
    max_chunks_per_document=2,
)

PROCEDURAL = RAGStrategy(
    name="procedural",
    retrieval_mode="hybrid",
    use_rerank=True,
    top_k_retrieval=25,
    top_k_rerank=10,
    use_cache=True,
    verification_level="full",
    max_context_tokens=4000,
    max_chunks_per_document=2,
)

DEEP_RESEARCH = RAGStrategy(
    name="deep_research",
    retrieval_mode="hybrid",
    use_rerank=True,
    top_k_retrieval=40,
    top_k_rerank=15,
    use_cache=False,
    verification_level="full",
    max_context_tokens=6000,
    max_chunks_per_document=2,
)

LOW_LATENCY = RAGStrategy(
    name="low_latency",
    retrieval_mode="hybrid",
    use_rerank=True,
    top_k_retrieval=8,
    top_k_rerank=5,
    use_cache=True,
    verification_level="none",
    max_context_tokens=2000,
    max_chunks_per_document=1,
)

HIGH_ACCURACY = RAGStrategy(
    name="high_accuracy",
    retrieval_mode="hybrid",
    use_rerank=True,
    top_k_retrieval=40,
    top_k_rerank=15,
    use_cache=False,
    verification_level="full",
    max_context_tokens=6000,
    max_chunks_per_document=2,
)

# Map of override name → strategy (for API ``?strategy=high_accuracy``)
STRATEGY_MAP: dict[str, RAGStrategy] = {
    s.name: s
    for s in (FAST_FAQ, STANDARD, DEEP_RESEARCH, PROCEDURAL, LOW_LATENCY, HIGH_ACCURACY)
}


def classify_complexity_by_rule(question: str) -> str:
    """Classify query complexity without an LLM call."""
    normalized = " ".join(question.lower().split())
    complex_markers = (
        "综合分析",
        "详细分析",
        "对比",
        "比较",
        "区别",
        "优缺点",
        "为什么",
        "影响",
        "风险",
        "compare",
        "versus",
        "analyze",
        "why",
    )
    simple_markers = ("什么是", "定义", "含义", "谁是", "what is", "define")
    clauses = sum(normalized.count(mark) for mark in ("，", ",", "；", ";", "以及", "并且"))
    if len(normalized) >= 80 or clauses >= 2 or any(
        marker in normalized for marker in complex_markers
    ):
        return "complex"
    if len(normalized) <= 30 and any(
        marker in normalized for marker in simple_markers
    ):
        return "simple"
    return "moderate"


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class RAGOrchestrator:
    """Selects a ``RAGStrategy`` from query metadata.

    The implementation is rule-based (no LLM call) so it adds ~0 latency.
    Callers may pass an explicit ``strategy_name`` to force-override.
    """

    # Heuristic keyword bags — matched case-insensitively against the question.
    _FAQ_WORDS = ("什么是", "什么意思", "who is", "what is", "define")
    _PROCEDUAL_WORDS = ("如何", "怎么", "步骤", "how to", "steps to", "process")
    _COMPARE_WORDS = ("区别", "对比", "vs", "versus", "优缺点", "比较", "difference")
    _DEFINITION_WORDS = ("定义", "definition", "含义", "概念", "concept")

    def select_strategy(
        self,
        question: str,
        intent: str = "knowledge",
        complexity: str = "moderate",
        latency_budget: str = "normal",  # "normal" | "low" | "unlimited"
        strategy_name: str | None = None,
    ) -> RAGStrategy:
        """Return the best ``RAGStrategy`` for the given query profile.

        Parameters
        ----------
        question:
            The raw user question (used for cheap keyword heuristics).
        intent:
            Already classified intent from ``IntentAnalysisNode`` (if available).
        complexity:
            Query complexity (simple / moderate / complex), classified by the
            deterministic rule router before graph invocation.
        latency_budget:
            "low" forces ``LOW_LATENCY``. "unlimited" allows deep research.
        strategy_name:
            Explicit override (from ``?strategy=`` query param) wins over
            auto-selection when the name is known.
        """
        # 1. Explicit override wins
        if strategy_name and strategy_name in STRATEGY_MAP:
            return STRATEGY_MAP[strategy_name]

        # 2. Latency budget shortcut
        if latency_budget == "low":
            return LOW_LATENCY

        # 3. Chat / ambiguous intents — no retrieval needed, skip orchestrator
        if intent in ("chat", "ambiguous"):
            return FAST_FAQ

        # 4. Complexity shortcut
        if complexity == "simple":
            return self._refine_faq(question)
        if complexity == "complex":
            return HIGH_ACCURACY if latency_budget == "unlimited" else DEEP_RESEARCH

        # 5. Complexity == "moderate" — keyword-based refinement
        q = question.lower()
        if any(w in q for w in self._COMPARE_WORDS):
            return DEEP_RESEARCH
        if any(w in q for w in self._PROCEDUAL_WORDS):
            return PROCEDURAL
        if any(w in q for w in self._DEFINITION_WORDS):
            return STANDARD
        if any(w in q for w in self._FAQ_WORDS):
            return FAST_FAQ

        # Default
        return STANDARD

    def _refine_faq(self, question: str) -> RAGStrategy:
        """Decide between FAST_FAQ and STANDARD for simple queries."""
        q = question.lower()
        if any(w in q for w in self._DEFINITION_WORDS):
            return STANDARD
        return FAST_FAQ

    @staticmethod
    def to_metadata(strategy: RAGStrategy) -> dict[str, object]:
        """Flatten a strategy into ``state["metadata"]`` keys.

        Called by ``LangGraphRAGEngine`` before graph invocation. Downstream
        nodes read only the keys they care about.
        """
        return {
            "rag_strategy": strategy.name,
            "retrieval_mode": strategy.retrieval_mode,
            "use_rerank": strategy.use_rerank,
            "top_k": strategy.top_k_retrieval,
            "top_k_rerank": strategy.top_k_rerank,
            "use_cache": strategy.use_cache,
            "verification_level": strategy.verification_level,
            "context_max_tokens": strategy.max_context_tokens,
            "max_chunks_per_document": strategy.max_chunks_per_document,
        }


# ---------------------------------------------------------------------------
# Module-level convenience (single shared instance)
# ---------------------------------------------------------------------------

orchestrator = RAGOrchestrator()
