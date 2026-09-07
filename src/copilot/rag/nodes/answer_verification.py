"""AnswerVerificationNode — runs the Answer Verification Layer post-generation.

Placed between ``answer_generation`` and ``faithfulness_check`` in the
StateGraph.  Reads ``state["answer"]``, ``state["graded_docs"]`` and
``state["metadata"]["citations"]``; writes ``state["metadata"]["verification"]``.

Behaviour per verdict (configurable via strategy metadata key
``verification_level``):

=============  ===========================================================
level          action
=============  ===========================================================
``"none"``     skip verification entirely (reserved; no current public profile)
``"basic"``    record the diagnostic metadata without mutating the answer
``"full"``     record full diagnostics; regeneration is currently disabled
=============  ===========================================================
"""

from __future__ import annotations

from typing import Any

from copilot.rag.answer_verification import VerificationResult, verify_answer


class AnswerVerificationNode:
    def __init__(self) -> None:
        self._verify = verify_answer

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        metadata: dict[str, Any] = state.get("metadata", {})
        level: str = metadata.get("verification_level", "basic")

        # Fast path: verification disabled for this strategy
        if level == "none":
            metadata["verification"] = {
                "verdict": "skipped",
                "level": level,
                "explanation": "verification disabled by strategy",
            }
            return {**state, "metadata": metadata}

        answer = state.get("answer", "")
        docs = state.get("graded_docs", [])
        citations = metadata.get("citations", [])

        result: VerificationResult = self._verify(answer, docs, citations)

        # Build the metadata record
        verification = {
            "verdict": result.verdict,
            "grounded_ratio": round(result.grounded_ratio, 3),
            "ungrounded_sentences": result.ungrounded_sentences[:10],
            "hallucination_flags": result.hallucination_flags[:10],
            "citation_coverage": round(result.citation_coverage, 3),
            "citation_validity": round(result.citation_validity, 3),
            "citation_correctness": round(result.citation_correctness, 3),
            "citation_completeness": round(result.citation_completeness, 3),
            "invalid_citations": result.invalid_citations[:10],
            "unsupported_cited_sentences": result.unsupported_cited_sentences[:10],
            "level": level,
            "explanation": result.explanation,
        }
        metadata["verification"] = verification

        # The verifier is a diagnostic/evaluation signal, not user-facing
        # ground truth.  Never append its heuristic verdict to a business answer:
        # that previously produced statements such as "0% has document support"
        # even when the answer quoted the retrieved budget document correctly.
        # Full-level regeneration via Command(goto=answer_generation) was
        # removed (BC-013): nodes return {**state}, so a Command update carrying the
        # full state plus answer_generation's own {**state} return both wrote
        # user_id/metadata in the same superstep -- last_value channels reject that
        # with INVALID_CONCURRENT_GRAPH_UPDATE. This only affected verification_level
        # "full" (deep_research), crashing it on every
        # fail verdict. Verification still records verdict/grounded_ratio/etc.
        if level == "full" and result.verdict == "fail":
            metadata["verification_regenerated"] = -1  # regeneration disabled
        return {**state, "metadata": metadata}
