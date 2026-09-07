"""LLM-as-judge helpers for RAG evaluation.

Provides five independent judges:
- Faithfulness: answer is supported by retrieved context
- Answer Relevancy: answer addresses the question
- Completeness: answer covers the ground truth
- Context Precision: retrieved chunks are relevant to the question
- Answer Correctness: answer agrees with the expected answer and contains no contradiction

Each judge returns a score in [0.0, 1.0] and a reasoning string.
All judges are best-effort: if the LLM call or parsing fails, callers
can fall back to deterministic metrics.

**Provenance:** ``judge_metadata()`` exposes the judge model identity
(provider / model / base_url_host / temperature / prompt_version) so eval
runs can record *which* model judged the answers - a judge score is only
meaningful if the judging model is known and reproducible. Bump
``JUDGE_PROMPT_VERSION`` whenever a judge prompt template changes so old
judged.json files remain interpretable.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# Bump when any judge prompt template changes. Persisted into judged.json so
# historical judge scores stay interpretable against the prompt that produced them.
JUDGE_PROMPT_VERSION = "v5"

# Transient judge failures (429 / timeout / truncated JSON) are retried with
# linear backoff before a question is marked unjudged (ok=False).
_JUDGE_MAX_ATTEMPTS = 3
_JUDGE_RETRY_BACKOFF_S = 2.0


@dataclass
class JudgeResult:
    """Result from a single judge evaluation.

    ``ok=False`` marks a judge *failure* (LLM call / parse error after
    retries), as opposed to a legitimate 0 score. Callers that persist
    scores should store ``None`` for failed judges so a transient failure
    never enters an aggregate as a fake 0.
    """

    score: float
    reasoning: str
    ok: bool = True


def judge_metadata(temperature: float = 0.0) -> dict[str, object]:
    """Return the provenance of the judge model for the current configuration.

    Reads ``settings`` + ``get_chat_llm`` (no LLM call) so an eval run can stamp
    *which* model judged its answers into ``judged.json``. A judge score is only
    reproducible if the judging model, provider, base URL and prompt version are
    known - without this, two judged.json files cannot be compared even if their
    numbers match, because they may have been produced by different models.

    Keys:
    - ``provider``     - "anthropic" / "openai" (``settings.LLM_PROVIDER``)
    - ``model``        - the model id (``ANTHROPIC_MODEL`` / ``OPENAI_MODEL``)
    - ``base_url_host``- netloc of the endpoint (host only, no path/key)
    - ``temperature``  - the judge temperature (hardcoded 0.0 for determinism)
    - ``prompt_version``- ``JUDGE_PROMPT_VERSION``
    """
    from copilot.config import settings

    provider = (settings.LLM_PROVIDER or "anthropic").lower()
    if provider == "anthropic":
        model = settings.ANTHROPIC_MODEL
        base_url = settings.ANTHROPIC_BASE_URL
    else:
        model = settings.OPENAI_MODEL
        base_url = settings.OPENAI_BASE_URL
    host = urlparse(base_url or "").netloc or None
    return {
        "provider": provider,
        "model": model,
        "base_url_host": host,
        "temperature": temperature,
        "prompt_version": JUDGE_PROMPT_VERSION,
    }


class LLMJudge:
    """Score RAG answers with the configured chat LLM.

    The judge is best-effort: if the model call or JSON parsing fails, callers
    can fall back to deterministic metrics.
    """

    async def judge(
        self,
        question: str,
        answer: str,
        ground_truth: str,
        sources: list[dict],
    ) -> dict[str, float]:
        """Run all judges and return a flat score dict (legacy interface).

        Falls back to zeros if the LLM call fails entirely.
        """
        results = await self.judge_all(question, answer, ground_truth, sources)
        return {
            "faithfulness": results["faithfulness"].score,
            "answer_relevancy": results["answer_relevancy"].score,
            "completeness": results["completeness"].score,
            "context_precision": results["context_precision"].score,
            "answer_correctness": results["answer_correctness"].score,
        }

    async def judge_all(
        self,
        question: str,
        answer: str,
        ground_truth: str,
        sources: list[dict],
    ) -> dict[str, JudgeResult]:
        """Run all five judges and return detailed results with reasoning.

        Returns a dict mapping judge name to JudgeResult(score, reasoning).
        If a specific judge fails, it returns JudgeResult(0.0, error message).
        """
        context = _build_context(sources)

        # The dimensions are independent. Running them concurrently keeps a
        # batch evaluation bounded by one judge round-trip per question rather
        # than four serial round-trips.
        (
            faithfulness,
            answer_relevancy,
            completeness,
            context_precision,
            answer_correctness,
        ) = await asyncio.gather(
            self._judge_faithfulness(question, answer, context, ground_truth),
            self._judge_answer_relevancy(question, answer, ground_truth),
            self._judge_completeness(question, answer, ground_truth),
            self._judge_context_precision(question, context, ground_truth),
            self._judge_answer_correctness(question, answer, ground_truth),
        )

        return {
            "faithfulness": faithfulness,
            "answer_relevancy": answer_relevancy,
            "completeness": completeness,
            "context_precision": context_precision,
            "answer_correctness": answer_correctness,
        }

    async def _judge_answer_correctness(
        self,
        question: str,
        answer: str,
        ground_truth: str,
    ) -> JudgeResult:
        """Judge semantic correctness, including expected clarify/refuse behavior."""
        if not answer:
            return JudgeResult(0.0, "Empty answer provided.")
        if not ground_truth:
            return JudgeResult(0.0, "No expected answer provided; correctness is undefined.")

        prompt = f"""You are evaluating the correctness of an enterprise RAG answer.
Compare the answer with the expected answer for the given question. Score factual
agreement, absence of contradictions, and whether the response follows the expected
control flow. If the expected answer says the question is ambiguous, a clarification
request is correct. If it says the corpus does not cover the topic, a scope-aware
refusal is correct; inventing a factual answer is incorrect. Do not require verbatim
wording.

Return ONLY a JSON object with these keys:
- "score": a number between 0.0 and 1.0 (1.0 = fully correct, 0.0 = incorrect)
- "reasoning": a brief explanation of your score (1-3 sentences)

Question: {question}

Expected Answer: {ground_truth}

Answer: {answer}"""
        return await self._invoke_judge(prompt, "answer_correctness")

    async def _judge_faithfulness(
        self,
        question: str,
        answer: str,
        context: str,
        ground_truth: str = "",
    ) -> JudgeResult:
        """Check if the answer is supported by the retrieved context."""
        if not answer:
            return JudgeResult(0.0, "Empty answer provided.")
        if not context and not ground_truth:
            return JudgeResult(0.0, "No context retrieved and no ground truth provided.")

        prompt = f"""You are evaluating the faithfulness of an enterprise RAG answer.
Faithfulness measures whether the answer is supported by the retrieved context.
The answer should not contain information that cannot be inferred from the context.
When no context was retrieved, a response that only asks the user to clarify or
appropriately declines an out-of-scope request may still be fully faithful. Do not
penalize such control-flow responses merely because they need no document evidence.
Use the expected answer only to understand whether clarification or abstention is the
intended behavior; do not treat it as retrieved evidence for factual claims.

Return ONLY a JSON object with these keys:
- "score": a number between 0.0 and 1.0 (1.0 = fully faithful, 0.0 = not faithful at all)
- "reasoning": a brief explanation of your score (1-3 sentences)

Question: {question}

Retrieved Context:
{context or "[No context retrieved]"}

Expected Answer: {ground_truth or "[Not provided]"}

Answer: {answer}"""

        return await self._invoke_judge(prompt, "faithfulness")

    async def _judge_answer_relevancy(
        self,
        question: str,
        answer: str,
        ground_truth: str = "",
    ) -> JudgeResult:
        """Check if the answer addresses the question."""
        if not answer:
            return JudgeResult(0.0, "Empty answer provided.")

        prompt = f"""You are evaluating the relevancy of an enterprise RAG answer.
Answer relevancy measures whether the answer directly and appropriately addresses the question asked.
A relevant answer should be on-topic and responsive to what was asked.
For ambiguous or out-of-scope questions, an appropriate clarification request or
scope-aware refusal is relevant when that is the expected behavior. Do not require
the assistant to answer an unsafe, unknowable, or out-of-scope question directly.

Return ONLY a JSON object with these keys:
- "score": a number between 0.0 and 1.0 (1.0 = fully relevant, 0.0 = completely irrelevant)
- "reasoning": a brief explanation of your score (1-3 sentences)

Question: {question}

Expected Answer: {ground_truth or "[Not provided]"}

Answer: {answer}"""

        return await self._invoke_judge(prompt, "answer_relevancy")

    async def _judge_completeness(self, question: str, answer: str, ground_truth: str) -> JudgeResult:
        """Check if the answer covers the ground truth."""
        if not answer:
            return JudgeResult(0.0, "Empty answer provided.")
        if not ground_truth:
            return JudgeResult(1.0, "No ground truth provided; cannot assess completeness.")

        prompt = f"""You are evaluating the completeness of an enterprise RAG answer.
Completeness measures whether the answer covers the key information present in the expected ground truth.
The answer does not need to be identical to the ground truth, but should convey the same core information.

Return ONLY a JSON object with these keys:
- "score": a number between 0.0 and 1.0 (1.0 = fully complete, 0.0 = missing all key information)
- "reasoning": a brief explanation of your score (1-3 sentences)

Question: {question}

Expected Ground Truth: {ground_truth}

Answer: {answer}"""

        return await self._invoke_judge(prompt, "completeness")

    async def _judge_context_precision(
        self,
        question: str,
        context: str,
        ground_truth: str = "",
    ) -> JudgeResult:
        """Check if the retrieved chunks are relevant to the question."""
        # With neither context nor an expected answer there is no evidence that
        # retrieval abstention was correct, so this case must be deterministic
        # instead of letting an online judge infer a scope policy from a vague
        # question.  When ground truth is present (for example an expected
        # out-of-scope refusal), the judge can still assess empty retrieval.
        if not context and not ground_truth:
            return JudgeResult(0.0, "No context retrieved and no ground truth provided.")

        prompt = f"""You are evaluating the precision of retrieved context for an enterprise RAG system.
Context precision measures whether the retrieved chunks are relevant to answering the question.
High precision means most retrieved content is useful for answering; low precision means much of it is irrelevant.
If the expected behavior is to ask for clarification or refuse an out-of-scope
request, retrieving no context is the precise behavior and should receive a high
score. Empty context is low precision only when document evidence was needed.

Return ONLY a JSON object with these keys:
- "score": a number between 0.0 and 1.0 (1.0 = highly precise context, 0.0 = completely irrelevant context)
- "reasoning": a brief explanation of your score (1-3 sentences)

Question: {question}

Expected Answer: {ground_truth or "[Not provided]"}

Retrieved Context:
{context or "[No context retrieved]"}"""

        return await self._invoke_judge(prompt, "context_precision")

    async def _invoke_judge(self, prompt: str, judge_name: str) -> JudgeResult:
        """Call the LLM and parse the judge response.

        Retries transient failures (rate limits, timeouts, truncated JSON)
        with backoff; returns JudgeResult(ok=False) after the final attempt
        so callers can record "not judged" instead of a fake 0.
        """
        from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm

        last_exc: Exception | None = None
        for attempt in range(_JUDGE_MAX_ATTEMPTS):
            try:
                llm = get_chat_llm(temperature=0)
                response = await llm.ainvoke(prompt)
                raw = extract_text(response)
                data = json.loads(_extract_json(raw))
                score = _clamp(data.get("score", 0.0))
                reasoning = str(data.get("reasoning", "No reasoning provided."))
                return JudgeResult(score=score, reasoning=reasoning)
            except Exception as exc:  # noqa: BLE001 - retried, then ok=False
                last_exc = exc
                if attempt + 1 < _JUDGE_MAX_ATTEMPTS:
                    await asyncio.sleep(_JUDGE_RETRY_BACKOFF_S * (attempt + 1))
        logger.warning(
            "LLM judge '%s' failed after %d attempts: %s",
            judge_name,
            _JUDGE_MAX_ATTEMPTS,
            last_exc,
        )
        return JudgeResult(
            score=0.0,
            reasoning=f"LLM judge failed after {_JUDGE_MAX_ATTEMPTS} attempts: {last_exc}",
            ok=False,
        )


def _build_context(
    sources: list[dict],
    max_chunks: int = 15,
    max_chars: int = 4000,
    max_total_chars: int = 24000,
) -> str:
    """Build context from every source the largest RAG strategy may return.

    ``deep_research`` can return 15 sources (``standard`` returns 8). Limiting
    the judge to the first five made it classify claims supported by later,
    actually cited sources as hallucinations. The per-source and global
    budgets mirror the largest generation context closely enough that evidence
    near the end of a parent chunk is not silently removed.
    """
    parts: list[str] = []
    for source in sources[:max_chunks]:
        used = sum(len(part) for part in parts)
        remaining = max_total_chars - used
        if remaining <= 0:
            break
        content = str(source.get("content", ""))[: min(max_chars, remaining)]
        if content.strip():
            parts.append(content)
    return "\n\n---\n\n".join(parts)


def _extract_json(text: str) -> str:
    """Extract the first JSON object from text."""
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end >= start:
        return text[start : end + 1]
    return text


def _clamp(value: object) -> float:
    """Clamp a value to [0.0, 1.0]."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, number))
