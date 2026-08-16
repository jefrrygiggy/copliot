"""LLM-as-judge helpers for RAG evaluation.

Provides four independent judges:
- Faithfulness: answer is supported by retrieved context
- Answer Relevancy: answer addresses the question
- Completeness: answer covers the ground truth
- Context Precision: retrieved chunks are relevant to the question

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

# Bump when any judge prompt template (faithfulness / answer_relevancy /
# completeness / context_precision) changes. Persisted into judged.json so
# historical judge scores stay interpretable against the prompt that produced them.
JUDGE_PROMPT_VERSION = "v1"


@dataclass
class JudgeResult:
    """Result from a single judge evaluation."""

    score: float
    reasoning: str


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
        }

    async def judge_all(
        self,
        question: str,
        answer: str,
        ground_truth: str,
        sources: list[dict],
    ) -> dict[str, JudgeResult]:
        """Run all four judges and return detailed results with reasoning.

        Returns a dict mapping judge name to JudgeResult(score, reasoning).
        If a specific judge fails, it returns JudgeResult(0.0, error message).
        """
        context = _build_context(sources)

        # The dimensions are independent. Running them concurrently keeps a
        # batch evaluation bounded by one judge round-trip per question rather
        # than four serial round-trips.
        faithfulness, answer_relevancy, completeness, context_precision = await asyncio.gather(
            self._judge_faithfulness(question, answer, context),
            self._judge_answer_relevancy(question, answer),
            self._judge_completeness(question, answer, ground_truth),
            self._judge_context_precision(question, context),
        )

        return {
            "faithfulness": faithfulness,
            "answer_relevancy": answer_relevancy,
            "completeness": completeness,
            "context_precision": context_precision,
        }

    async def _judge_faithfulness(self, question: str, answer: str, context: str) -> JudgeResult:
        """Check if the answer is supported by the retrieved context."""
        if not answer:
            return JudgeResult(0.0, "Empty answer provided.")
        if not context.strip():
            return JudgeResult(0.0, "No context available to verify faithfulness.")

        prompt = f"""You are evaluating the faithfulness of an enterprise RAG answer.
Faithfulness measures whether the answer is supported by the retrieved context.
The answer should not contain information that cannot be inferred from the context.

Return ONLY a JSON object with these keys:
- "score": a number between 0.0 and 1.0 (1.0 = fully faithful, 0.0 = not faithful at all)
- "reasoning": a brief explanation of your score (1-3 sentences)

Question: {question}

Retrieved Context:
{context}

Answer: {answer}"""

        return await self._invoke_judge(prompt, "faithfulness")

    async def _judge_answer_relevancy(self, question: str, answer: str) -> JudgeResult:
        """Check if the answer addresses the question."""
        if not answer:
            return JudgeResult(0.0, "Empty answer provided.")

        prompt = f"""You are evaluating the relevancy of an enterprise RAG answer.
Answer relevancy measures whether the answer directly and appropriately addresses the question asked.
A relevant answer should be on-topic and responsive to what was asked.

Return ONLY a JSON object with these keys:
- "score": a number between 0.0 and 1.0 (1.0 = fully relevant, 0.0 = completely irrelevant)
- "reasoning": a brief explanation of your score (1-3 sentences)

Question: {question}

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

    async def _judge_context_precision(self, question: str, context: str) -> JudgeResult:
        """Check if the retrieved chunks are relevant to the question."""
        if not context.strip():
            return JudgeResult(0.0, "No context retrieved.")

        prompt = f"""You are evaluating the precision of retrieved context for an enterprise RAG system.
Context precision measures whether the retrieved chunks are relevant to answering the question.
High precision means most retrieved content is useful for answering; low precision means much of it is irrelevant.

Return ONLY a JSON object with these keys:
- "score": a number between 0.0 and 1.0 (1.0 = highly precise context, 0.0 = completely irrelevant context)
- "reasoning": a brief explanation of your score (1-3 sentences)

Question: {question}

Retrieved Context:
{context}"""

        return await self._invoke_judge(prompt, "context_precision")

    async def _invoke_judge(self, prompt: str, judge_name: str) -> JudgeResult:
        """Call the LLM and parse the judge response.

        Returns JudgeResult(0.0, error) on any failure.
        """
        try:
            from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm

            llm = get_chat_llm(temperature=0)
            response = await llm.ainvoke(prompt)
            raw = extract_text(response)
            data = json.loads(_extract_json(raw))
            score = _clamp(data.get("score", 0.0))
            reasoning = str(data.get("reasoning", "No reasoning provided."))
            return JudgeResult(score=score, reasoning=reasoning)
        except Exception as exc:
            logger.warning("LLM judge '%s' failed: %s", judge_name, exc)
            return JudgeResult(
                score=0.0,
                reasoning=f"LLM judge failed: {exc}",
            )


def _build_context(sources: list[dict], max_chunks: int = 5, max_chars: int = 500) -> str:
    """Build a context string from retrieved sources."""
    parts: list[str] = []
    for source in sources[:max_chunks]:
        content = str(source.get("content", ""))[:max_chars]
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
