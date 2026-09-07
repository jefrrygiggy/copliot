from __future__ import annotations

import logging
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from copilot.application.evaluation.chunk_metrics import (
    evidence_mrr_at_k,
    evidence_precision_at_k,
    evidence_recall_at_k,
    evidence_text_coverage_at_k,
)
from copilot.application.evaluation.llm_judge import LLMJudge
from copilot.application.evaluation.metrics import (
    dedupe_doc_keys,
    doc_key_from_filename,
    mrr_at_k,
    recall_at_k,
)
from copilot.infrastructure.database.models.evaluation import (
    EvaluationDatasetModel,
    EvaluationRecordModel,
)
from copilot.infrastructure.repositories.evaluation import EvaluationRepository

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> list[str]:
    """Project tokenizer (jieba), imported lazily to keep module import light."""
    from copilot.infrastructure.textutils import tokenize_text

    return tokenize_text(text)


def _term_overlap(answer: str, ground_truth: str) -> float:
    """Fraction of ground-truth jieba terms also present in the answer."""
    if not answer or not ground_truth:
        return 0.0
    truth_terms = set(_tokenize(ground_truth))
    if not truth_terms:
        return 0.0
    answer_terms = set(_tokenize(answer))
    return len(answer_terms & truth_terms) / len(truth_terms)


class EvaluationService:
    def __init__(self, session: AsyncSession) -> None:
        self.repo = EvaluationRepository(session)
        self.judge = LLMJudge()

    async def add_dataset(
        self,
        question: str,
        ground_truth: str,
        expected_documents: list[str],
        *,
        expected_evidence: list[dict] | None = None,
        tenant_id: str | None = None,
        category: str = "general",
    ) -> EvaluationDatasetModel:
        dataset = EvaluationDatasetModel(
            id=str(uuid4()),
            question=question,
            ground_truth=ground_truth,
            expected_documents=expected_documents,
            expected_evidence=expected_evidence or [],
            tenant_id=tenant_id,
            category=category,
        )
        return await self.repo.create_dataset(dataset)

    async def run_evaluation(
        self,
        user_id: str,
        *,
        tenant_id: str | None = None,
        acl_fingerprint: str = "default",
    ) -> list[EvaluationRecordModel]:
        """Run evaluation against all datasets using the selected RAG engine.

        Uses LLM-as-judge for faithfulness, answer_relevancy, completeness,
        context_precision, and answer_correctness. Falls back to simplified metrics if the LLM
        judge fails for any individual record.
        """
        from copilot.rag.engines import get_rag_engine

        engine = get_rag_engine()
        datasets = await self.repo.list_datasets(limit=100, tenant_id=tenant_id)
        return await self._run_datasets(
            engine,
            datasets,
            user_id=user_id,
            tenant_id=tenant_id,
            acl_fingerprint=acl_fingerprint,
        )

    async def run_category(
        self,
        *,
        category: str,
        user_id: str,
        tenant_id: str | None,
        acl_fingerprint: str,
        knowledge_gap_id: str,
    ) -> list[EvaluationRecordModel]:
        """Run only one tenant/category slice for gap remediation verification."""

        from copilot.rag.engines import get_rag_engine

        datasets = await self.repo.list_datasets(
            limit=100, tenant_id=tenant_id, category=category
        )
        return await self._run_datasets(
            get_rag_engine(),
            datasets,
            user_id=user_id,
            tenant_id=tenant_id,
            acl_fingerprint=acl_fingerprint,
            knowledge_gap_id=knowledge_gap_id,
        )

    async def run_dataset(
        self,
        dataset: EvaluationDatasetModel,
        *,
        user_id: str,
        tenant_id: str | None,
        acl_fingerprint: str,
        knowledge_gap_id: str,
        run_phase: str,
    ) -> list[EvaluationRecordModel]:
        """Run one knowledge-gap regression case with an explicit phase."""

        from copilot.rag.engines import get_rag_engine

        return await self._run_datasets(
            get_rag_engine(),
            [dataset],
            user_id=user_id,
            tenant_id=tenant_id,
            acl_fingerprint=acl_fingerprint,
            knowledge_gap_id=knowledge_gap_id,
            run_phase=run_phase,
        )

    async def _run_datasets(
        self,
        engine: object,
        datasets: list[EvaluationDatasetModel],
        *,
        user_id: str,
        tenant_id: str | None,
        acl_fingerprint: str,
        knowledge_gap_id: str | None = None,
        run_phase: str = "GENERAL",
    ) -> list[EvaluationRecordModel]:
        records: list[EvaluationRecordModel] = []

        for ds in datasets:
            # Step 1: Run the RAG engine
            answer, sources, rag_faithfulness = await self._run_rag(
                engine,
                ds.question,
                user_id,
                tenant_id=tenant_id,
                acl_fingerprint=acl_fingerprint,
            )

            # Step 2: Compute deterministic retrieval metrics. Document-level,
            # keyed by filename stem (the same contract as the offline
            # quant-eval path): chunk ids are unstable across reindexing and
            # must never appear in ground truth.
            recall = self._calc_recall(sources, ds.expected_documents or [])
            mrr = self._calc_mrr(sources, ds.expected_documents or [])
            expected_evidence = ds.expected_evidence or []
            evidence_recall = evidence_recall_at_k(sources, expected_evidence, 5)
            evidence_precision = evidence_precision_at_k(sources, expected_evidence, 5)
            evidence_mrr = evidence_mrr_at_k(sources, expected_evidence, 5)
            evidence_coverage = evidence_text_coverage_at_k(sources, expected_evidence, 5)

            # Step 3: Run LLM-as-judge (with fallback)
            judge_scores, judge_reasoning, llm_scores_raw = await self._run_llm_judge(
                question=ds.question,
                answer=answer,
                ground_truth=ds.ground_truth,
                sources=sources,
                rag_faithfulness=rag_faithfulness,
            )

            record = EvaluationRecordModel(
                id=str(uuid4()),
                dataset_id=ds.id,
                recall_at_k=recall,
                mrr=mrr,
                faithfulness=judge_scores["faithfulness"],
                context_precision=judge_scores["context_precision"],
                answer_relevancy=judge_scores["answer_relevancy"],
                completeness=judge_scores["completeness"],
                evidence_recall_at_k=evidence_recall,
                evidence_precision_at_k=evidence_precision,
                evidence_mrr=evidence_mrr,
                evidence_text_coverage=evidence_coverage,
                judge_reasoning=judge_reasoning,
                llm_judge_scores=llm_scores_raw,
                knowledge_gap_id=knowledge_gap_id,
                run_phase=run_phase,
            )
            records.append(await self.repo.create_record(record))

        return records

    async def _run_rag(
        self,
        engine: object,
        question: str,
        user_id: str,
        *,
        tenant_id: str | None = None,
        acl_fingerprint: str = "default",
    ) -> tuple[str, list[dict], float]:
        """Run the RAG engine and return (answer, sources, faithfulness)."""
        try:
            rag_result = await engine.query(
                question=question,
                user_id=user_id,
                session_id=str(uuid4()),
                tenant_id=tenant_id or "default",
                acl_fingerprint=acl_fingerprint,
            )
            return (
                rag_result.answer,
                rag_result.sources,
                float(rag_result.faithfulness_score),
            )
        except Exception:
            logger.warning("RAG engine failed for question: %s", question[:80])
            return ("", [], 0.0)

    async def _run_llm_judge(
        self,
        question: str,
        answer: str,
        ground_truth: str,
        sources: list[dict],
        rag_faithfulness: float,
    ) -> tuple[dict[str, float], str | None, dict | None]:
        """Run LLM-as-judge with fallback to simplified metrics.

        Returns:
            (scores_dict, reasoning_text, raw_llm_scores)
        """
        try:
            results = await self.judge.judge_all(
                question=question,
                answer=answer,
                ground_truth=ground_truth,
                sources=sources,
            )

            scores = {name: r.score for name, r in results.items()}
            reasoning_parts = [f"[{name}] {r.reasoning}" for name, r in results.items()]
            reasoning_text = "\n".join(reasoning_parts)

            llm_scores_raw = {
                name: {"score": r.score, "reasoning": r.reasoning}
                for name, r in results.items()
            }

            return scores, reasoning_text, llm_scores_raw

        except Exception as exc:
            logger.warning("LLM judge failed entirely, using fallback metrics: %s", exc)
            fallback_scores = self._fallback_scores(question, answer, ground_truth, sources, rag_faithfulness)
            fallback_reasoning = (
                f"LLM judge unavailable ({exc}). "
                "Scores computed using simplified deterministic metrics."
            )
            return fallback_scores, fallback_reasoning, None

    def _fallback_scores(
        self,
        question: str,
        answer: str,
        ground_truth: str,
        sources: list[dict],
        rag_faithfulness: float,
    ) -> dict[str, float]:
        """Compute fallback scores when LLM judge is unavailable.

        All five fallbacks stay on a 0-1 scale so they remain comparable with
        the judge scores they stand in for (the previous raw-score mean
        leaked a backend-dependent scale into the judge's context_precision
        column).
        """
        return {
            "faithfulness": rag_faithfulness,
            "answer_relevancy": self._calc_answer_relevancy(answer, ground_truth),
            "completeness": self._calc_completeness(answer, ground_truth),
            "context_precision": self._calc_context_precision(sources, question),
            "answer_correctness": round(
                (
                    self._calc_answer_relevancy(answer, ground_truth)
                    + self._calc_completeness(answer, ground_truth)
                )
                / 2,
                3,
            ),
        }

    # --- Deterministic metric helpers ---

    @staticmethod
    def _retrieved_doc_keys(retrieved: list[dict]) -> list[str]:
        """Collapse retrieved chunks to an ordered unique list of document keys."""
        return dedupe_doc_keys(doc_key_from_filename(str(s.get("filename", ""))) for s in retrieved)

    def _calc_recall(self, retrieved: list[dict], expected: list[str]) -> float:
        """Doc-level Recall@5 against document keys (filename stems)."""
        if not expected:
            return 0.0
        return recall_at_k(self._retrieved_doc_keys(retrieved), expected, 5)

    def _calc_mrr(self, retrieved: list[dict], expected: list[str]) -> float:
        """Doc-level MRR@5 against document keys (filename stems)."""
        if not expected or not retrieved:
            return 0.0
        return mrr_at_k(self._retrieved_doc_keys(retrieved), expected, 5)

    def _calc_context_precision(self, retrieved: list[dict], question: str) -> float:
        """0-1 proxy: fraction of top-5 chunks sharing jieba terms with the question.

        Replaces the old raw-score mean, whose backend-dependent scale was not
        comparable with the LLM-judge score stored in the same column.
        """
        if not retrieved:
            return 0.0
        terms = set(_tokenize(question))
        if not terms:
            return 0.0
        top = retrieved[:5]
        hits = sum(1 for d in top if terms & set(_tokenize(str(d.get("content", "")))))
        return hits / len(top)

    def _calc_answer_relevancy(self, answer: str, ground_truth: str) -> float:
        """Simplified: jieba term overlap ratio (whitespace split is a no-op
        for Chinese, so the old fallback returned near-zero noise there)."""
        return _term_overlap(answer, ground_truth)

    def _calc_completeness(self, answer: str, ground_truth: str) -> float:
        """Simplified: jieba term overlap ratio (same as answer_relevancy fallback)."""
        return _term_overlap(answer, ground_truth)

    async def get_history(self, limit: int = 20) -> list[EvaluationRecordModel]:
        return await self.repo.get_history(limit)

    async def get_dashboard(self) -> dict:
        return await self.repo.get_dashboard_metrics()
