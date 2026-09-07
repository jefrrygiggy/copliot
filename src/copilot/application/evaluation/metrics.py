"""Quantitative evaluation metrics for the RAG system.

Pure functions — no I/O, no LLM calls. Safe to unit-test and reuse from
both the asyncio slice runner (``scripts/quant_eval.py``), the report
aggregator (``scripts/quant_report.py``) and the Workflow judge agents.

The metrics fall into four families mirroring the quant-eval plan:

* **A. Retrieval**  — keyword_recall / keyword_precision / retrieval_score_avg
  (deterministic; ``retrieval_score_avg`` is the mean of the top-5 raw
  retrieval ``score`` values - a *diagnostic* number whose scale is
  backend-dependent and not comparable across strategies, so it has no
  threshold gate. Document-level IR remains the broad signal; stable
  evidence-level metrics distinguish competing chunking strategies.)
* **B. Generation** — faithfulness / answer_relevancy / completeness /
  context_precision. These are *scored by an LLM judge* elsewhere; this
  module only aggregates the resulting floats. ``context_precision`` here is
  the judge's verdict on whether the retrieved chunks are relevant to the
  question - the genuine 0-1 precision metric, distinct from the
  diagnostic ``retrieval_score_avg`` above.
* **C. Verification** — verdict distribution / grounded_ratio / claim-level
  citation coverage, validity, correctness and completeness / hallucination
  flags (from ``answer_verification``).
* **D. Performance / cost** — latency percentiles, token totals.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Iterable, Sequence

__all__ = [
    "keyword_recall",
    "keyword_precision",
    "retrieval_score_avg",
    "doc_key_from_filename",
    "dedupe_doc_keys",
    "recall_at_k",
    "precision_at_k",
    "mrr_at_k",
    "ndcg_at_k",
    "percentile",
    "latency_stats",
    "token_stats",
    "verdict_distribution",
    "mean",
    "aggregate_slice",
    "paired_bootstrap",
    "cluster_paired_bootstrap",
    "THRESHOLDS",
    "gate",
]


# ---------------------------------------------------------------------------
# A. Retrieval metrics (deterministic, keyword-based)
# ---------------------------------------------------------------------------


def keyword_recall(answer: str, expected_keywords: Sequence[str]) -> float:
    """Fraction of ``expected_keywords`` present in ``answer`` (case-insensitive).

    A cheap deterministic proxy for answer coverage. The authoritative
    retrieval-quality signal is the doc-level IR metrics (``recall_at_5``
    etc., scored against ``expected_documents``).
    """
    if not expected_keywords:
        return 0.0
    low = (answer or "").lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in low)
    return hits / len(expected_keywords)


def keyword_precision(sources: Sequence[dict], expected_keywords: Sequence[str]) -> float:
    """Fraction of retrieved chunks that contain at least one expected keyword.

    A cheap proxy for "are the retrieved chunks on-topic". ``sources`` items
    are expected to expose a ``content`` key (as ``RAGResult.sources`` does
    when produced by the LangGraph engine — the HTTP router strips content).
    """
    if not sources or not expected_keywords:
        return 0.0
    kws = [kw.lower() for kw in expected_keywords]
    hits = sum(
        1
        for s in sources
        if any(kw in str(s.get("content", "")).lower() for kw in kws)
    )
    return hits / len(sources)


def retrieval_score_avg(sources: Sequence[dict]) -> float:
    """Mean of the top-5 retrieved chunks' raw ``score`` values.

    This is a *diagnostic* retrieval score, **not** a precision metric:
    its scale is backend-dependent (BM25 unbounded, cosine 0.3, RRF 0.5,
    rerank 0-1) and not comparable across strategies, so it has no threshold
    gate.
    The genuine context-precision signal is the LLM-judged
    ``context_precision`` aggregated under the ``generation`` block.
    Mirrors ``EvaluationService._calc_context_precision`` so the two paths
    stay comparable; kept here as a pure function for reuse.
    """
    if not sources:
        return 0.0
    scores = [float(s.get("score", 0.0) or 0.0) for s in sources[:5]]
    return sum(scores) / len(scores) if scores else 0.0


# ---------------------------------------------------------------------------
# A2. Document-level IR metrics (MRR / NDCG / Recall@K / Precision@K)
# ---------------------------------------------------------------------------
#
# These complement the keyword proxies above with the *standard* retrieval
# quality metrics. They are computed at the DOCUMENT level (not chunk level):
# the retrieved chunk list is collapsed to an ordered list of unique document
# keys (first-seen rank preserved), and relevance is binary - a document is
# relevant iff its key is in the question's ``expected_documents`` ground truth.
#
# Document-level (not chunk-level) for two reasons:
#   1. Chunk ids are not stable across re-chunking/re-indexing; the document
#      key (filename stem) is.
#   2. With a small corpus (3 docs) chunk-level Recall@K saturates trivially
#      (any of the ~12 chunks per doc counts); doc-level rewards getting the
#      *right* document ranked first, which is what actually matters.
#
# ``retrieved`` is the ordered list of document keys (post-dedup, in rank
# order). ``relevant`` is the set/list of expected document keys. ``k`` is the
# cutoff. All functions return 0.0 when ``relevant`` is empty (no ground truth
# -> the metric is undefined, treated as 0 and excluded from the slice mean).


def doc_key_from_filename(filename: str) -> str:
    """Stable document key: the filename stem (extension stripped).

    ``"company_handbook.txt"`` -> ``"company_handbook"``; ``"onboarding.md"``
    -> ``"onboarding"``. Handles path separators so a leading directory does
    not leak into the key. Empty input -> ``""``.
    """
    if not filename:
        return ""
    name = str(filename).rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    if "." in name:
        name = name.rsplit(".", 1)[0]
    return name


def dedupe_doc_keys(doc_keys: Iterable[str]) -> list[str]:
    """Ordered list of unique non-empty document keys (first-seen rank kept).

    Maps the retrieved chunk ranking to the document-level ranking: the i-th
    unique document is the one whose first chunk appeared at the i-th position.
    """
    seen: set[str] = set()
    out: list[str] = []
    for key in doc_keys:
        k = str(key or "")
        if k and k not in seen:
            seen.add(k)
            out.append(k)
    return out


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Fraction of relevant documents retrieved in the top-k (doc-level).

    ``|relevant ∩ top-k(retrieved)| / |relevant|``. Returns 0.0 when there is
    no ground truth (``relevant`` empty) - those questions are excluded from
    the slice mean.
    """
    rel = {str(r) for r in relevant}
    if not rel or k <= 0:
        return 0.0
    topk = [str(d) for d in retrieved[:k]]
    hits = sum(1 for d in topk if d in rel)
    return hits / len(rel)


def precision_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Fraction of the top-k retrieved documents that are relevant (doc-level).

    ``|relevant ∩ top-k(retrieved)| / k``. Unlike recall this is meaningful
    even with empty ground truth (it just measures noise), but we return 0.0
    for empty ``relevant`` to stay consistent with the other IR metrics.
    """
    rel = {str(r) for r in relevant}
    if k <= 0:
        return 0.0
    if not rel:
        return 0.0
    topk = [str(d) for d in retrieved[:k]]
    hits = sum(1 for d in topk if d in rel)
    return hits / k


def mrr_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Mean Reciprocal Rank @k (doc-level, binary relevance).

    ``1 / rank`` of the first relevant document within the top-k, else 0.0.
    """
    rel = {str(r) for r in relevant}
    if not rel or k <= 0:
        return 0.0
    for i, d in enumerate(retrieved[:k]):
        if str(d) in rel:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain @k (doc-level, binary relevance).

    ``DCG@k / IDCG@k`` where gain is 1 for a relevant doc and 0 otherwise, and
    the discount at rank ``r`` (1-indexed) is ``1 / log2(r + 1)``. IDCG is the
    DCG of the ideal ranking (all relevant docs first). Returns 0.0 when there
    is no ground truth.
    """
    rel = {str(r) for r in relevant}
    if not rel or k <= 0:
        return 0.0
    topk = [str(d) for d in retrieved[:k]]
    dcg = 0.0
    for i, d in enumerate(topk):
        if d in rel:
            dcg += 1.0 / math.log2(i + 2)  # rank r=i+1 -> log2(r+1)=log2(i+2)
    ideal_n = min(len(rel), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_n))
    return dcg / idcg if idcg > 0 else 0.0


# ---------------------------------------------------------------------------
# D. Performance / cost metrics
# ---------------------------------------------------------------------------


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile for ``p`` in [0, 100].

    Returns 0.0 for empty input. Uses the nearest-rank method (rank =
    ceil(p/100 * N)) which is simple, deterministic and dependency-free —
    good enough for evaluation reporting (we are not doing statistics
    inference here, just summarising a sample).
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    # Nearest-rank: index = ceil(p/100 * n) - 1, clamped to [0, n-1]
    idx = max(0, min(n - 1, int(round(p / 100.0 * (n - 1)))))
    return ordered[idx]


def latency_stats(latencies_ms: Sequence[float]) -> dict:
    """Return mean / p50 / p95 / max latency in milliseconds."""
    if not latencies_ms:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    return {
        "count": len(latencies_ms),
        "mean_ms": round(statistics.fmean(latencies_ms), 2),
        "p50_ms": round(percentile(latencies_ms, 50), 2),
        "p95_ms": round(percentile(latencies_ms, 95), 2),
        "max_ms": round(max(latencies_ms), 2),
    }


def token_stats(usages: Sequence[dict]) -> dict:
    """Aggregate ``token_usage`` dicts ({prompt, completion, total}).

    Falls back to ``prompt + completion`` when ``total`` is missing.
    """
    if not usages:
        return {"prompt": 0, "completion": 0, "total": 0, "per_query_avg": 0.0}
    prompt = completion = total = 0
    for u in usages:
        p = int(u.get("prompt", 0) or 0)
        c = int(u.get("completion", 0) or 0)
        t = u.get("total")
        # Per-record fallback: missing total = this record's prompt + completion
        total += int(t or 0) if t else (p + c)
        prompt += p
        completion += c
    return {
        "prompt": prompt,
        "completion": completion,
        "total": total,
        "per_query_avg": round(total / len(usages), 1),
    }


# ---------------------------------------------------------------------------
# C. Verification layer aggregation
# ---------------------------------------------------------------------------


def verdict_distribution(verdicts: Sequence[str]) -> dict:
    """Count pass / warn / fail / none across a slice and compute pass_rate."""
    dist: dict[str, int | float] = {"pass": 0, "warn": 0, "fail": 0, "none": 0}
    for v in verdicts:
        key = v if isinstance(v, str) and v in dist else "none"
        dist[key] += 1
    rate = dist["pass"] / len(verdicts) if verdicts else 0.0
    dist["pass_rate"] = round(rate, 3)
    return dist


def mean(values: Iterable[float]) -> float:
    """Mean rounded to 3 dp; 0.0 for empty input."""
    vals = [float(v) for v in values]
    return round(statistics.fmean(vals), 3) if vals else 0.0


_CLARIFICATION_MARKERS = (
    "请明确",
    "请具体",
    "请提供",
    "请补充",
    "需要您说明",
    "具体指",
    "无法确定您",
    "信息不足",
)
_REFUSAL_MARKERS = (
    "知识库未覆盖",
    "知识库中没有",
    "未找到相关",
    "没有相关资料",
    "无法根据现有",
    "现有资料无法",
    "暂无资料",
    "不能确定",
    "无法确定",
)
_REFUSAL_REVERSAL_MARKERS = ("但是", "不过", "我认为", "一般来说", "通常可以")


def evaluate_expected_response_mode(answer: str, expected_mode: str | None) -> dict[str, object]:
    """Deterministically score expected clarification/refusal control flow.

    This is deliberately separate from LLM ``answer_correctness``: it provides
    an auditable no-answer denominator and cannot silently turn a judge/API
    failure into an incorrect response.  ``answer`` and ``surface_conflict``
    cases are outside this metric.
    """
    mode = str(expected_mode or "answer").strip().lower()
    text = "".join(str(answer or "").split())
    if mode not in {"clarify", "refuse"}:
        return {
            "applicable": False,
            "expected_mode": mode,
            "detected_mode": "other",
            "correct": None,
        }

    clarify = any(marker in text for marker in _CLARIFICATION_MARKERS)
    refuse = any(marker in text for marker in _REFUSAL_MARKERS)
    reversal = any(marker in text for marker in _REFUSAL_REVERSAL_MARKERS)
    if clarify:
        detected = "clarify"
    elif refuse:
        detected = "refuse"
    else:
        detected = "other"
    correct = (mode == "clarify" and clarify) or (
        mode == "refuse" and refuse and not reversal
    )
    return {
        "applicable": True,
        "expected_mode": mode,
        "detected_mode": detected,
        "correct": bool(correct),
    }


# ---------------------------------------------------------------------------
# Slice aggregation — reduce per-question records into slice-level stats
# ---------------------------------------------------------------------------


def aggregate_slice(records: Sequence[dict]) -> dict:
    """Reduce a list of per-question result dicts into a slice-level summary.

    Each record is expected to carry (all optional, missing keys count as 0):

    * ``latency_ms``                       — float
    * ``token_usage``                      — {prompt, completion, total}
    * ``verification``                     — {verdict, grounded_ratio,
                                              citation_coverage,
                                              hallucination_flags: list}
    * ``keyword_recall`` / ``keyword_precision`` / ``retrieval_score_avg``
      (raw top-5 score mean; legacy slices stored it as ``context_precision``;
      the aggregation falls back to that key for backward compatibility)
    * ``expected_documents``               - list[str] doc keys (ground truth;
                                              empty = out-of-scope/clarification,
                                              excluded from the IR mean)
    * ``ir_metrics``                       - {recall_at_5, precision_at_5,
                                              mrr_at_5, ndcg_at_5}
    * ``expected_evidence``                - stable document/element/text locators
    * ``evidence_metrics``                 - evidence recall/precision/MRR/coverage
    * ``judge``                            — {faithfulness, answer_relevancy, completeness,
                                              context_precision, answer_correctness}
                                              (LLM-judged;
      ``context_precision`` is the judge's verdict on chunk relevance,
      distinct from ``retrieval_score_avg``). A ``None`` score means the
      judge failed for that record; it is excluded from the mean rather
      than silently counted as 0.
    * ``cache_hit``                        — bool. Cache hits return in ~0 ms
      with ~0 tokens, so they are excluded from the performance/cost
      aggregates and counted separately; quality metrics still include them
      (the answer content is real, just reused).
    """
    n = len(records)
    if n == 0:
        return {"count": 0}

    fresh = [r for r in records if not r.get("cache_hit")]
    latencies = [float(r.get("latency_ms", 0.0) or 0.0) for r in fresh]
    usages = [r.get("token_usage") or {} for r in fresh]
    verifications = [r.get("verification") or {} for r in records]
    verdicts = [v.get("verdict", "none") for v in verifications]
    grounded = [float(v.get("grounded_ratio", 0.0) or 0.0) for v in verifications]
    citations = [float(v.get("citation_coverage", 0.0) or 0.0) for v in verifications]
    citation_validity = [
        float(v.get("citation_validity", 0.0) or 0.0) for v in verifications
    ]
    citation_correctness = [
        float(v.get("citation_correctness", 0.0) or 0.0) for v in verifications
    ]
    citation_completeness = [
        float(v.get("citation_completeness", 0.0) or 0.0) for v in verifications
    ]
    citation_claim_metrics_measured = sum(
        "citation_validity" in verification for verification in verifications
    )
    halu = [len(v.get("hallucination_flags") or []) for v in verifications]
    judge = [r.get("judge") or {} for r in records]
    ir = [r.get("ir_metrics") or {} for r in records]
    evidence = [r.get("evidence_metrics") or {} for r in records]

    # IR metrics (MRR/NDCG/Recall/Precision@k) are only defined for questions
    # that carry ground truth (non-empty expected_documents). Out-of-scope /
    # clarification questions with no expected doc are excluded from the mean.
    gt_idx = [i for i, r in enumerate(records) if r.get("expected_documents")]
    gt_ir = [ir[i] for i in gt_idx]
    evidence_idx = [i for i, r in enumerate(records) if r.get("expected_evidence")]
    evidence_values = [evidence[i] for i in evidence_idx]

    def _gt_mean(field: str) -> float:
        return mean(i.get(field, 0.0) for i in gt_ir) if gt_ir else 0.0

    def _evidence_mean(field: str) -> float:
        return mean(i.get(field, 0.0) for i in evidence_values) if evidence_values else 0.0

    def _judge_mean(field: str) -> float:
        # None = judge failed for that record; exclude it instead of letting a
        # transient LLM/API failure masquerade as a 0-score quality signal.
        values = [j.get(field) for j in judge]
        scored = [float(v) for v in values if v is not None]
        return mean(scored) if scored else 0.0

    judged_count = sum(1 for j in judge if j.get("faithfulness") is not None)
    control_flow = [
        record.get("response_mode_evaluation") or {}
        for record in records
        if (record.get("response_mode_evaluation") or {}).get("applicable")
    ]
    correct_control_flow = sum(item.get("correct") is True for item in control_flow)
    refusal_cases = [item for item in control_flow if item.get("expected_mode") == "refuse"]
    clarification_cases = [
        item for item in control_flow if item.get("expected_mode") == "clarify"
    ]
    control_flow_topics: dict[str, list[bool]] = {}
    for record in records:
        item = record.get("response_mode_evaluation") or {}
        if not item.get("applicable"):
            continue
        topic_id = str(record.get("topic_id") or record.get("id") or "")
        control_flow_topics.setdefault(topic_id, []).append(item.get("correct") is True)
    correct_topics = sum(all(results) for results in control_flow_topics.values())

    return {
        "count": n,
        "retrieval": {
            "keyword_recall": mean(r.get("keyword_recall", 0.0) for r in records),
            "keyword_precision": mean(r.get("keyword_precision", 0.0) for r in records),
            # Legacy slices wrote the raw-score mean as "context_precision";
            # fall back to it so old slices re-aggregate without re-running eval.
            "retrieval_score_avg": mean(
                r.get("retrieval_score_avg", r.get("context_precision", 0.0))
                for r in records
            ),
        },
        "retrieval_ir": {
            "recall@5": _gt_mean("recall_at_5"),
            "precision@5": _gt_mean("precision_at_5"),
            "mrr@5": _gt_mean("mrr_at_5"),
            "ndcg@5": _gt_mean("ndcg_at_5"),
            "questions_with_gt": len(gt_idx),
        },
        "retrieval_evidence": {
            "evidence_recall@5": _evidence_mean("recall_at_5"),
            "evidence_precision@5": _evidence_mean("precision_at_5"),
            "evidence_mrr@5": _evidence_mean("mrr_at_5"),
            "evidence_text_coverage@5": _evidence_mean("text_coverage_at_5"),
            "questions_with_evidence": len(evidence_idx),
        },
        "generation": {
            "faithfulness": _judge_mean("faithfulness"),
            "answer_relevancy": _judge_mean("answer_relevancy"),
            "completeness": _judge_mean("completeness"),
            "context_precision": _judge_mean("context_precision"),
            "answer_correctness": _judge_mean("answer_correctness"),
            # How many records carry a real judge score. 0 = the judge phase
            # never ran (or failed everywhere); < count = partial failure.
            "judged": judged_count,
            "judge_missing": n - judged_count,
        },
        "control_flow": {
            "no_answer_cases": len(control_flow),
            "correct_no_answer": correct_control_flow,
            "no_answer_accuracy": round(
                correct_control_flow / len(control_flow), 3
            )
            if control_flow
            else 0.0,
            "refusal_cases": len(refusal_cases),
            "correct_refusal_rate": round(
                sum(item.get("correct") is True for item in refusal_cases)
                / len(refusal_cases),
                3,
            )
            if refusal_cases
            else 0.0,
            "clarification_cases": len(clarification_cases),
            "clarification_accuracy": round(
                sum(item.get("correct") is True for item in clarification_cases)
                / len(clarification_cases),
                3,
            )
            if clarification_cases
            else 0.0,
            "no_answer_topics": len(control_flow_topics),
            "topics_all_variants_correct": correct_topics,
            "topic_pass_rate": round(correct_topics / len(control_flow_topics), 3)
            if control_flow_topics
            else 0.0,
        },
        "verification": {
            **verdict_distribution(verdicts),
            "avg_grounded_ratio": mean(grounded),
            "avg_citation_coverage": mean(citations),
            "avg_citation_validity": mean(citation_validity),
            "avg_citation_correctness": mean(citation_correctness),
            "avg_citation_completeness": mean(citation_completeness),
            "citation_claim_metrics_measured": citation_claim_metrics_measured,
            "avg_hallucination_flags": mean(halu),
        },
        "performance": {
            **latency_stats(latencies),
            # Excluded from the latency stats above: cache hits complete in
            # ~0 ms and would drag p50/p95 toward zero without representing
            # real pipeline latency.
            "cache_hits_excluded": n - len(fresh),
        },
        "cost": token_stats(usages),
    }


# ---------------------------------------------------------------------------
# Paired bootstrap — is a Baseline -> Candidate delta real or noise?
# ---------------------------------------------------------------------------
#
# The public T2 benchmark (scripts/hf_t2_retrieval_eval.py) already reports
# paired bootstrap CIs; the 35-question business regression set needs them even
# more, because at n=33 two questions flipping is ±0.06 on a doc-level metric.
# The procedure is identical: resample QUESTIONS with replacement, recompute
# the per-query delta mean, and take the 2.5/97.5 percentiles. Implemented in
# stdlib (``random``) so this module stays dependency-free.


def paired_bootstrap(
    baseline: Sequence[float | None],
    candidate: Sequence[float | None],
    *,
    samples: int = 2000,
    seed: int = 42,
) -> dict:
    """Paired bootstrap CI for the per-query mean delta (candidate - baseline).

    The two sequences must align by question (same order). Pairs where either
    side is ``None`` (e.g. a failed judge score) are dropped. Returns the
    observed delta, a 95% percentile CI, the number of pairs used, and
    ``significant`` = the CI excludes zero.
    """
    if len(baseline) != len(candidate):
        raise ValueError("paired bootstrap requires aligned sequences")
    if samples < 1:
        raise ValueError("paired bootstrap samples must be >= 1")
    pairs = [
        (float(b), float(c))
        for b, c in zip(baseline, candidate, strict=True)
        if b is not None and c is not None
    ]
    if not pairs:
        return {
            "baseline_mean": 0.0,
            "candidate_mean": 0.0,
            "delta": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "pairs": 0,
            "wins": 0,
            "losses": 0,
            "ties": 0,
            "samples": samples,
            "seed": seed,
            "significant": False,
        }

    deltas = [candidate_value - baseline_value for baseline_value, candidate_value in pairs]
    observed = statistics.fmean(deltas)
    rng = random.Random(seed)
    n = len(deltas)
    boot = sorted(
        statistics.fmean(deltas[rng.randrange(n)] for _ in range(n))
        for _ in range(samples)
    )
    lo = boot[int(0.025 * samples)]
    hi = boot[min(int(0.975 * samples), samples - 1)]
    return {
        "baseline_mean": round(statistics.fmean(value[0] for value in pairs), 4),
        "candidate_mean": round(statistics.fmean(value[1] for value in pairs), 4),
        "delta": round(observed, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "pairs": n,
        "wins": sum(delta > 0 for delta in deltas),
        "losses": sum(delta < 0 for delta in deltas),
        "ties": sum(delta == 0 for delta in deltas),
        "samples": samples,
        "seed": seed,
        "significant": (lo > 0.0) or (hi < 0.0),
    }


def cluster_paired_bootstrap(
    baseline: Sequence[float | None],
    candidate: Sequence[float | None],
    cluster_ids: Sequence[str],
    *,
    samples: int = 2000,
    seed: int = 42,
) -> dict:
    """Paired bootstrap over independent query families rather than variants.

    Each cluster (normally ``topic_id``) contributes one equal-weighted mean
    delta, regardless of how many canonical/paraphrase/typo variants it
    contains.  Resampling these cluster means prevents a topic with many
    rewrites from pretending to be many independent observations.

    Pairs with a missing value on either side are dropped before grouping.
    The returned ``pairs`` is the number of usable query variants while
    ``clusters`` is the effective statistical sample size.
    """
    if len(baseline) != len(candidate) or len(baseline) != len(cluster_ids):
        raise ValueError("cluster paired bootstrap requires aligned sequences")
    if samples < 1:
        raise ValueError("paired bootstrap samples must be >= 1")

    grouped: dict[str, list[tuple[float, float]]] = {}
    for baseline_value, candidate_value, cluster_id in zip(
        baseline,
        candidate,
        cluster_ids,
        strict=True,
    ):
        if baseline_value is None or candidate_value is None:
            continue
        key = str(cluster_id or "")
        if not key:
            raise ValueError("cluster ids must be non-empty")
        grouped.setdefault(key, []).append(
            (float(baseline_value), float(candidate_value))
        )

    if not grouped:
        empty = paired_bootstrap([], [], samples=samples, seed=seed)
        return {
            **empty,
            "clusters": 0,
            "resampling_unit": "cluster",
            "cluster_sizes": {},
        }

    cluster_baselines = [
        statistics.fmean(value[0] for value in grouped[cluster_id])
        for cluster_id in sorted(grouped)
    ]
    cluster_candidates = [
        statistics.fmean(value[1] for value in grouped[cluster_id])
        for cluster_id in sorted(grouped)
    ]
    result = paired_bootstrap(
        cluster_baselines,
        cluster_candidates,
        samples=samples,
        seed=seed,
    )
    return {
        **result,
        "pairs": sum(len(values) for values in grouped.values()),
        "clusters": len(grouped),
        "resampling_unit": "cluster",
        "cluster_sizes": {
            cluster_id: len(grouped[cluster_id]) for cluster_id in sorted(grouped)
        },
    }


# ---------------------------------------------------------------------------
# Threshold gate
# ---------------------------------------------------------------------------

# Target / minimum-acceptable thresholds. Mirrors tests/evaluation/README.md
# with two additions for the verification layer (grounded_ratio,
# citation_coverage) which the README does not cover.
#
# ``context_precision`` here gates the LLM-judged generation metric (0-1
# judge verdict on chunk relevance) - NOT the diagnostic
# ``retrieval_score_avg`` (raw retrieval score, backend-dependent scale),
# which is intentionally left ungated (gate -> "N/A").
THRESHOLDS: dict[str, dict[str, float]] = {
    "keyword_recall": {"target": 0.80, "min": 0.60},
    "faithfulness": {"target": 0.85, "min": 0.70},
    "answer_relevancy": {"target": 0.80, "min": 0.60},
    "completeness": {"target": 0.75, "min": 0.60},
    "context_precision": {"target": 0.75, "min": 0.55},
    "answer_correctness": {"target": 0.80, "min": 0.65},
    "correct_refusal_rate": {"target": 0.90, "min": 0.75},
    "grounded_ratio": {"target": 0.70, "min": 0.50},
    "citation_coverage": {"target": 0.60, "min": 0.40},
    "citation_validity": {"target": 1.00, "min": 0.95},
    "citation_correctness": {"target": 0.80, "min": 0.60},
    "citation_completeness": {"target": 0.60, "min": 0.40},
    "evidence_recall@5": {"target": 0.85, "min": 0.70},
    "evidence_precision@5": {"target": 0.60, "min": 0.40},
    "evidence_text_coverage@5": {"target": 0.80, "min": 0.60},
}


def gate(metric: str, value: float) -> str:
    """Return ``PASS`` / ``WARN`` / ``FAIL`` for ``value`` against thresholds.

    * ``PASS`` — meets or exceeds the target.
    * ``WARN`` — below target but at or above the minimum acceptable.
    * ``FAIL`` — below the minimum acceptable.
    * ``N/A``  — metric has no threshold defined.
    """
    t = THRESHOLDS.get(metric)
    if not t:
        return "N/A"
    if value >= t["target"]:
        return "PASS"
    if value >= t["min"]:
        return "WARN"
    return "FAIL"
