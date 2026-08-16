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
* **C. Verification** — verdict distribution / grounded_ratio /
  citation_coverage / hallucination_flags (from ``answer_verification``).
* **D. Performance / cost** — latency percentiles, token totals.
"""

from __future__ import annotations

import math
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
                                              context_precision}  (LLM-judged;
      ``context_precision`` is the judge's verdict on chunk relevance,
      distinct from ``retrieval_score_avg``)
    """
    n = len(records)
    if n == 0:
        return {"count": 0}

    latencies = [float(r.get("latency_ms", 0.0) or 0.0) for r in records]
    usages = [r.get("token_usage") or {} for r in records]
    verifications = [r.get("verification") or {} for r in records]
    verdicts = [v.get("verdict", "none") for v in verifications]
    grounded = [float(v.get("grounded_ratio", 0.0) or 0.0) for v in verifications]
    citations = [float(v.get("citation_coverage", 0.0) or 0.0) for v in verifications]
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
            "faithfulness": mean(j.get("faithfulness", 0.0) for j in judge),
            "answer_relevancy": mean(j.get("answer_relevancy", 0.0) for j in judge),
            "completeness": mean(j.get("completeness", 0.0) for j in judge),
            "context_precision": mean(j.get("context_precision", 0.0) for j in judge),
        },
        "verification": {
            **verdict_distribution(verdicts),
            "avg_grounded_ratio": mean(grounded),
            "avg_citation_coverage": mean(citations),
            "avg_hallucination_flags": mean(halu),
        },
        "performance": latency_stats(latencies),
        "cost": token_stats(usages),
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
    "grounded_ratio": {"target": 0.70, "min": 0.50},
    "citation_coverage": {"target": 0.60, "min": 0.40},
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
