"""Metrics collection and analysis script for Enterprise Knowledge Copilot.

Collects RAG traces, evaluation metrics, knowledge gap statistics, and
Prometheus system metrics, then produces a formatted health report.

Usage:
    uv run python scripts/collect_metrics.py --token <jwt_token>
    uv run python scripts/collect_metrics.py --token <jwt_token> --output report.json
    uv run python scripts/collect_metrics.py --token <jwt_token> --base-url http://localhost:9000
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from typing import Any

import httpx


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def percentile(data: list[float], p: float) -> float:
    """Return the p-th percentile (0-100) of *data*, or 0.0 if empty."""
    if not data:
        return 0.0
    k = (len(data) - 1) * (p / 100)
    f = int(k)
    c = f + 1
    if c >= len(data):
        return data[-1]
    return data[f] + (k - f) * (data[c] - data[f])


def safe_mean(data: list[float]) -> float:
    return statistics.mean(data) if data else 0.0


def fmt_ms(value: float) -> str:
    if value >= 1000:
        return f"{value / 1000:.2f}s"
    return f"{value:.0f}ms"


def fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


# ---------------------------------------------------------------------------
# Data collectors
# ---------------------------------------------------------------------------


def collect_rag_traces(client: httpx.Client, limit: int = 100) -> dict[str, Any]:
    """Fetch RAG traces and compute latency statistics."""
    resp = client.get("/api/v1/rag/traces", params={"limit": limit})
    resp.raise_for_status()
    traces: list[dict] = resp.json().get("traces", [])

    if not traces:
        return {
            "count": 0,
            "total_latency": {},
            "step_breakdown": {},
            "slow_queries": [],
        }

    total_latencies = [t["total_latency_ms"] for t in traces if t.get("total_latency_ms")]
    total_latencies.sort()

    # Step-level aggregation: {step_name: [latency_ms, ...]}
    step_latencies: dict[str, list[float]] = {}
    for trace in traces:
        for step in trace.get("steps", []):
            name = step.get("name", "unknown")
            lat = step.get("latency_ms", 0.0)
            step_latencies.setdefault(name, []).append(lat)

    step_breakdown: dict[str, dict] = {}
    for name, lats in step_latencies.items():
        lats.sort()
        step_breakdown[name] = {
            "count": len(lats),
            "mean_ms": round(safe_mean(lats), 2),
            "p50_ms": round(percentile(lats, 50), 2),
            "p95_ms": round(percentile(lats, 95), 2),
            "p99_ms": round(percentile(lats, 99), 2),
        }

    # Slow queries: top 5 by total_latency_ms
    ranked = sorted(traces, key=lambda t: t.get("total_latency_ms", 0), reverse=True)
    slow_queries = [
        {
            "trace_id": t["trace_id"],
            "question": t.get("question", "")[:80],
            "total_latency_ms": t["total_latency_ms"],
            "step_count": len(t.get("steps", [])),
        }
        for t in ranked[:5]
    ]

    return {
        "count": len(traces),
        "total_latency": {
            "mean_ms": round(safe_mean(total_latencies), 2),
            "p50_ms": round(percentile(total_latencies, 50), 2),
            "p95_ms": round(percentile(total_latencies, 95), 2),
            "p99_ms": round(percentile(total_latencies, 99), 2),
            "min_ms": round(min(total_latencies), 2) if total_latencies else 0,
            "max_ms": round(max(total_latencies), 2) if total_latencies else 0,
        },
        "step_breakdown": step_breakdown,
        "slow_queries": slow_queries,
    }


def collect_evaluation_dashboard(client: httpx.Client) -> dict[str, Any]:
    """Fetch evaluation dashboard metrics."""
    try:
        resp = client.get("/api/v1/evaluation/dashboard")
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPStatusError as exc:
        return {"error": f"HTTP {exc.response.status_code}", "detail": str(exc)}


def collect_evaluation_history(client: httpx.Client, limit: int = 50) -> dict[str, Any]:
    """Fetch evaluation history and compute trend data."""
    try:
        resp = client.get("/api/v1/evaluation/history", params={"limit": limit})
        resp.raise_for_status()
        records: list[dict] = resp.json()

        if not records:
            return {"count": 0, "metrics": {}}

        metric_keys = ["recall_at_k", "mrr", "faithfulness", "context_precision", "answer_relevancy"]
        metrics: dict[str, dict] = {}
        for key in metric_keys:
            values = [r[key] for r in records if r.get(key) is not None]
            if values:
                metrics[key] = {
                    "mean": round(safe_mean(values), 4),
                    "min": round(min(values), 4),
                    "max": round(max(values), 4),
                    "latest": round(values[0], 4) if values else 0,
                }

        return {"count": len(records), "metrics": metrics}
    except httpx.HTTPStatusError as exc:
        return {"error": f"HTTP {exc.response.status_code}", "detail": str(exc)}


def collect_knowledge_gaps(client: httpx.Client) -> dict[str, Any]:
    """Fetch knowledge gap statistics."""
    try:
        resp = client.get("/api/v1/gaps/statistics")
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPStatusError as exc:
        return {"error": f"HTTP {exc.response.status_code}", "detail": str(exc)}


def collect_prometheus_metrics(client: httpx.Client) -> dict[str, Any]:
    """Scrape the /metrics Prometheus endpoint and summarize key metrics."""
    try:
        resp = client.get("/metrics")
        resp.raise_for_status()
        text = resp.text
    except Exception as exc:
        return {"error": str(exc)}

    summary: dict[str, Any] = {
        "http_requests_total": 0,
        "http_request_duration_seconds_p50": 0.0,
        "http_request_duration_seconds_p95": 0.0,
        "http_request_duration_seconds_p99": 0.0,
        "raw_metric_count": 0,
    }

    # Parse simple Prometheus text format
    durations: list[float] = []
    request_total = 0
    metric_lines = 0

    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        metric_lines += 1

        # Sum http_requests_total
        if line.startswith("http_requests_total"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    request_total += float(parts[-1])
                except ValueError:
                    pass

        # Collect histogram bucket upper bounds for duration
        if "http_request_duration_seconds_bucket" in line:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    durations.append(float(parts[-1]))
                except ValueError:
                    pass

    summary["http_requests_total"] = request_total
    summary["raw_metric_count"] = metric_lines

    if durations:
        durations.sort()
        summary["http_request_duration_seconds_p50"] = round(percentile(durations, 50), 4)
        summary["http_request_duration_seconds_p95"] = round(percentile(durations, 95), 4)
        summary["http_request_duration_seconds_p99"] = round(percentile(durations, 99), 4)

    return summary


# ---------------------------------------------------------------------------
# Health scoring & recommendations
# ---------------------------------------------------------------------------


def compute_health_score(
    rag: dict[str, Any],
    eval_dashboard: dict[str, Any],
    gaps: dict[str, Any],
    prometheus: dict[str, Any],
) -> tuple[float, list[str]]:
    """Return (score 0-100, list of recommendations)."""
    score = 100.0
    recommendations: list[str] = []

    # RAG latency penalty
    p95 = rag.get("total_latency", {}).get("p95_ms", 0)
    if p95 > 5000:
        score -= 20
        recommendations.append("RAG p95 latency exceeds 5s -- consider query caching or index optimisation")
    elif p95 > 3000:
        score -= 10
        recommendations.append("RAG p95 latency exceeds 3s -- review retrieval and reranking steps")

    # Slow queries penalty
    slow_count = len(rag.get("slow_queries", []))
    if slow_count >= 3:
        score -= 10
        recommendations.append(f"{slow_count} slow queries detected -- investigate top offenders")

    # Evaluation metrics penalty
    faith = eval_dashboard.get("faithfulness", 1.0)
    if faith < 0.7:
        score -= 15
        recommendations.append(f"Faithfulness score is low ({fmt_pct(faith)}) -- review answer generation prompts")
    elif faith < 0.85:
        score -= 5
        recommendations.append(f"Faithfulness could be improved ({fmt_pct(faith)}) -- consider stricter grounding")

    recall = eval_dashboard.get("recall_at_5", 1.0)
    if recall < 0.5:
        score -= 15
        recommendations.append(f"Recall@5 is low ({fmt_pct(recall)}) -- check embedding quality and chunk strategy")
    elif recall < 0.7:
        score -= 5
        recommendations.append(f"Recall@5 could be better ({fmt_pct(recall)}) -- review hybrid search weights")

    answer_rel = eval_dashboard.get("answer_relevancy", 1.0)
    if answer_rel < 0.6:
        score -= 10
        recommendations.append(f"Answer relevancy is low ({fmt_pct(answer_rel)}) -- refine prompt templates")

    # Knowledge gaps penalty
    open_gaps = gaps.get("open_gaps", 0) if isinstance(gaps.get("open_gaps"), (int, float)) else 0
    if open_gaps > 20:
        score -= 10
        recommendations.append(f"{open_gaps} open knowledge gaps -- prioritise content ingestion for common questions")
    elif open_gaps > 5:
        score -= 5
        recommendations.append(f"{open_gaps} open knowledge gaps -- review and address recurring unanswered topics")

    if not recommendations:
        recommendations.append("System is healthy -- no immediate action required")

    return max(score, 0.0), recommendations


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------

DIVIDER = "=" * 72
THIN_DIVIDER = "-" * 72


def print_section(title: str) -> None:
    print()
    print(DIVIDER)
    print(f"  {title}")
    print(DIVIDER)


def print_table(headers: list[str], rows: list[list[str]]) -> None:
    """Print a simple aligned text table."""
    if not rows:
        print("  (no data)")
        return
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            if i < len(col_widths):
                col_widths[i] = max(col_widths[i], len(str(cell)))
    col_widths = [w + 2 for w in col_widths]

    header_line = "".join(h.ljust(col_widths[i]) for i, h in enumerate(headers))
    print(f"  {header_line}")
    print(f"  {''.join('-' * w for w in col_widths)}")
    for row in rows:
        line = "".join(str(cell).ljust(col_widths[i]) for i, cell in enumerate(row))
        print(f"  {line}")


def render_report(
    rag: dict[str, Any],
    eval_dashboard: dict[str, Any],
    eval_history: dict[str, Any],
    gaps: dict[str, Any],
    prometheus: dict[str, Any],
) -> None:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print()
    print(DIVIDER)
    print(f"  Enterprise Knowledge Copilot -- Metrics Report")
    print(f"  Generated: {now}")
    print(DIVIDER)

    # -- RAG Traces --
    print_section("RAG Trace Analysis")
    count = rag.get("count", 0)
    print(f"  Traces collected: {count}")
    if count > 0:
        tl = rag["total_latency"]
        print()
        print("  Overall Latency Distribution:")
        print_table(
            ["Metric", "Value"],
            [
                ["Mean", fmt_ms(tl["mean_ms"])],
                ["P50", fmt_ms(tl["p50_ms"])],
                ["P95", fmt_ms(tl["p95_ms"])],
                ["P99", fmt_ms(tl["p99_ms"])],
                ["Min", fmt_ms(tl["min_ms"])],
                ["Max", fmt_ms(tl["max_ms"])],
            ],
        )

        steps = rag.get("step_breakdown", {})
        if steps:
            print()
            print("  Step-Level Breakdown (sorted by mean latency):")
            sorted_steps = sorted(steps.items(), key=lambda kv: kv[1]["mean_ms"], reverse=True)
            print_table(
                ["Step", "Count", "Mean", "P50", "P95", "P99"],
                [
                    [
                        name,
                        str(s["count"]),
                        fmt_ms(s["mean_ms"]),
                        fmt_ms(s["p50_ms"]),
                        fmt_ms(s["p95_ms"]),
                        fmt_ms(s["p99_ms"]),
                    ]
                    for name, s in sorted_steps
                ],
            )

        slow = rag.get("slow_queries", [])
        if slow:
            print()
            print("  Slowest Queries:")
            print_table(
                ["Trace ID", "Question", "Latency", "Steps"],
                [
                    [s["trace_id"][:12] + "...", s["question"], fmt_ms(s["total_latency_ms"]), str(s["step_count"])]
                    for s in slow
                ],
            )

    # -- Evaluation --
    print_section("Evaluation Metrics (Dashboard)")
    if "error" in eval_dashboard:
        print(f"  Error: {eval_dashboard['error']}")
    else:
        print_table(
            ["Metric", "Value"],
            [
                ["Recall@5", fmt_pct(eval_dashboard.get("recall_at_5", 0))],
                ["MRR", fmt_pct(eval_dashboard.get("mrr", 0))],
                ["Faithfulness", fmt_pct(eval_dashboard.get("faithfulness", 0))],
                ["Context Precision", fmt_pct(eval_dashboard.get("context_precision", 0))],
                ["Answer Relevancy", fmt_pct(eval_dashboard.get("answer_relevancy", 0))],
                ["Total Evaluations", str(eval_dashboard.get("total_evaluations", 0))],
            ],
        )

    print_section("Evaluation History Trends")
    if "error" in eval_history:
        print(f"  Error: {eval_history['error']}")
    elif eval_history.get("count", 0) == 0:
        print("  No evaluation records found.")
    else:
        metrics = eval_history.get("metrics", {})
        print(f"  Records analysed: {eval_history['count']}")
        print_table(
            ["Metric", "Mean", "Min", "Max", "Latest"],
            [
                [
                    name,
                    fmt_pct(m.get("mean", 0)),
                    fmt_pct(m.get("min", 0)),
                    fmt_pct(m.get("max", 0)),
                    fmt_pct(m.get("latest", 0)),
                ]
                for name, m in metrics.items()
            ],
        )

    # -- Knowledge Gaps --
    print_section("Knowledge Gaps")
    if "error" in gaps:
        print(f"  Error: {gaps['error']}")
    else:
        for key, value in gaps.items():
            print(f"  {key}: {value}")

    # -- Prometheus / System --
    print_section("System Metrics (Prometheus)")
    if "error" in prometheus:
        print(f"  Error: {prometheus['error']}")
    else:
        print_table(
            ["Metric", "Value"],
            [
                ["HTTP Requests Total", str(int(prometheus.get("http_requests_total", 0)))],
                ["Duration P50", f"{prometheus.get('http_request_duration_seconds_p50', 0):.4f}s"],
                ["Duration P95", f"{prometheus.get('http_request_duration_seconds_p95', 0):.4f}s"],
                ["Duration P99", f"{prometheus.get('http_request_duration_seconds_p99', 0):.4f}s"],
                ["Scraped Metrics", str(prometheus.get("raw_metric_count", 0))],
            ],
        )

    # -- Health Score --
    score, recommendations = compute_health_score(rag, eval_dashboard, gaps, prometheus)
    print_section("Health Score & Recommendations")
    bar_len = 40
    filled = int(bar_len * score / 100)
    bar = "#" * filled + "-" * (bar_len - filled)
    print(f"  [{bar}] {score:.0f}/100")
    print()
    for i, rec in enumerate(recommendations, 1):
        print(f"  {i}. {rec}")

    print()
    print(DIVIDER)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_report_data(
    rag: dict[str, Any],
    eval_dashboard: dict[str, Any],
    eval_history: dict[str, Any],
    gaps: dict[str, Any],
    prometheus: dict[str, Any],
) -> dict[str, Any]:
    score, recommendations = compute_health_score(rag, eval_dashboard, gaps, prometheus)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "health_score": score,
        "recommendations": recommendations,
        "rag_traces": rag,
        "evaluation_dashboard": eval_dashboard,
        "evaluation_history": eval_history,
        "knowledge_gaps": gaps,
        "system_metrics": prometheus,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect and analyse metrics from Enterprise Knowledge Copilot."
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000",
        help="Base URL of the running API (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--token",
        required=True,
        help="JWT bearer token for authentication",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save the report as JSON",
    )
    parser.add_argument(
        "--trace-limit",
        type=int,
        default=100,
        help="Max number of RAG traces to fetch (default: 100)",
    )
    args = parser.parse_args()

    headers = {"Authorization": f"Bearer {args.token}"}

    with httpx.Client(base_url=args.base_url, headers=headers, timeout=30.0) as client:
        print("Collecting RAG traces...")
        rag = collect_rag_traces(client, limit=args.trace_limit)

        print("Collecting evaluation dashboard...")
        eval_dashboard = collect_evaluation_dashboard(client)

        print("Collecting evaluation history...")
        eval_history = collect_evaluation_history(client)

        print("Collecting knowledge gap statistics...")
        gaps = collect_knowledge_gaps(client)

        print("Collecting Prometheus metrics...")
        prometheus = collect_prometheus_metrics(client)

    render_report(rag, eval_dashboard, eval_history, gaps, prometheus)

    if args.output:
        report = build_report_data(rag, eval_dashboard, eval_history, gaps, prometheus)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\nReport saved to {args.output}")


if __name__ == "__main__":
    main()
