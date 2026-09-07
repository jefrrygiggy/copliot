# Scripts

Utility scripts for the Enterprise Knowledge Copilot project.

## generate_resume_eval_datasets.py

Builds the deterministic draft data used by the resume-focused RAG, LangGraph and Multi-Agent evaluation plan.
It writes seven JSONL datasets plus `tests/evaluation/datasets/resume_eval_manifest.json`, and validates every
positive evidence locator against the 32 checked-in demo documents across TXT, Markdown, DOCX and PDF.

```powershell
# Generate or refresh the data files and manifest
.venv\Scripts\python.exe scripts\generate_resume_eval_datasets.py

# Fail if checked-in data, hashes, labels or source evidence no longer match
.venv\Scripts\python.exe scripts\generate_resume_eval_datasets.py --check
```

All generated labels use `draft_pending_independent_review`. Passing the generator checks proves deterministic
provenance and corpus grounding; it does not by itself make the data independently reviewed human gold.

## collect_metrics.py

Collects RAG traces, evaluation metrics, knowledge gap statistics, and
Prometheus system metrics from a running instance, then prints a formatted
health report to stdout.

### Prerequisites

The API server must be running and accessible. You need a valid JWT token
(obtained via `POST /api/v1/auth/login`).

All dependencies are already declared in `pyproject.toml` (`httpx`).

### Usage

```bash
# Basic usage (default base URL: http://localhost:8000)
uv run python scripts/collect_metrics.py --token <jwt_token>

# Custom base URL
uv run python scripts/collect_metrics.py --token <jwt_token> --base-url http://localhost:9000

# Save report to JSON file
uv run python scripts/collect_metrics.py --token <jwt_token> --output report.json

# Fetch more RAG traces (default: 100)
uv run python scripts/collect_metrics.py --token <jwt_token> --trace-limit 200
```

### Command-Line Arguments

| Argument         | Required | Default                    | Description                              |
| ---------------- | -------- | -------------------------- | ---------------------------------------- |
| `--token`        | Yes      | --                         | JWT bearer token for authentication      |
| `--base-url`     | No       | `http://localhost:8000`    | Base URL of the running API              |
| `--output`       | No       | --                         | Path to save JSON report                 |
| `--trace-limit`  | No       | `100`                      | Max RAG traces to fetch                  |

### What It Collects

1. **RAG Traces** (`GET /api/v1/rag/traces`)
   - Overall latency distribution (p50, p95, p99, min, max)
   - Step-level latency breakdown (intent analysis, retrieval, grading, generation, etc.)
   - Top 5 slowest queries

2. **Evaluation Dashboard** (`GET /api/v1/evaluation/dashboard`)
   - Recall@5, MRR, Faithfulness, Context Precision, Answer Relevancy
   - Total evaluation count

3. **Evaluation History** (`GET /api/v1/evaluation/history`)
   - Metric trends: mean, min, max, latest values

4. **Knowledge Gaps** (`GET /api/v1/gaps/statistics`)
   - Open/resolved gap counts and gap type distribution

5. **Prometheus Metrics** (`GET /metrics`)
   - HTTP request totals
   - Request duration percentiles

### Health Score

The script computes a 0-100 health score based on:

- RAG latency (p95 > 5s = -20, > 3s = -10)
- Number of slow queries (>= 3 = -10)
- Faithfulness (< 0.7 = -15, < 0.85 = -5)
- Recall@5 (< 0.5 = -15, < 0.7 = -5)
- Answer relevancy (< 0.6 = -10)
- Open knowledge gaps (> 20 = -10, > 5 = -5)

Recommendations are printed alongside the score.

### Example Output

```
========================================================================
  Enterprise Knowledge Copilot -- Metrics Report
  Generated: 2026-06-30 12:00:00 UTC
========================================================================

========================================================================
  RAG Trace Analysis
========================================================================
  Traces collected: 42

  Overall Latency Distribution:
  Metric    Value
  --------------------
  Mean      1234ms
  P50       980ms
  P95       3200ms
  P99       5100ms
  Min       200ms
  Max       8400ms

  ...

========================================================================
  Health Score & Recommendations
========================================================================
  [################################--------] 80/100

  1. RAG p95 latency exceeds 3s -- review retrieval and reranking steps
  2. 3 slow queries detected -- investigate top offenders
```

### Automated Collection

To run on a schedule (e.g., daily), use cron or a CI pipeline:

```bash
# Cron: collect daily at 09:00 and append to a dated file
0 9 * * * cd /path/to/project && uv run python scripts/collect_metrics.py --token $COPILOT_TOKEN --output /var/log/copilot/metrics-$(date +\%F).json
```
