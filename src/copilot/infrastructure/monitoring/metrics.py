"""Custom Prometheus metrics for RAG monitoring.

Provides counters, histograms, and gauges for tracking RAG pipeline performance,
document ingestion, knowledge gaps, evaluations, and tool execution.
"""

from prometheus_client import Counter, Gauge, Histogram

# ---------------------------------------------------------------------------
# RAG Query Metrics
# ---------------------------------------------------------------------------

rag_queries_total = Counter(
    "rag_queries_total",
    "Total number of RAG queries processed",
    ["engine", "intent", "status"],
)

rag_latency_seconds = Histogram(
    "rag_latency_seconds",
    "End-to-end RAG query latency in seconds",
    ["engine"],
    buckets=(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
)

# ---------------------------------------------------------------------------
# RAG Strategy Metrics (Orchestrator)
# ---------------------------------------------------------------------------

rag_strategy_selections_total = Counter(
    "rag_strategy_selections_total",
    "Total number of strategy selections by the RAG orchestrator",
    ["strategy"],
)

rag_strategy_latency_seconds = Histogram(
    "rag_strategy_latency_seconds",
    "End-to-end RAG query latency per selected strategy in seconds",
    ["engine", "strategy"],
    buckets=(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
)

verification_verdicts_total = Counter(
    "verification_verdicts_total",
    "Total answer-verification verdicts (pass / warn / fail)",
    ["verdict", "strategy"],
)

# ---------------------------------------------------------------------------
# Retrieval Metrics
# ---------------------------------------------------------------------------

retrieval_hits_total = Histogram(
    "retrieval_hits_total",
    "Number of retrieval hits per query",
    ["source"],
    buckets=(0, 1, 2, 5, 10, 20, 50, 100),
)

# ---------------------------------------------------------------------------
# Rerank Metrics
# ---------------------------------------------------------------------------

rerank_latency_seconds = Histogram(
    "rerank_latency_seconds",
    "Reranker processing latency in seconds",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

# ---------------------------------------------------------------------------
# LLM Metrics
# ---------------------------------------------------------------------------

llm_generation_latency_seconds = Histogram(
    "llm_generation_latency_seconds",
    "LLM generation latency in seconds",
    ["model"],
    buckets=(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
)

# ---------------------------------------------------------------------------
# Document Ingestion Metrics
# ---------------------------------------------------------------------------

document_ingestion_total = Counter(
    "document_ingestion_total",
    "Total documents processed through the ingestion pipeline",
    ["status", "file_type"],
)

# ---------------------------------------------------------------------------
# Knowledge Gap Metrics
# ---------------------------------------------------------------------------

knowledge_gaps_total = Counter(
    "knowledge_gaps_total",
    "Total knowledge gaps detected",
    ["gap_type"],
)

# ---------------------------------------------------------------------------
# Evaluation Metrics
# ---------------------------------------------------------------------------

evaluation_runs_total = Counter(
    "evaluation_runs_total",
    "Total evaluation runs executed",
)

# ---------------------------------------------------------------------------
# Session Metrics
# ---------------------------------------------------------------------------

active_chat_sessions = Gauge(
    "active_chat_sessions",
    "Number of currently active chat sessions",
)

# ---------------------------------------------------------------------------
# Tool Execution Metrics
# ---------------------------------------------------------------------------

tool_executions_total = Counter(
    "tool_executions_total",
    "Total tool executions",
    ["tool_name", "status"],
)

# ---------------------------------------------------------------------------
# HTTP Request Metrics (explicit; prometheus_fastapi_instrumentator also provides these)
# ---------------------------------------------------------------------------

http_requests_total = Counter(
    "http_requests_total_custom",
    "Total HTTP requests (custom counter)",
    ["method", "endpoint", "status"],
)

http_request_duration_seconds = Histogram(
    "http_request_duration_seconds_custom",
    "HTTP request duration in seconds (custom)",
    ["method", "endpoint"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)

# ---------------------------------------------------------------------------
# Degradation Metrics
# ---------------------------------------------------------------------------

degradation_events_total = Counter(
    "degradation_events_total",
    "Total component degradation events",
    ["component"],
)

# ---------------------------------------------------------------------------
# Cache Metrics
# ---------------------------------------------------------------------------
rag_cache_total = Counter(
    "rag_cache_total",
    "RAG query cache hits and misses",
    ["result"],
)

rag_tokens_total = Counter(
    "rag_tokens_total",
    "Total tokens consumed by RAG queries",
    ["type"],
)
