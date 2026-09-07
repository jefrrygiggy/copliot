# System Architecture

## Tech Stack

### Backend
- FastAPI + Uvicorn
- SQLAlchemy 2.0 (async)
- Alembic
- Pydantic v2

### Frontend
- Vue 3 + TypeScript + Vite
- Vue Router (authenticated, capability-guarded route tree)
- Pinia (authentication, roles, permissions and principal state)
- vue-i18n (Simplified Chinese / English, browser-persisted locale)
- Axios (JWT access/refresh interceptors) + Fetch ReadableStream (SSE chat)
- Blue/teal responsive design system with desktop and mobile navigation

### AI Framework
- LangChain
- LangGraph
- LlamaIndex (document-access layer: native VectorStores + RRF fusion)
- LangSmith

### LLM
- Provider factory supporting OpenAI and Anthropic-compatible protocols

### Embedding
- Current runtime/evaluation provider: Alibaba Cloud Bailian / DashScope `text-embedding-v4` (remote API, 1024 dim)
- Optional provider: BGE via a self-hosted remote HTTP service or local model fallback

### Reranker
- Current runtime/evaluation provider: Alibaba Cloud Bailian / DashScope `qwen3-rerank` (remote API)
- Optional provider: BGE via a self-hosted remote `/rerank` service or local cross-encoder

### Storage
- MySQL 8.4 (`asyncmy`, `utf8mb4`)
- Redis
- MinIO

### Search
- Milvus (vector search)
- In-process BM25 (`rank_bm25` + `jieba`), corpus sourced from MySQL chunks

### Message Queue
- RabbitMQ (replacing Kafka)

### Auth
- JWT (python-jose) + bcrypt (direct)
- Administrator RBAC management: user-role, user-department, account status,
  role-permission and document-ACL assignment with audit logging
- `require_permission()` enforces capability boundaries for RAG Lab, MCP,
  observability, knowledge-gap resolution and evaluation operations; ADMIN
  principals implicitly satisfy all capabilities

### Monitoring
- Prometheus + prometheus-fastapi-instrumentator
- Structured logging (Python logging module)

---

# System Diagram

```
User → Vue 3 Frontend → FastAPI API Gateway
                     │
                     ├── Auth Service
                     ├── User Service
                     ├── Document Service
                     ├── Chat Service (SSE)
                     ├── RAG Service (Agentic)
                     ├── Evaluation Service
                     ├── Knowledge Gap Service
                     └── MCP Service
                     │
                     ▼
                Infrastructure
                     │
                     ├── MySQL (identity, docs, chat, gaps, eval, outbox)
                     ├── Redis (cache: session, RAG, embedding, chat history)
                     ├── RabbitMQ (parse → embed → index → gap regression)
                     ├── MinIO (file storage)
                     ├── MySQL chunks → in-process BM25 (lexical search)
                     └── Milvus (vector search)
```

The Vue client mirrors the same boundary without treating UI hiding as
authorization. `GET /api/v1/users/me` hydrates the Pinia principal; `auth.can()`
filters navigation and router metadata blocks direct URL access. Business users
only see Q&A and authorized documents. `KNOWLEDGE_MANAGER` owns the content
backlog and evaluation workflow, while `rag:query`, `tool:execute`, and
`observability:read` unlock the engineering/operations surface. The frontend
also exposes a non-technical role guide at `/access-guide` so users can
understand responsibilities without reading permission codes.

---

# Agentic RAG Flow (LangGraph)

The trusted knowledge path has eight responsibilities: intent analysis, hybrid
retrieval, evidence grading, one bounded query rewrite, answer generation,
deterministic rule verification, faithfulness checking, and safe fallback.
Chat, clarification, and tool execution are side branches. Query-understanding
and multi-query expansion are intentionally owned by the Multi-Agent
Supervisor, so Research does not create a second planning layer.

Before invoking the graph, a deterministic router selects one of three strategies
from intent, rule-classified complexity, keywords, and the caller's latency
budget. It makes no LLM call. Every strategy keeps Dense + BM25 hybrid retrieval;
only top-k, cache, context budget, source diversity, and verification depth vary.
Redis checkpoints use a `tenant:user:session` thread key for resumability; an
in-memory saver preserves local continuity when Redis is unavailable.

```
START
  ↓
Intent Analysis  ← classifies question as chat/knowledge/ambiguous
  ↓
  ├── chat: ChatNode → END
  ├── ambiguous: ClarificationNode → END
  └── knowledge: RetrievalNode
                      ↓
                  Document Grading
                      ↓
            ┌─────────┼─────────┐
            pass      weak       empty-after-rewrite
            ↓         ↓         ↓
        AnswerGen  Rewrite   Fallback
            ↓         ↓         ↓
        Verify     back to   END
            ↓      Retrieval
       Faithful
            ↓
           END
```

The chat SSE path subscribes only to answer-producing LangGraph model runs
(`answer_generation`, `chat`, `clarification`, `fallback`). Model tokens are
masked through a bounded streaming buffer before being emitted, so the Vue UI
updates during generation rather than replaying a completed answer in slices.
The graph's final answer remains authoritative: if verification or masking
normalizes the draft, a `replace` event makes the UI and persisted message
identical. Verification verdicts remain in trace/evaluation metadata and are
never appended to the end-user answer as heuristic warnings.

LlamaIndex streams from `AsyncStreamingResponse`; multi-agent streaming filters
callback tokens by the `final_synthesis` tag. Browser abort, HTTP disconnect
and async-generator close propagate to the provider task, so a cancelled stream
never reaches the assistant-message commit.

---

# Multi-Agent Human Approval

`RAG_ENGINE=multi_agent` performs one capability decision at the engine
boundary. The router returns `rag_fast`, `ops`, `quality`, or `multi_agent`
and has a deterministic keyword fallback when the model is unavailable.
Knowledge questions take the single LangGraph fast path. A single operation or
analysis request enters the graph with a pre-seeded one-step Ops/Quality plan,
so it cannot be mistaken for ordinary RAG. Multi-role requests enter the
Supervisor, which plans bounded work for Research, Ops, Quality, and Reviewer.
All Anthropic-compatible routing/tool-selection calls include both system and
human turns; a system-only `/messages` request is never emitted. Research uses an isolated
`{session}:research:{step}` checkpoint namespace and returns its citations,
verification verdict, claims, and faithfulness score. The Supervisor LLM selects
Reviewer only for cross-document, high-risk, conflicting, or explicitly verified
answers. Plan validation forces Reviewer to depend on prior Research steps, and
Reviewer reuses their diagnostics instead of paying for the same check twice. Built-in tools are
registered explicitly during application startup, so Agent capability never
depends on whether an MCP discovery endpoint happened to run first.

Supervisor `parallel_groups` are executable, not descriptive metadata:
dependency-ready steps in the selected group are emitted as LangGraph `Send`
packets. `agent_outputs` and `handoff_count` use reducers, while every expert
returns a one-result delta carrying its original `step_index`. Parallel branches
therefore merge without lost updates and dependent steps still wait for their
prerequisites.

The Ops expert parses the real tool and parameters before calling LangGraph
`interrupt()`. The payload and SHA-256 parameter fingerprint are persisted in
`agent_approval_requests`; graph checkpoints use Redis (with an in-process
fallback only when Redis is unavailable). An administrator other than the
requester approves/rejects in `/admin/approvals`. The exact tool verdict is
committed before `Command(resume=...)`; tool execution still independently
checks RBAC and the persisted `(tool, requester, param_hash)` allow record.

Readiness covers MySQL, Redis, RabbitMQ, Milvus, MinIO and the three model
capabilities. MinIO is actively probed; model probes validate credentials,
provider wiring and embedding dimension without recurring paid inference.

---

# Async Pipeline (RabbitMQ)

```
Document Upload
   ↓ validate file + required visibility (public / department / role / user)
MinIO immutable source object
   ↓
MySQL transaction: logical document + v1 snapshot + initial ACL + versioned parse outbox event
   ↓
Outbox dispatcher (FOR UPDATE SKIP LOCKED + Publisher Confirm + persistent message)
   ↓
RabbitMQ Exchange (topic: "copilot", at-least-once)
   ↓
document.parse   ←  layout-aware element tree → version-scoped heading-aware parent/child chunks
   ↓
document.embed   ←  EmbeddingConsumer uses configured provider (currently DashScope; Redis-cached, recomputes on miss)
   ↓
document.index   ←  IndexConsumer replaces only (document_id, document_version) in Milvus
                    then atomically switches active_version and bumps tenant corpus generation
                    via LlamaIndex IngestionPipeline + native VectorStores
                    (MilvusVectorStore, v2 collection; BM25 reads the DB corpus (no ES index; idempotent
                    delete-by-document before re-insert; ACL metadata as scalar/keyword fields)
   ↓ same DB transaction: mark INDEXED + write gap-regression outbox events
knowledge_gap.reverify ← rerun original failed question → compare metrics → archive or keep open
```

`document.parse` accepts four formats and applies a dedicated mainstream
preprocessor before the shared parent/child chunker:

| Format | Type-specific preprocessing |
| --- | --- |
| TXT | BOM/UTF-8 fast path, Chinese GB18030 preference, `charset-normalizer` fallback, Unicode NFKC and control-character cleanup |
| Markdown | `markdown-it-py` CommonMark tokens; removes front matter/comments while retaining headings, lists, tables and code blocks |
| DOCX | `python-docx`按OOXML正文顺序恢复Heading、段落、列表、表格和题注；页眉页脚不进入正文树 |
| PDF | Docling优先恢复阅读顺序、Heading、列表、表格、题注、页码/坐标并支持OCR；失败时回退到`pypdf`版面文本与页眉页脚清理 |

四种解析器统一输出有序 `StructuredDocument`/`DocumentElement`，而不是先压平成纯文本。
`heading_aware_parent_child` 只在单个元素超长时使用Overlap；表格独立切片，超长表格按行拆分并重复表头。
子Chunk目标360 Token、硬上限480 Token，以控制检索粒度并兼容可选 BGE Provider；父Chunk最大1000 Token，
只保存在MySQL并在Rerank后扩展，不参与Embedding。Chunk metadata保留heading path、element ids/types、
页码范围、parser和token count。

The upload transaction never publishes directly to RabbitMQ. Multiple
dispatchers safely compete for pending rows with `SKIP LOCKED`; only a confirmed
publish advances the Outbox state. Consumers deduplicate by `event_id` and
process a build only while `event.document_version == documents.pending_version`
(with a constrained legacy-v1 compatibility path). Parse deletes only that
version's chunks and index deletes only that version's vectors. This also rejects
failed/cancelled same-version messages that arrive late; comparing only
`current_version > event_version` is not sufficient.
This is at-least-once delivery with idempotent effects, not an exactly-once claim.
An administrator can call `POST /documents/{id}/reprocess` for a terminal
document: the original immutable MinIO object is reused as a pending revision,
and the same Outbox pipeline rebuilds chunks/indexes without interrupting a
healthy active revision. `PUT /documents/{id}/content` follows the same path but
stores new immutable bytes under a unique per-attempt key. Its `If-Match` CAS
prevents lost updates; chunk hashes reuse unchanged embeddings from Redis.

The knowledge-governance loop reuses the same reliability contract. Negative
feedback is stored as an idempotent occurrence and merged into a tenant-scoped
gap. A remediation request records a golden answer and exact document version.
The index consumer atomically queues regression for every gap waiting on that
version, so a crash cannot leave the document indexed without a durable
follow-up. The regression consumer deduplicates by event id, rejects obsolete
versions, persists full before/after metrics, and auto-archives only after all
quality gates pass.

**Document-access layer (LlamaIndex)**: ingestion writes through `infrastructure/llamaindex/ingest.py`
(`build_text_nodes` -> `IngestionPipeline(transformations=[], vector_store=milvus_vs).arun` -> separate
Milvus `async_add`; single-write, BM25 reads the DB, no ES double-write). Embeddings are pre-computed upstream and attached to `TextNode`s, so the pipeline
runs with *empty* transformations (no re-embedding). Retrieval reads via `HybridLlamaRetriever`
(`infrastructure/llamaindex/retriever.py`). The legacy `milvus_client` singleton remains
for the old v1 collection; the v2 Milvus store (`document_chunks_v2`) + DB-sourced BM25 are what the RRF retriever reads.

For every request the retriever captures one MySQL snapshot of `INDEXED/READY`
document IDs and their `active_version`. Dense retrieval pushes
`ACL AND OR(document_id, document_version)` into Milvus; BM25 builds only the
same active-version corpus. Both legs are checked again before RRF, and parent
expansion requires the same document ID and version. Pending, historical, or
unversioned vector rows therefore fail closed. Historical objects/chunks may be
retained for rollback or delayed garbage collection without becoming searchable.

Only child chunks enter Embedding, Milvus and BM25. Parent rows remain in
MySQL. After RRF and reranking, child hits are expanded to same-document parents
and duplicate parents are collapsed. The final Context Guard authorizes every
expanded source before it reaches the LLM, while `matched_chunk_id/content`
preserves retrieval evidence.

---

# Hybrid Search

```
User Query
  ↓
Embed (DashScope text-embedding-v4)  <- current remote provider; query failure degrades to [] -> BM25-only
  ↓
MilvusVectorStore (dense, COSINE) ┐  each store's NATIVE retriever, called separately
                                  │  (NOT QueryFusionRetriever - it lacks return_exceptions,
in-process BM25 (rank_bm25 + jieba) ─────────┘  so one sub-retriever failure aborts the whole call)
  ↓
Reciprocal Rank Fusion (RRF, k=60)   <- rank-based 1/(k+rank): makes dense + BM25 comparable
  ↓ (fixes BC-014 at the root - raw cosine vs BM25 are never merged)
Rerank (DashScope qwen3-rerank)      <- current remote provider -> local BGE fallback -> merge order
  ↓
Top-K Documents (list[dict], contract B)
  ↓
Parent expansion (after rerank; child provenance retained)
  ↓
Final ACL Context Guard
  ↓
Configurable LLM -> Answer
```

**Why RRF, not raw-score merge**: Milvus cosine is in [0,1], in-process BM25 is unbounded.
The old hand-written `_merge_results` interleaved them by first-seen dedup and the rerank/packing
fallbacks then touched the raw `score` field - which silently mis-ranked whenever a high-BM25 tech
doc outranked the more-relevant low-cosine chunk (BC-010/BC-014). RRF replaces raw scores with a
rank-based fused score `1/(k+rank)` summed across lists, so the two sources are directly comparable
regardless of native score scales. The fusion lives in `infrastructure/llamaindex/retriever.py`
(`_reciprocal_rank_fusion`), matching `QueryFusionRetriever._reciprocal_rerank_fusion`.

**Per-retriever degradation**: Milvus failure -> BM25-only; BM25 failure -> Milvus-only; both fail -> `[]`.
Each degradation increments `degradation_events_total.labels(component="milvus"|"bm25").inc()`.
This is why the two retrievers are called *separately* inside try/except rather than fused by
`QueryFusionRetriever` (which calls `asyncio.gather` without `return_exceptions` and propagates any
sub-retriever exception, aborting the whole call).

---

# LlamaIndex Document-Access Layer

The document-access layer (ingestion + retrieval) is owned by LlamaIndex; orchestration stays in
LangGraph. The split is deliberate: LlamaIndex's native `VectorStore` abstractions handle storage
schema and fusion, while LangGraph keeps the reflection workflow (intent/grading/rewrite/verification),
Supervisor multi-agent, and HITL - the resume/interview selling points that justify the architecture.

```
infrastructure/llamaindex/
├── vector_stores.py   # MilvusVectorStore singleton + in-process BM25 (v2 collection; BM25 reads DB corpus)
├── ingest.py          # build_text_nodes + IngestionPipeline write + idempotent delete
├── retriever.py       # HybridLlamaRetriever: native retrievers -> RRF -> list[dict] (contract B)
├── reranker.py        # BGERerankPostprocessor (LlamaIndex NodePostprocessor wrapper)
├── query_engine.py    # RetrieverQueryEngine factory (RetrieverQueryEngine compatibility path)
└── settings.py        # configure_llamaindex: LLM + embedding patch into LlamaIndex Settings
```

**Write path** (`ingest.py`): `TextNode`s carry pre-computed embeddings + ACL metadata as first-class
fields. `document_id` is set via `node.relationships[NodeRelationship.SOURCE]` (the LlamaIndex idiom) -
`node_to_metadata_dict` reads it from `ref_doc_id` and writes the `document_id` column. An
`IngestionPipeline` with empty transformations forwards already-embedded nodes to
`MilvusVectorStore.async_add` (single-write; the BM25 leg reads its corpus from MySQL
`document_chunks`, so there is no ES index or double-write). `text_key="text"` matches `TextNode.dict()['text']`.

**Read path** (`retriever.py`): `HybridLlamaRetriever.aretrieve(query, top_k, *, accessible_document_ids)`
returns `list[dict]` with keys `id, content, score, source, document_id, department_ids(list[str]),
role_ids(list[str]), title, filename`. `score` is the RRF-fused rank score (not raw cosine/BM25).

**Reranker**: with the current `RERANK_PROVIDER=dashscope`,
`infrastructure/langchain/reranker.py` uses a 3-tier fallback: DashScope `qwen3-rerank` -> local BGE
`HuggingFaceCrossEncoder.score` (run via `asyncio.to_thread` so model loading and inference never block
the event loop) -> merge-order passthrough. With `RERANK_PROVIDER=bge`, the first tier can instead be
the self-hosted remote BGE `/rerank` endpoint. Every tier **preserves all ACL fields**
(`document_id`/`department_ids`/`role_ids`/`title`/`filename`) so source provenance remains available
to the final Context Guard. (langchain >= 1.0 dropped `CrossEncoderReranker`; we call
`.score([(query, content), ...])` directly - same model, no dropped dependency.)

---

# ACL: Two-Boundary Zero-Trust

```
1. Retrieval pre-filter:           MetadataFilter(document_id IN accessible_document_ids)
                                    - Milvus: VectorIndexRetriever filters= (native IN -> document_id in [...])
                                    - BM25:  SQL `WHERE document_id IN (ids)` at the repository (corpus from MySQL)
                                    - None  -> admin / no filter; [] -> return [] immediately (sees nothing)
2. Final Context Guard:            filter_by_acl(graded_docs, user_id, dept, role_ids, accessible_document_ids)
                                    immediately before context is sent to the LLM
Admin branch:                       is_admin -> accessible_document_ids=None -> full access
```

The accessible set is computed from tenant, department, role, direct user grant,
and document visibility. ACL provenance is stored as first-class scalar (Milvus)
fields at ingestion, and the BM25 leg pre-filters via SQL `IN` at the repository (corpus from
MySQL `document_chunks`), so the pre-filter is efficient - no Python-side fetch-then-filter.
Documents without ACL entries are treated as **public** (freshly uploaded docs remain searchable
until ACLs are set). ACL resolution failure is **fail-closed** for non-admin users: retrieval
returns no protected documents instead of widening scope. Only an authenticated administrator's
`SecurityContext.is_admin` produces the explicit full-access bypass.

The Vue administrator surface at `/admin/access` consumes the authenticated
access-control catalog and mutation endpoints. Route visibility is role-aware for
usability, while every backend operation independently requires `ADMIN`; the UI
is never treated as the authorization boundary. Self-lockout protection lives in
`AuthService`, not the router.

---

# Redis Caching

| Key Pattern                    | Purpose                     | TTL    |
| ------------------------------ | --------------------------- | ------ |
| `chat:history:{session_id}`   | Conversation history         | 1 hour |
| `rag:cache:{version}:{tenant_id}:{acl_fingerprint}:{corpus_version}:{strategy}:{question_hash}` | Cached RAG results (ACL/tenant/strategy/corpus-isolated; a cache hit never bypasses a fresh authorization decision) | 1 hour |
| `embedding:{chunk_hash}`      | Cached embeddings           | 7 days |

The RAG cache key components are: `version` (`v3`; bumping invalidates all prior entries),
`tenant_id` (from the request `SecurityContext`), `acl_fingerprint`
(`SecurityContext.acl_fingerprint()` — the authorization decision encoded into the key,
so an entry written under one ACL is a miss for a different ACL), `corpus_version`
(the tenant's transactional `tenant_corpus_versions.corpus_version`; a lookup
failure uses a one-shot namespace rather than risking a stale hit),
`strategy` (RAG strategy name, e.g. `standard`; `default` when absent), and
`question_hash` (`sha256(normalized_question)[:16]`, normalized as `strip().lower()`).

---

# Project Structure (Clean Architecture / DDD)

```
src/copilot/
├── main.py                # FastAPI app, middleware, exception handlers, Prometheus
├── config.py              # Pydantic Settings
├── dependencies.py        # DI: get_db
│
├── domain/                # Pure Python entities + value objects + exceptions
│   ├── auth/
│   ├── document/
│   ├── chat/
│   ├── evaluation/
│   └── knowledge_gap/
│
├── application/           # Services + DTOs
│   ├── auth/
│   ├── document/
│   ├── chat/
│   ├── evaluation/
│   ├── knowledge_gap/
│   └── audit/             # Audit log service
│
├── infrastructure/        # External concerns
│   ├── database/          # SQLAlchemy models + connection
│   ├── repositories/      # Repository pattern
│   ├── redis/             # Redis client + cache
│   ├── rabbitmq/          # Publisher + 3 consumers
│   ├── minio/             # Object storage
│   ├── milvus/            # Legacy vector client (v1 collection)
│   ├── langchain/         # LLM, Embedding, Reranker factories (lazy)
│   └── llamaindex/        # v2 document-access: vector_stores, ingest, retriever, reranker, settings
│
├── interfaces/            # HTTP layer
│   ├── auth/
│   ├── users/
│   ├── documents/
│   ├── chat/
│   ├── rag/
│   ├── gaps/
│   ├── evaluation/
│   ├── mcp/
│   ├── health/
│   └── middleware.py      # Logging + ErrorHandler middlewares
│
└── rag/                   # Agentic RAG engine
    ├── state.py           # AgentState TypedDict
    ├── graph.py           # LangGraph StateGraph
    └── nodes/             # trusted RAG + chat/clarification/action branches
```

---

# Architecture Rules

1. Business logic must not be in routers — Routers are thin: parse request → call service → return response
2. Domain layer must not depend on infrastructure — Pure Python, no framework imports
3. Services depend on Repository interfaces, not implementations
4. External clients (LLM, Milvus, Reranker, LlamaIndex vector stores) use **lazy initialization** to avoid heavy imports at startup
5. All long-running jobs are async via RabbitMQ
6. Retrieval scores from different sources are never merged raw - Milvus cosine and BM25 scores are fused by **RRF** (rank-based), never by raw score (BC-014)
7. LlamaIndex owns the document-access layer (ingestion + retrieval); LangGraph owns orchestration. Rerank/packing consume the RRF-fused `list[dict]` (contract B), so the shape is stable across both.

---

# Security Model

```
User → RBAC (Role-Based Access Control)
  ↓
JWT Token (access in-memory + refresh in HttpOnly cookie)
  ↓
get_current_user → SecurityContext (roles + permissions)
  ↓
require_role(*roles) for administrator governance
require_permission(*capabilities) for product/operations actions
  ↓
Document ACL two-boundary zero-trust (see "ACL: Two-Boundary Zero-Trust" above)
```

### Token handling (auth hardening)

- **Refresh rotation + reuse detection (H5):** each refresh is single-use - the
  presented refresh token's `jti` is revoked before a new one is issued. If a
  refresh whose `jti` is already revoked reappears, the request is rejected
  (`401`) and a security warning is logged (reuse/replay of a rotated chain).
  Rotation is fail-closed: if the revocation store is unavailable, the refresh
  is refused rather than issuing a successor that cannot invalidate its
  predecessor.
- **Refresh token in an HttpOnly cookie (H6):** the refresh token is delivered
  as an `HttpOnly; Secure; SameSite=Lax` cookie scoped to `/api/v1/auth` and is
  never echoed in a response body. Client JS cannot read it, so an XSS payload
  cannot exfiltrate a long-lived refresh credential. The access token is
  short-lived and held in memory only; on reload it is re-minted via the cookie.
  `COOKIE_SECURE` toggles the `Secure` flag for local HTTP dev.
- **Self-registration gate + admin provisioning (H7):** `ALLOW_SELF_REGISTER`
  (default `false`) closes `POST /auth/register` (`403`). Account provisioning
  is admin-only via `POST /users` (RBAC `ADMIN`), which creates the user and
  assigns roles/department/status through the validated `update_user_access`
  path (existence checks + self-lockout guard).

### Per-session RAG retrieval strategy

`chat_sessions.strategy` (`VARCHAR(50)`, nullable) carries a per-session
override of the RAG retrieval strategy. The `ChatService` reads
`session.strategy` before each `engine.query` / `engine.stream_query` call and
forwards it as `strategy_name` to the RAG engine. The orchestrator's
`STRATEGY_MAP` (`fast_faq | standard | deep_research`)
maps the override to a configured `RAGStrategy`; a missing/invalid value
falls back to automatic selection. `POST /chat/sessions` accepts an optional
`strategy`; `PUT /chat/sessions/{session_id}/strategy` updates it at runtime
(passing `null` clears the override). The strategy applies only to the next
RAG call — historical messages are not re-scored.

Distinct from `HYBRID_RETRIEVAL_ENABLED` (infrastructure-level hybrid/dense
switch); both dimensions compose.

---

# Observability

- **Logging**: Every request logged with method, path, status code, duration (ms)
- **Error Handling**: All domain exceptions mapped to HTTP status codes
- **Audit Log**: Login, upload, delete, permission changes recorded in `audit_logs` table
- **Metrics**: Prometheus endpoint at `/metrics` exposes:
  - `http_requests_total`
  - `http_request_duration_seconds`
  - `retrieval_hits_total{source="milvus"|"bm25"|"merged"}` - per-source hit counts (observed in the retriever where pre-fusion lists are known)
  - `degradation_events_total{component="milvus"|"bm25"|"embedding"|"reranker"}` - counts every graceful degradation
  - `rerank_latency_seconds`
  - Python process metrics
- **Operations UI**: `/system-status` combines `/health/ready` dependency
  probes with permission-protected `/api/v1/rag/stats`; only principals with
  `observability:read` (or ADMIN) can enter the page.

---

# Knowledge-gap Governance Loop

The content backlog is a verified quality workflow rather than a manual
checklist:

```text
RAG failure / negative feedback
        ↓ normalize + tenant-scoped aggregation
priority = question_count × failure_rate × business_weight
        ↓ Top N operator queue
triage + indexed remediation document + ground truth
        ↓ rerun tenant/category evaluation slice
latest ≥ target AND latest - baseline ≥ minimum improvement
        ├── true  → ARCHIVED
        └── false → IN_PROGRESS (retain for another remediation attempt)
```

The gap row retains the linked document, generated evaluation dataset,
baseline/latest scores, verification count and resolution notes. Evaluation
records carry `knowledge_gap_id`, making every automatic archive traceable to
the exact quality run. Successful observations update the denominator without
creating a new backlog item; failure writes use normalized-question aggregation
and MySQL row locking to avoid lost counter increments.

---

# Quantitative Evaluation

RAG 系统的端到端量化测试，使用 **多 agent 并行** 执行。详见 [docs/QUANT_EVAL.md](QUANT_EVAL.md)。

- **回归口径**：固定金标准先比较baseline/candidate，发布前再按当前3档运行配置检查局部退化
- **指标体系**：文档级IR、证据级检索、生成质量、规则校验和性能成本；指标用于判断改动是否提升，不把档位当主报告维度
- **编排**：run → judge → aggregate/report，所有产物记录代码、数据集、模型与RAG配置版本
- **工具链**：`src/copilot/application/evaluation/metrics.py`（纯函数指标）、`scripts/quant_eval.py`（切片执行）、`scripts/quant_judge_merge.py`（judge 合并）、`scripts/quant_report.py`（报告聚合）、`.claude/workflows/quant_eval.wf.js`（编排）
- **校验层纳入报告**：`answer_verification` 的 verdict / grounded_ratio / citation_coverage 首次作为量化指标
- **指标命名澄清**：`retrieval_score_avg`（top-5 检索片段原始 score 均值，诊断性、不进 gate）与 `context_precision`（gen，LLM 裁判的上下文精度，受 0.75/0.55 阈值约束）已分离命名，消除"原始 score 均值被误标为上下文精度并误判 FAIL"的语义冲突（详见 [QUANT_EVAL.md](QUANT_EVAL.md)）。`quant_report.py --reaggregate` 可在指标定义变更后从既有 records 重算 summary，无需重跑 eval。
- **可复现性元数据（P1-3/P1-4）**：每切片写 `experiment`（git_sha / git_dirty / ran_at / rag_config / model_versions，标识产出代码与配置）；`judged.json` 写 `judge_meta`（裁判模型/provider/base_url/temperature/prompt_version/judged_at）+ 每题 `reasoning`，合并入切片顶层 `judge_meta` 与 `record.judge.reasoning`。报告第 1 节"Provenance"展示这些字段，使跨 run 可比性与坏例排查成为可能。详见 [QUANT_EVAL.md §9](QUANT_EVAL.md)。
