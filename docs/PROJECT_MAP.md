# Project Map

> Last read: 2026-07-18. This is a compact implementation map, not a replacement
> for the API/architecture specifications. It records the current code paths and
> intentional places to begin future work.

## 1. System At A Glance

`Enterprise Knowledge Copilot` is an authenticated enterprise knowledge platform.
It accepts documents, asynchronously parses/indexes them, serves hybrid RAG chat,
records knowledge gaps and RAG evaluations, and exposes controlled operations as
MCP-style tools.

| Area | Implementation |
| --- | --- |
| Backend | Python 3.12, FastAPI, async SQLAlchemy, Alembic |
| Frontend | Vue 3, Vite, TypeScript, Vue Router, Pinia, vue-i18n, Axios |
| Core stores | MySQL, Redis, RabbitMQ, MinIO, Milvus; in-process BM25 reads MySQL chunks |
| AI | LangChain/LangGraph; configurable LLM; current remote DashScope embedding/rerank, optional remote/local BGE |
| Alternate retrieval engines | LangGraph (default), LlamaIndex, multi-agent |
| Observability | Prometheus, LangSmith (optional), in-memory/Redis RAG traces |

## 2. Runtime Entry Points

| Entry | Role |
| --- | --- |
| `src/copilot/main.py` | FastAPI application, middleware, exception mapping, router registration, lifespan and optional workers |
| `src/copilot/config.py` | `Settings`; process environment overrides `.env` |
| `src/copilot/dependencies.py` | Request-scoped Unit of Work plus legacy async database session |
| `docker-compose.yml` | MySQL, Redis, RabbitMQ, MinIO, Milvus and optional application/workers |
| `Dockerfile`, `docker-entrypoint.sh` | Container build/startup |
| `frontend/src/main.ts`, `frontend/src/App.vue`, `frontend/src/router/index.ts` | Browser app and authenticated route tree |
| `scripts/start-all.ps1`, `scripts/start-middleware.ps1` | Local orchestration helpers |
| `scripts/quant_*.py`, `scripts/collect_metrics.py` | Offline RAG evaluation/reporting |

Startup connects Redis opportunistically, rejects a weak JWT secret outside DEBUG,
optionally starts the three RabbitMQ consumers, and closes Redis/RabbitMQ/DB on
shutdown. All API routers are registered below `/api/v1` except `/health` and
Prometheus `/metrics`.

## 3. Backend Boundaries

| Directory | Responsibility |
| --- | --- |
| `domain/` | Dataclass-style entities, value objects and domain exceptions for auth, document, chat, evaluation, knowledge gaps |
| `application/` | DTOs and use-case services: authentication, document lifecycle/ACL, conversation, audit, evaluation, knowledge gaps |
| `infrastructure/database/` | SQLAlchemy models, engine/session factory and Alembic schema |
| `infrastructure/repositories/` | Async persistence operations for the application services |
| `infrastructure/{redis,rabbitmq,minio,milvus}/` | External persistence/search/message adapters |
| `infrastructure/langchain/` | LLM and model-provider selection; DashScope current, remote/local BGE optional |
| `infrastructure/llamaindex/` | LlamaIndex settings, hybrid retriever, rerank postprocessor and query engine |
| `interfaces/` | Thin FastAPI routers, authentication dependencies and HTTP middleware |
| `rag/` | LangGraph workflow, retrieval/security/ACL/cache/context/trace and engine adapters |
| `agent/` | Tool registry/executor and document, gap, evaluation, and knowledge tools |
| `multi_agent/` | Capability router, supervisor and research/ops/quality/reviewer expert graph |

## 4. HTTP Surface

All following routers require JWT except registration, login and health.

| Prefix | Primary capabilities |
| --- | --- |
| `/auth` | register, login, refresh and logout; JWT jti is revoked in Redis when available |
| `/users` | current user and role-protected user management |
| `/documents` | upload/list/get/delete, update ACL and retry processing |
| `/chat` | sessions, messages, synchronous chat, SSE chat and answer feedback |
| `/rag` | direct graph query, graph/cache statistics and trace lookup |
| `/gaps` | list/get/resolve and statistics for knowledge gaps |
| `/evaluation` | datasets, bulk dataset ingestion, metric/history/dashboard and experiments |
| `/mcp` | registered tool discovery and controlled tool execution |
| `/health` | service health checks |

The Vue application maps authenticated pages to Dashboard, Chat, Documents, Gaps,
Evaluation, MCP Tools, RAG Lab, Traces and Settings. `frontend/src/api/client.ts`
attaches access tokens and retries one 401 after refresh. `frontend/src/i18n/`
provides browser-persisted Simplified Chinese and English locales, while the shared
blue/teal responsive design system lives in `frontend/src/styles/main.css`.
Administrators additionally receive `/admin/access` for user-role, department,
account-status and role-permission management; the Documents page exposes the
department/role ACL editor.

## 5. Core End-to-End Flows

### Document ingestion

1. `DocumentService.upload` accepts only `pdf`, `docx`, `txt`, and `md`,
   computes SHA-256, stores metadata and uploads to MinIO.
2. The same transaction writes a `document.parse` outbox event; the dispatcher
   publishes it with broker confirms. Retries increment the document version.
3. `DocumentParseConsumer`: download -> type-specific cleanup (PDF layout,
   DOCX structure, Markdown CommonMark, or TXT charset/text normalization) ->
   parent 1200 / child 400 with overlap -> database chunks -> `document.embed`.
4. `EmbeddingConsumer`: use Redis content-hash cache or the configured provider (currently DashScope) -> `document.index`.
5. `IndexConsumer`: replace document entries in Milvus with ACL metadata; BM25 reads
   the MySQL chunks directly, then the consumer marks the document `INDEXED`.
6. Any consumer failure rolls back the current transaction and marks `FAILED`.

### Chat and RAG

1. Chat saves the user message and invokes the singleton engine with a 60-second
   timeout. It falls back to direct LLM chat when RAG cannot provide an answer.
2. `RAG_ENGINE`: `langgraph` by default, `llamaindex`, or `multi_agent`.
3. LangGraph flow:
   `intent_analysis -> {chat | clarification | action_executor | retrieval -> document_grading -> answer_generation -> answer_verification -> faithfulness_check}`.
   Weak evidence gets one bounded rewrite; an empty result then runs safe fallback.
4. Retrieval rejects injection-like questions, builds an ACL filter, runs Milvus
   semantic plus in-process BM25 lexical retrieval, fuses with RRF, reranks and
   expands parent context. Embedding/search/rerank degradation has a fallback.
5. Answer generation applies the final fail-closed ACL Context Guard, preserves
   reranker order while packing to a token budget, emits source citation metadata
   and masks configured sensitive content. Verification and faithfulness checks
   complete the result.
6. LangGraph engine applies a named strategy, optional Redis answer cache, metrics,
   token counting and trace collection. SSE currently emits the completed answer in
   10-character chunks rather than token-level provider streaming.

### Actions, feedback and quality

- Intent `action_required` sends the request to the `agent` tool executor. Tools
  declare risk levels; high-risk calls require an approval flow in the multi-agent
  engine.
- Negative message feedback writes an audit entry and creates a `user_feedback`
  knowledge gap from the preceding user question.
- Evaluation runs queries for stored golden datasets, computes recall/MRR plus
  deterministic metrics, and uses LLM-as-judge when available with a deterministic
  fallback.

## 6. Data And Security Model

- MySQL models include users/roles/permissions/departments, documents/chunks/
  ACL entries, chat sessions/messages, audit logs, evaluation datasets/records and
  knowledge gaps. Migrations live in `migrations/versions/`.
- JWT access and refresh tokens carry `sub`, role list (access only), expiration,
  type and jti. Redis blacklist failure deliberately fails open to preserve service
  availability.
- Document ACL combines user department and roles. Retrieval passes allowed document
  IDs to both indexes, then performs a chunk-level second check before generation.
- Prompt-injection detection runs before retrieval and generation; answer output is
  masked for selected sensitive patterns.

## 7. Operational Configuration

Important `.env` settings: `DATABASE_URL`, `REDIS_URL`, `RABBITMQ_URL`, MinIO and
Milvus endpoints, `JWT_SECRET_KEY`, LLM provider/model keys,
DashScope credentials/model names, optional remote BGE URLs, `RAG_ENGINE`, `ENABLE_RABBITMQ_CONSUMERS`, LangSmith settings,
and degradation/context thresholds. The LLM provider is selected by configuration.

`uv` owns the Python environment. `npm` owns the frontend. The declared quality
tooling is pytest/pytest-asyncio/coverage, Ruff and mypy. The coverage threshold
is 80% with infrastructure adapters and domain data classes excluded.

## 8. Test Map

| Test group | Focus |
| --- | --- |
| `tests/unit/` | auth, chat, document parsing/chunking/ACL, RAG nodes/security/orchestrator, answer verification, MCP tools, evaluation and quant metrics |
| `tests/integration/` | auth, documents, chat/SSE, RAG/gaps, evaluation, MCP, health and middleware APIs |
| `tests/security/` | ACL isolation and prompt-injection/context/attribution defenses |
| `tests/evaluation/` | retrieval/fallback quality thresholds and golden dataset format |
| `tests/evaluation/datasets/golden_dataset.jsonl` | reusable evaluation corpus |

## 9. Implementation Watchpoints

These are observed code facts worth checking before related changes; they are not
automatically defects.

1. The evaluation module predates the current ports/UoW architecture and still uses
   SQLAlchemy models/repository implementations directly; migrate it before claiming
   complete Clean Architecture coverage.
2. SSE currently chunks a completed answer rather than forwarding provider tokens.
3. BM25 rebuilds/loads its MySQL-backed corpus on retrieval; introduce a
   corpus-version cache or external lexical service before large-corpus deployment.
4. Multi-agent handoff/HITL is experimental; simple questions delegate to the stable
   LangGraph RAG path and advanced paths need more E2E fault-injection tests.
5. Queue consumers only run when `ENABLE_RABBITMQ_CONSUMERS=true`; uploads otherwise
   remain in processing state unless workers are started elsewhere.
6. `seed_demo.py` directly builds MinIO/Milvus data for deterministic setup; use a
   real upload plus workers to demonstrate the asynchronous ingestion semantics.
7. README/CLAUDE describe architectural targets. This map reflects implementation;
   follow code and tests when they disagree.

## 10. Reading Order For Future Work

1. Start with `config.py`, `main.py`, then the relevant interface router.
2. Follow that router to its application service, repository/model and test file.
3. For answer behavior, start at `ChatService`, then `rag/engines/`, `rag/graph.py`
   and the relevant node.
4. For search or permission behavior, read `rag/nodes/retrieval.py`,
   `application/document/acl_service.py`, index clients and queue consumers together.
5. For UI changes, begin in `frontend/src/router/index.ts` and `components/AppShell.vue`, then the relevant `views/` page and `api/` module.

