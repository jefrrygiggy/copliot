# Enterprise Knowledge Copilot

## Project Goal

Build an enterprise-grade knowledge governance platform based on:

* FastAPI
* LangChain + LangGraph
* MySQL
* Redis
* RabbitMQ (replacing Kafka)
* Milvus
* MinIO

---

## Technology Stack

* **Language**: Python 3.12+
* **Package Manager**: uv
* **Web Framework**: FastAPI + Uvicorn
* **ORM**: SQLAlchemy 2.0 + Alembic
* **Validation**: Pydantic v2
* **Auth**: JWT (python-jose) + bcrypt (direct)
* **Cache**: Redis (session, RAG, embedding cache)
* **Message Queue**: RabbitMQ (aio-pika)
* **Object Storage**: MinIO
* **Lexical Retrieval (BM25)**: in-process `rank_bm25` + `jieba` (replaces Elasticsearch; corpus sourced from MySQL `document_chunks`)
* **Vector Search**: Milvus 2.4+
* **LLM**: OpenAI GPT-4o
* **Embedding**: BAAI/bge-large-zh-v1.5 (local)
* **Reranker**: BAAI/bge-reranker-large (local)
* **RAG Framework**: LangChain + LangGraph
* **Monitoring**: Prometheus + prometheus-fastapi-instrumentator

---

## Project Structure

```
src/copilot/
├── main.py                    # FastAPI application entry
├── config.py                  # Pydantic Settings
├── dependencies.py            # Global DI
├── domain/                    # DDD Domain Layer (pure Python)
│   ├── auth/                  # User, Role, Permission entities
│   ├── document/              # Document, Chunk, ACL entities
│   ├── chat/                  # Session, Message entities
│   ├── evaluation/            # Dataset, Record entities
│   └── knowledge_gap/         # Knowledge Gap entities
├── application/               # Application Layer (Services + DTOs)
│   ├── auth/service.py        # AuthService
│   ├── document/service.py    # DocumentService
│   ├── chat/service.py        # ChatService
│   ├── evaluation/service.py  # EvaluationService
│   └── knowledge_gap/service.py
├── infrastructure/            # Infrastructure Layer
│   ├── database/              # SQLAlchemy models + connection
│   ├── repositories/          # Repository implementations
│   ├── redis/                 # Redis cache client
│   ├── rabbitmq/              # RabbitMQ publisher + consumers
│   ├── minio/                 # MinIO storage client
│   ├── milvus/                # Milvus vector client
│   ├── llamaindex/            # LlamaIndex stores (Milvus dense + in-process BM25)
│   └── langchain/             # LLM, Embedding, Reranker factories
├── interfaces/                # Interface Layer (API routers)
│   ├── auth/router.py
│   ├── users/router.py
│   ├── documents/router.py
│   ├── chat/router.py
│   ├── rag/router.py
│   ├── gaps/router.py
│   ├── evaluation/router.py
│   ├── mcp/router.py
│   └── health/router.py
└── rag/                       # RAG Engine
    ├── state.py               # AgentState TypedDict
    ├── graph.py               # LangGraph StateGraph
    └── nodes/                 # Graph nodes
        ├── intent_analysis.py
        ├── chat.py
        ├── clarification.py
        ├── retrieval.py       # Hybrid Search
        ├── document_grading.py
        ├── query_rewrite.py
        ├── answer_generation.py
        ├── faithfulness_check.py
        └── fallback.py
```

---

# Architecture Principles

Follow:

* Clean Architecture
* DDD
* Repository Pattern
* Service Layer Pattern

**Critical Rules:**

* Business logic must not be placed inside routers
* Domain layer must not depend on infrastructure
* Services depend on Repository interfaces, not implementations
* Routers only handle HTTP concerns (validation, serialization, DI)

---

# Coding Rules

## Python

* Python 3.12+
* Type Hints Required (use `str | None` not `Optional[str]`)
* Async First (all I/O operations must be async)
* Pydantic v2 (use `model_config` not `class Config`)

---

## FastAPI

* Use APIRouter with prefix
* Use Dependency Injection for DB sessions and auth
* Use Response Model for all endpoints
* Use OpenAPI Documentation (summary, description)

---

## Database

* SQLAlchemy 2.0 (use `Mapped`, `mapped_column`, not Column)
* Alembic Migration (use `alembic revision --autogenerate`)
* UUID primary keys for all tables
* Common mixins: UUIDMixin, TimestampMixin

Do not use raw SQL unless necessary.

---

## Redis

Use Redis for:

* Session Cache: `chat:history:{session_id}`
* RAG Cache: `rag:cache:{question_hash}`
* Embedding Cache: `embedding:{chunk_hash}`

---

## RabbitMQ

Use RabbitMQ for:

* Document Parsing: `document.parse` queue
* Embedding Generation: `document.embed` queue
* Index Building: `document.index` queue

All long-running jobs must be asynchronous.

Consumer chain: parse → embed (BGE) → index (Milvus; BM25 reads the DB corpus directly, no separate index)

---

## RAG Rules

Always use Hybrid Search:

```
Milvus (vector) + in-process BM25 (rank_bm25 + jieba)
↓
Merge & Deduplicate
↓
Rerank (BGE-reranker)
↓
TopK → LLM (GPT-4o)
```

Never directly use Vector Search only.

LangGraph workflow:

```
IntentAnalysis → {chat | knowledge | ambiguous}
knowledge → Retrieval → DocumentGrading → {pass → Generate | retry → QueryRewrite → Retrieval}
Generate → FaithfulnessCheck → END
```

---

## Security Rules

All APIs require authentication except:

* POST /api/v1/auth/register
* POST /api/v1/auth/login
* GET /health

Use JWT Authentication (access + refresh tokens).

Use RBAC Authorization (require_role dependency).

---

## Testing Rules

Every Service must have:

* Unit Tests (mock Repository layer)

Every API must have:

* Integration Tests (test client + test DB)

Target Coverage: ≥ 80%

---

## Documentation Rules

When adding new modules, update:

* docs/API.md
* docs/DATABASE.md
* docs/ARCHITECTURE.md

Keep documents synchronized with implementation.

---

## Development Workflow

1. Read docs
2. Create implementation plan
3. Implement feature (following Clean Architecture)
4. Write tests (unit + integration)
5. Update documentation
6. Submit changes

---

## Claude Code Workflows

This project uses Claude Code workflows for phased development:

| Workflow | Phase | Description |
|----------|-------|-------------|
| `scaffold` | Phase 0 | Project skeleton, dependencies, Docker infra |
| `auth` | Phase 1 | JWT auth, RBAC, user management |
| `document` | Phase 2 | Document upload, MinIO, RabbitMQ async pipeline |
| `chat` | Phase 3 | Chat sessions, messages, SSE streaming |
| `rag` | Phase 4 | LangGraph RAG engine, hybrid search, knowledge gap |
| `evaluation` | Phase 5 | RAG quality evaluation, metrics dashboard |
| `infra` | Phase 6 | MCP, Prometheus, Dockerfile, middleware, docs |
| `enterprise-hardening` | Maintenance | Security, consistency, RAG runtime, architecture, CI, and release verification |

To start development, run Phase 0 first:
```
# Tell Claude: "Execute the scaffold workflow"
```

For the enterprise hardening workflow, run one phase at a time and review the
diff before continuing:

```text
# Tell Claude: "Execute the enterprise-hardening workflow with
# args = { from_phase: 1, to_phase: 1 }"
```

The workflow has eight resumable phases. Set `finish_multi_agent: true` only
when the current change set should include the full persistent HITL approval
flow. Set `run_eval: true` only when the evaluation infrastructure and paid LLM
calls are available.
