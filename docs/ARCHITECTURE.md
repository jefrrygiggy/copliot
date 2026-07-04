# System Architecture

## Tech Stack

### Backend
- FastAPI + Uvicorn
- SQLAlchemy 2.0 (async)
- Alembic
- Pydantic v2

### AI Framework
- LangChain
- LangGraph
- LangSmith

### LLM
- OpenAI GPT-4o

### Embedding
- BAAI/bge-large-zh-v1.5 (local, 1024 dim)

### Reranker
- BAAI/bge-reranker-large (local)

### Storage
- PostgreSQL
- Redis
- MinIO

### Search
- Milvus (vector search)
- Elasticsearch (full-text, ik_max_word for Chinese)

### Message Queue
- RabbitMQ (replacing Kafka)

### Auth
- JWT (python-jose) + bcrypt (direct)

### Monitoring
- Prometheus + prometheus-fastapi-instrumentator
- Structured logging (Python logging module)

---

# System Diagram

```
User → Frontend → FastAPI API Gateway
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
                     ├── PostgreSQL (identity, docs, chat, gaps, eval)
                     ├── Redis (cache: session, RAG, embedding, chat history)
                     ├── RabbitMQ (async pipeline: parse → embed → index)
                     ├── MinIO (file storage)
                     ├── Elasticsearch (full-text search)
                     └── Milvus (vector search)
```

---

# Agentic RAG Flow (LangGraph)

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
            pass      fail      fail-2
            ↓         ↓         ↓
        AnswerGen  Rewrite   Fallback
            ↓         ↓         ↓
       Faithful    back to   END
            ↓      Retrieval
            ↓
           END
```

---

# Async Pipeline (RabbitMQ)

```
Document Upload
   ↓
RabbitMQ Exchange (topic: "copilot")
   ↓
document.parse   ←  DocumentParseConsumer extracts text & chunks
   ↓
document.embed   ←  EmbeddingConsumer uses BGE model
   ↓
document.index   ←  IndexConsumer writes to Milvus + Elasticsearch
```

---

# Hybrid Search

```
User Query
  ↓
Embed (BGE)
  ↓
Milvus (vector search) ─┐
                        ├── Merge & Deduplicate
Elasticsearch (full-text)┘
  ↓
Rerank (BGE-reranker)
  ↓
Top-K Documents
  ↓
LLM (GPT-4o) → Answer
```

---

# Redis Caching

| Key Pattern                    | Purpose                     | TTL    |
| ------------------------------ | --------------------------- | ------ |
| `chat:history:{session_id}`   | Conversation history         | 1 hour |
| `rag:cache:{question_hash}`   | Cached RAG results          | 1 hour |
| `embedding:{chunk_hash}`      | Cached embeddings           | 7 days |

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
│   ├── elasticsearch/     # Full-text search
│   ├── milvus/            # Vector search
│   └── langchain/         # LLM, Embedding, Reranker factories (lazy)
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
    └── nodes/             # 9 nodes: intent, chat, clarification, retrieval,
                           #         grading, rewrite, answer, faithfulness, fallback
```

---

# Architecture Rules

1. Business logic must not be in routers — Routers are thin: parse request → call service → return response
2. Domain layer must not depend on infrastructure — Pure Python, no framework imports
3. Services depend on Repository interfaces, not implementations
4. External clients (LLM, ES, Milvus, Reranker) use **lazy initialization** to avoid heavy imports at startup
5. All long-running jobs are async via RabbitMQ

---

# Security Model

```
User → RBAC (Role-Based Access Control)
  ↓
JWT Token (access + refresh)
  ↓
get_current_user dependency
  ↓
require_role(*roles) for admin endpoints
  ↓
Document ACL filtering in retrieval phase
```

---

# Observability

- **Logging**: Every request logged with method, path, status code, duration (ms)
- **Error Handling**: All domain exceptions mapped to HTTP status codes
- **Audit Log**: Login, upload, delete, permission changes recorded in `audit_logs` table
- **Metrics**: Prometheus endpoint at `/metrics` exposes:
  - `http_requests_total`
  - `http_request_duration_seconds`
  - Python process metrics
