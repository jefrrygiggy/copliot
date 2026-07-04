# System Architecture

## 技术栈

### Backend

* FastAPI
* SQLAlchemy 2.0
* Alembic
* Pydantic v2

### AI Framework

* LangChain
* LangGraph
* LangSmith

### Storage

* PostgreSQL
* Redis
* MinIO

### Search

* Milvus
* Elasticsearch

### Message Queue

* Kafka

---

# 系统架构

User

↓

Frontend

↓

FastAPI API Gateway

├── Auth Service

├── Chat Service

├── Document Service

├── Evaluation Service

└── MCP Service

↓

Infrastructure

├── PostgreSQL

├── Redis

├── Kafka

├── MinIO

├── Elasticsearch

└── Milvus

---

# Agentic RAG流程

START

↓

Intent Analysis

↓

Hybrid Retrieval

↓

Document Grading

↓

Query Rewrite

↓

Hybrid Retrieval

↓

Answer Generation

↓

Faithfulness Check

↓

END

---

# Redis缓存设计

## Session Cache

chat_session

chat_summary

conversation_memory

user_profile

---

## RAG Cache

rag:cache:{question_hash}

缓存：

* answer
* source_docs
* score

---

## Embedding Cache

embedding:{document_hash}

避免重复Embedding。

---

# Kafka异步链路

Document Upload

↓

Kafka

↓

DocumentParseConsumer

↓

EmbeddingConsumer

↓

IndexConsumer

↓

Milvus + Elasticsearch

---

# Hybrid Search

Milvus

*

Elasticsearch

↓

Merge

↓

Rerank

↓

TopK

↓

LLM

---

# 文件存储

文件上传

↓

MinIO

↓

Object Key

↓

PostgreSQL

数据库不存储实际文件。

---

# 权限模型

RBAC

User

↓

Role

↓

Permission

↓

Document ACL

检索阶段自动权限过滤。
