# API Specification

Base URL: `/api/v1`

> **Note:** Health check, metrics, and Prometheus endpoints are at root level.

---

# Authentication

## Register

`POST /api/v1/auth/register`

Request:
```json
{
  "username": "admin",
  "email": "admin@test.com",
  "password": "123456"
}
```

Response (201):
```json
{
  "id": "uuid-string",
  "username": "admin",
  "email": "admin@test.com"
}
```

Error (400):
```json
{
  "detail": "Username already exists"
}
```

---

## Login

`POST /api/v1/auth/login`

Request:
```json
{
  "username": "admin",
  "password": "123456"
}
```

Response:
```json
{
  "access_token": "...",
  "refresh_token": "...",
  "token_type": "bearer",
  "expires_in": 7200
}
```

---

## Refresh Token

`POST /api/v1/auth/refresh`

Request:
```json
{
  "refresh_token": "..."
}
```

Response:
```json
{
  "access_token": "...",
  "refresh_token": "...",
  "token_type": "bearer",
  "expires_in": 7200
}
```

---

# User Management

## Current User

`GET /api/v1/users/me` — Authorization required

Response:
```json
{
  "id": "uuid-string",
  "username": "admin",
  "email": "admin@test.com",
  "department_id": null,
  "status": 1,
  "roles": ["EMPLOYEE"]
}
```

## User List

`GET /api/v1/users/` — Authorization required (ADMIN role)

Response:
```json
[
  {
    "id": "uuid-string",
    "username": "admin",
    "email": "admin@test.com",
    "status": 1
  }
]
```

---

# Document Management

## Upload Document

`POST /api/v1/documents/upload` — Authorization required, multipart file

Allowed types: `pdf, docx, doc, txt, md, xlsx, pptx`

Response:
```json
{
  "document_id": "uuid-string",
  "status": "PROCESSING"
}
```

## Document List

`GET /api/v1/documents/`

Response:
```json
[
  {
    "id": "uuid-string",
    "title": "report.txt",
    "filename": "report.txt",
    "file_size": 12,
    "file_type": "txt",
    "status": "PROCESSING",
    "created_at": "2026-06-10T10:00:00"
  }
]
```

## Document Detail

`GET /api/v1/documents/{document_id}`

## Delete Document

`DELETE /api/v1/documents/{document_id}` — 204 No Content

## Update ACL

`PUT /api/v1/documents/{document_id}/acl`

Request:
```json
{
  "department_ids": ["dept-uuid"],
  "role_ids": ["role-uuid"]
}
```

Response:
```json
{
  "status": "ok"
}
```

---

# Chat

## Create Session

`POST /api/v1/chat/sessions`

Request:
```json
{
  "title": "My Chat"
}
```

## List Sessions

`GET /api/v1/chat/sessions`

## Get Session

`GET /api/v1/chat/sessions/{session_id}`

## Get Messages

`POST /api/v1/chat/sessions/{session_id}/messages?limit=50`

## Send Message

`POST /api/v1/chat/chat`

Request:
```json
{
  "session_id": "uuid",
  "message": "你好"
}
```

## Stream Chat (SSE)

`POST /api/v1/chat/chat/stream`

Response: `text/event-stream` with data chunks

---

# Agentic RAG

## Query

`POST /api/v1/rag/query`

Request:
```json
{
  "session_id": "uuid",
  "question": "2026版报销制度"
}
```

Response:
```json
{
  "answer": "...",
  "sources": [
    {"id": "chunk-uuid", "source": "doc-uuid", "score": 0.91}
  ],
  "faithfulness": 0.92,
  "intent": "knowledge"
}
```

Workflow:
```
IntentAnalysis → {chat | clarification | knowledge}
knowledge → Retrieval → DocumentGrading → {pass → AnswerGeneration → FaithfulnessCheck | retry → QueryRewrite | fail → Fallback}
```

---

# Knowledge Gap

## List Gaps

`GET /api/v1/gaps/`

## Gap Statistics

`GET /api/v1/gaps/statistics`

Response:
```json
{
  "total": 5,
  "open": 3,
  "by_type": {"no_result": 2, "hallucination": 1}
}
```

## Get Gap

`GET /api/v1/gaps/{gap_id}`

## Resolve Gap

`POST /api/v1/gaps/{gap_id}/resolve`

---

# Evaluation

## Create Dataset

`POST /api/v1/evaluation/datasets`

Request:
```json
{
  "question": "报销流程是什么？",
  "ground_truth": "提交申请单 → 审批 → 财务支付",
  "expected_documents": [{"id": "doc-uuid"}]
}
```

## List Datasets

`GET /api/v1/evaluation/datasets`

## Run Evaluation

`POST /api/v1/evaluation/run` — Evaluates all datasets using the RAG pipeline

Response:
```json
{
  "total": 1,
  "records": [
    {
      "id": "record-uuid",
      "dataset_id": "dataset-uuid",
      "recall_at_k": 0.5,
      "mrr": 1.0,
      "faithfulness": 0.85,
      "context_precision": 0.6,
      "answer_relevancy": 0.4
    }
  ]
}
```

## History

`GET /api/v1/evaluation/history?limit=20`

## Dashboard

`GET /api/v1/evaluation/dashboard`

Response:
```json
{
  "recall_at_5": 0.5,
  "mrr": 1.0,
  "faithfulness": 0.85,
  "context_precision": 0.6,
  "answer_relevancy": 0.4,
  "total_evaluations": 5
}
```

---

# MCP

## Execute Tool

`POST /api/v1/mcp/`

Request:
```json
{
  "tool_name": "sql_agent",
  "parameters": {"query": "SELECT 1"}
}
```

## List Tools

`GET /api/v1/mcp/tools`

---

# Infrastructure

## Health Check (no auth)

`GET /health`

Response:
```json
{
  "status": "ok"
}
```

## Metrics (Prometheus, no auth)

`GET /metrics`

Exposes:
- `http_requests_total` (counter)
- `http_request_duration_seconds` (histogram)
- `process_*` (Python process metrics)
