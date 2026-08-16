# API Specification

Base URL: `/api/v1`

> **Note:** Health check, metrics, and Prometheus endpoints are at root level.

## Frontend client contract

The Vue client in `frontend/src/api/` uses this API surface directly:

- Axios (`withCredentials`) attaches the in-memory access token; on a 401 it
  transparently refreshes via the HttpOnly refresh cookie and retries once.
  The access token is never persisted (memory only); the refresh token lives in
  an HttpOnly cookie the JS cannot read (H6).
- `POST /chat/chat/stream` is consumed with `fetch` + `ReadableStream` because it is a POST SSE endpoint.
- Document lifecycle values are canonical uppercase values (`UPLOADING`, `PROCESSING`, `INDEXING`, `INDEXED`, `READY`, `FAILED`, `DELETED`).
- Evaluation uses the collection-level endpoints `/evaluation/run`, `/evaluation/history`, `/evaluation/dashboard`, and `/evaluation/datasets`.
- MCP execution uses `POST /mcp/` with `{ "tool_name": "...", "parameters": {} }`.
- `/users/me` is the frontend authorization source of truth; route/menu visibility
  is derived from its `permissions` array, not decoded from JWT claims.

The Vite development proxy forwards `/api/*` and `/health/*` to
`http://127.0.0.1:8000`.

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

> **Self-registration gate (H7):** `POST /auth/register` is gated by
> `ALLOW_SELF_REGISTER` (default `false`). When disabled the endpoint returns
> `403` and account provisioning is admin-only via `POST /users`. Enable only
> in trusted single-tenant deployments that want open signup.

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
  "refresh_token": null,
  "token_type": "bearer",
  "expires_in": 7200
}
```

> **Refresh token in an HttpOnly cookie (H6):** the refresh token is set as an
> `HttpOnly; Secure; SameSite=Lax` cookie scoped to `/api/v1/auth` and is not
> echoed in the body (`refresh_token` is `null`). Client JS cannot read it; the
> browser attaches it automatically to subsequent `/auth/*` requests. The access
> token stays in memory only.

---

## Refresh Token

`POST /api/v1/auth/refresh`

The refresh token is read exclusively from the HttpOnly cookie set by
`/auth/login` (no request body). The endpoint rotates the credential: the
presented refresh is revoked (single-use) and a fresh one is issued in a new
cookie.

**Reuse detection (H5):** if the presented refresh token's `jti` is already on
the revocation list (already rotated), the request is rejected with `401` and a
security warning is logged - a legitimate client uses the new refresh returned
by the prior rotation, so the old one reappearing means the chain was
intercepted or replayed.

Response:
```json
{
  "access_token": "...",
  "refresh_token": null,
  "token_type": "bearer",
  "expires_in": 7200
}
```

## Logout

`POST /api/v1/auth/logout`

Revokes the caller's access token (from the `Authorization` header) and the
refresh token (from the HttpOnly cookie) and clears the refresh cookie.
Unauthenticated on purpose: an expired token must still be revocable. If a jti
could not be written to the revocation store (Redis down) it is reported in
`unrevoked_jtis`; logout never silently fails.

---

# User Management

## Change current password

`PUT /api/v1/users/me/password` — authenticated user

```json
{"current_password":"OldPassword!1","new_password":"NewPassword!2","confirm_password":"NewPassword!2"}
```

Changing the password increments `credential_version`; every previously issued
access/refresh token is rejected immediately.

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
  "roles": ["EMPLOYEE"],
  "permissions": ["document:read", "chat:use"]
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
    "department_id": "department-uuid",
    "status": 1,
    "roles": ["ADMIN"],
    "role_ids": ["role-uuid"]
  }
]
```

## Create user (admin provisioning)

`POST /api/v1/users/` - ADMIN only

Replaces open self-registration when `ALLOW_SELF_REGISTER` is `false` (H7).
Creates the account and assigns roles/department/status in one call through the
same validated path as `PUT /users/{id}/access` (role/department existence
checks + self-lockout guard).

```json
{
  "username": "newuser",
  "email": "newuser@test.com",
  "password": "StrongPassword!2026",
  "role_ids": ["role-uuid"],
  "department_id": "department-uuid",
  "status": 1
}
```

Response (201): the created user, same shape as `GET /users/` items (with
`roles` and `role_ids`).

## Access-control catalog

`GET /api/v1/users/access/catalog` — ADMIN only

Returns all assignable roles (including their `permission_ids`), permissions,
and departments used by the administrator UI.

## Update user access

`PUT /api/v1/users/{user_id}/access` — ADMIN only

```json
{
  "role_ids": ["role-uuid"],
  "department_id": "department-uuid",
  "status": 1
}
```

The service rejects an administrator attempting to disable their own account
or remove their own `ADMIN` role.

## Update role permissions

`PUT /api/v1/users/roles/{role_id}/permissions` — ADMIN only

```json
{
  "permission_ids": ["permission-uuid"]
}
```

Capability dependencies return HTTP 403 when the authenticated principal lacks
the required permission. Administrators implicitly satisfy every capability.
The developer/operations surface uses:

| Capability | Protected surface |
|---|---|
| `rag:query` | Direct RAG laboratory query |
| `tool:execute` | MCP status, catalog and execution |
| `observability:read` | RAG aggregate statistics and system-status UI |
| `gap:read` / `gap:write` | View and resolve knowledge-operations content backlog |
| `evaluation:run` | Create datasets, run evaluations and experiments |

---

# Document Management

## Upload Document

`POST /api/v1/documents/upload` — requires `document:write`, multipart form

Allowed types: `pdf, docx, txt, md`. Legacy binary `.doc`, spreadsheet and
presentation formats are rejected before storage.

Multipart fields:

| Field | Required | Description |
|---|---|---|
| `file` | yes | Source document |
| `title` | no | Defaults to the filename |
| `visibility` | yes | `public`, `department`, `role`, or `user` |
| `department_ids` | for `department` | Repeatable department UUID field |
| `role_ids` | for `role` | Repeatable role UUID field |
| `user_ids` | for `user` | Repeatable user UUID field |

The document row, its initial ACL, and the initial versioned `document.parse`
Outbox event are written in the same MySQL transaction. A
department-scoped upload requires at least one department; a role-scoped upload
requires at least one role; a user-scoped upload requires at least one user.
Non-admin authors may select only their own department or user identity.
Arbitrary department, role, or user targeting is admin-only.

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
    "version": 1,
    "active_version": 1,
    "pending_version": 1,
    "created_at": "2026-06-10T10:00:00"
  }
]
```

## Document Detail

`GET /api/v1/documents/{document_id}`

The response includes `version` (the current ETag/latest revision),
`active_version` (the revision currently served by retrieval), and nullable
`pending_version`. It also returns `ETag: "{version}"` for the next conditional
write.

## Replace Document Content

`PUT /api/v1/documents/{document_id}/content` — requires `document:write`,
multipart form, and `If-Match: "{version}"`.

The owner or an administrator submits the complete updated TXT/Markdown/DOCX/PDF
file. The logical `document_id` and ACL are preserved. A unique immutable MinIO
object and `document_versions` snapshot are staged with a database compare-and-
swap; the active version remains searchable while the new version runs through
parse → embed → index. Activation occurs only after indexing succeeds.

```json
{
  "document_id": "uuid-string",
  "version": 2,
  "active_version": 1,
  "pending_version": 2,
  "status": "PROCESSING",
  "changed": true
}
```

The response carries `ETag: "2"`. Missing `If-Match` returns `428`; a stale
ETag or an existing pending build returns `409`. Uploading bytes identical to
the active source is an idempotent response with `changed=false` and no new
version.

## Delete Document

`DELETE /api/v1/documents/{document_id}` — 204 No Content

## Update ACL

`PUT /api/v1/documents/{document_id}/acl`

Request:
```json
{
  "department_ids": ["dept-uuid"],
  "role_ids": ["role-uuid"],
  "user_ids": ["user-uuid"]
}
```

Response:
```json
{
  "status": "ok"
}
```

## Read ACL

`GET /api/v1/documents/{document_id}/acl` — ADMIN only

```json
{
  "document_id": "document-uuid",
  "department_ids": ["dept-uuid"],
  "role_ids": ["role-uuid"],
  "user_ids": ["user-uuid"]
}
```

---

# Chat

## Create Session

`POST /api/v1/chat/sessions`

Request:
```json
{
  "title": "My Chat",
  "strategy": "deep_research"
}
```

`strategy` is optional and persists the per-session RAG retrieval strategy
(`null` or omitted = orchestrator auto-selects at the next RAG call). Valid
values: `fast_faq | standard | deep_research`.

Response (`200`):
```json
{
  "id": "uuid",
  "title": "My Chat",
  "summary": "",
  "strategy": "deep_research",
  "created_at": "2026-07-19T...",
  "updated_at": "2026-07-19T..."
}
```

## List Sessions

`GET /api/v1/chat/sessions`

## Get Session

`GET /api/v1/chat/sessions/{session_id}`

## Get Messages

`GET /api/v1/chat/sessions/{session_id}/messages?limit=50`

Messages are returned in stable chronological order. Writing a message also
updates the parent session's `updated_at`, so the most recently active session
appears first in the session list.

## Delete Session

`DELETE /api/v1/chat/sessions/{session_id}`

Returns `204 No Content` and deletes the owned session plus its messages.
Missing sessions and sessions owned by another user both return `404`, avoiding
resource-existence disclosure. Demo smoke/matrix scripts delete their temporary
chat sessions in a `finally` block.

## Update Session Strategy

`PUT /api/v1/chat/sessions/{session_id}/strategy`

Persist a per-session RAG retrieval strategy override. The strategy is read on
the next `POST /chat/chat` or `POST /chat/chat/stream` call and passed through to
the RAG engine as `strategy_name`. Pass `strategy: null` to clear the override
and let the orchestrator auto-select at the next RAG call.

Request:
```json
{
  "strategy": "deep_research"
}
```

Returns `204 No Content`. Missing sessions and sessions owned by another user
both return `404` (consistent with `get_session_for_user` — no existence
disclosure). `updated_at` is intentionally not bumped: strategy changes do
not affect session list ordering.

## Send Message

`POST /api/v1/chat/chat`

Request:
```json
{
  "session_id": "uuid",
  "message": "你好",
  "latency_budget": "normal"
}
```

## Reprocess Document

`POST /api/v1/documents/{document_id}/reprocess` — ADMIN only

Rebuilds an `INDEXED`, `READY`, or `FAILED` document from its existing immutable
MinIO `object_key`; the source file is not uploaded again. The service reserves
a pending version and appends a fresh `document.parse` Outbox event. A healthy
old active version continues serving until the rebuild activates. Events are
processed only while their version exactly matches the current pending build.

```json
{
  "status": "reprocessing",
  "version": 4
}
```

An in-flight document returns `409`; a missing/deleted document returns `404`.

`latency_budget` is optional: `low | normal | unlimited`. Together with the
rule-classified intent, complexity, and keywords it selects one of three
deterministic strategies without an additional LLM call.

## Stream Chat (SSE)

`POST /api/v1/chat/chat/stream`

Response: `text/event-stream`. Each frame is `data: <json>\n\n` and uses one of:

- `step`: pipeline progress.
- `token`: a newly generated model token in `data.content`.
- `replace`: replace the current draft with the final verified/masked answer.
- `citations`: authorized source metadata.
- `done`: trace, engine, faithfulness metadata, and sources.
- `message_saved`: the committed assistant message ID.

For the LangGraph/simple-question path, `token` events are emitted from the
model callback while generation is still running. A cache hit returns its
already-computed answer immediately. Multi-agent complex requests forward only
provider tokens tagged `final_synthesis`; LlamaIndex consumes
`AsyncStreamingResponse.async_response_gen`. Neither path replays a completed
answer in fixed-size slices. Browser abort and HTTP disconnect cancel nested
generators/provider tasks, and no partial assistant message is committed.

High-risk runs emit `approval_required` with a persisted `approval_id`, exact
tool/parameters and parameter hash. The stream commits a waiting message and
ends without executing the tool.

## Message feedback

`POST /api/v1/chat/messages/{message_id}/feedback`

```json
{"sentiment":"negative","reason":"citation_error"}
```

Only owned assistant messages are accepted. The first negative rating creates
a knowledge-gap occurrence with the question, answer snapshot and selected
reason. The occurrence idempotency key is bound to the assistant message, so
repeated toggles do not inflate the gap. Deterministic normalization and a
conservative similarity threshold merge wording variants within the tenant.

---

# Human approval

- `GET /api/v1/agent-approvals?status=pending` — ADMIN list.
- `GET /api/v1/agent-approvals/{id}` — requester or ADMIN status poll.
- `POST /api/v1/agent-approvals/{id}/decision` — ADMIN approve/reject.

```json
{"decision":"approve","reason":"Change window confirmed"}
```

The requester cannot self-approve and rejection requires a reason. Approval
authorizes only the exact `(tool, user, param_hash)`, resumes the
Redis-checkpointed graph, and persists its final chat message.

---

# Runtime settings and readiness

- `GET /api/v1/settings` — authenticated allowlisted values and versions.
- `PATCH /api/v1/settings` — ADMIN optimistic updates via `expected_version`.
- `GET /health/ready` — MySQL, Redis, Milvus, RabbitMQ, MinIO, LLM,
  Embedding and Reranker; any required non-`ok` component returns HTTP 503.

Secrets and infrastructure endpoints are intentionally excluded from runtime settings.

---

# Agentic RAG

## Query

`POST /api/v1/rag/query?strategy=<name>` — requires `rag:query`

Optional query parameter `strategy` overrides the orchestrator's auto-selection:
`fast_faq` | `standard` | `deep_research`.
When omitted, the orchestrator picks a strategy from the query's intent / complexity / latency budget.

Request:
```json
{
  "session_id": "uuid",
  "question": "2026版报销制度",
  "latency_budget": "normal"
}
```

`latency_budget` accepts `low | normal | unlimited`. The selected strategy and
its routing inputs are recorded in response trace metadata.

Response:
```json
{
  "answer": "...",
  "sources": [
    {"id": "chunk-uuid", "source": "doc-uuid", "score": 0.91}
  ],
  "faithfulness": 0.92,
  "intent": "knowledge",
  "trace_id": "trace-uuid",
  "engine": "langgraph"
}
```

Workflow:
```
IntentAnalysis → {chat | clarification | knowledge}
knowledge → Retrieval → DocumentGrading → {pass → AnswerGeneration → FaithfulnessCheck | retry → QueryRewrite | fail → Fallback}
```

## Traces and statistics

- `GET /api/v1/rag/traces` — returns all traces to observability principals and
  only the caller's traces otherwise.
- `GET /api/v1/rag/traces/{trace_id}` — owner-scoped unless the caller can observe.
- `GET /api/v1/rag/stats` — requires `observability:read`.

---

# Knowledge Gap

## List Gaps

`GET /api/v1/gaps/` — requires `gap:read`

## Gap Statistics

`GET /api/v1/gaps/statistics` — requires `gap:read`

Response:
```json
{
  "total": 5,
  "open": 3,
  "archived": 1,
  "avg_priority_score": 2.4,
  "by_type": {"no_result": 2, "hallucination": 1}
}
```

## Top Priority Queue

`GET /api/v1/gaps/top?limit=10` — requires `gap:read`

Returns actionable OPEN/IN_PROGRESS/REEVALUATION_FAILED items for the caller's tenant, ordered by
`question_count × failure_rate × business_weight`. This is the queue pushed to
knowledge operators; closed history remains available through `/gaps`.

## Get Gap

`GET /api/v1/gaps/{gap_id}`

## Gap Detail and Evidence

`GET /api/v1/gaps/{gap_id}/detail` — requires `gap:read`

Returns the gap, every traceable feedback occurrence, and baseline/post-repair
evaluation records. Occurrences include the original question, answer snapshot,
failure reason and timestamp.

## Resolve Gap

`POST /api/v1/gaps/{gap_id}/resolve` — requires `gap:write`

This endpoint remains for legacy/manual closure. The normal governance flow is
triage plus verified automatic archive.

## Triage Gap

`POST /api/v1/gaps/{gap_id}/triage` — requires `gap:write`

```json
{
  "business_weight": 1.8,
  "category": "finance_budget",
  "target_score": 0.8,
  "min_improvement": 0.05
}
```

Recalculates priority and assigns the item to the authenticated operator when
`assigned_to` is omitted. The resulting status is `IN_PROGRESS`.

## Prepare Remediation and Automatic Regression

`POST /api/v1/gaps/{gap_id}/remediation` — requires `gap:write`

```json
{
  "document_id": "new-or-existing-document-uuid",
  "ground_truth": "业务确认后的标准答案"
}
```

The endpoint creates the one-question golden case and captures the pre-repair
baseline. If the selected document is still processing, the gap enters
`WAITING_FOR_INDEX`. The terminal index transaction changes it to
`REEVALUATION_QUEUED` and writes a `knowledge_gap.reverify` outbox event. If
the document is already indexed, that event is written by this request.

The regression consumer reruns only the original failed question. It archives
the gap when the composite target and minimum improvement pass, the remediation
document is recalled (`Recall@K = 1`), and faithfulness reaches the target.
Otherwise the task returns to `IN_PROGRESS` with the before/after metrics.

## Legacy Synchronous Verification

`POST /api/v1/gaps/{gap_id}/verify` — requires `gap:write`

```json
{
  "document_id": "indexed-document-uuid",
  "ground_truth": "业务确认后的标准答案"
}
```

The document must already be `INDEXED` or `READY`. This compatibility endpoint
runs a category synchronously; new clients should use `/remediation`.

---

# Evaluation

## Create Dataset

`POST /api/v1/evaluation/datasets` — requires `evaluation:run`

Request:
```json
{
  "question": "报销流程是什么？",
  "ground_truth": "提交申请单 → 审批 → 财务支付",
  "expected_documents": [{"id": "doc-uuid"}],
  "expected_evidence": [
    {
      "document_id": "doc-uuid",
      "heading_path": ["费用制度", "报销审批"],
      "element_type": "paragraph",
      "required_text": ["直属负责人", "财务审核", "出纳付款"]
    }
  ],
  "category": "expense_policy"
}
```

## List Datasets

`GET /api/v1/evaluation/datasets`

## Run Evaluation

`POST /api/v1/evaluation/run` — requires `evaluation:run`; evaluates all datasets using the RAG pipeline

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
      "answer_relevancy": 0.4,
      "evidence_recall_at_k": 1.0,
      "evidence_precision_at_k": 0.5,
      "evidence_mrr": 1.0,
      "evidence_text_coverage": 1.0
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
  "evidence_recall_at_5": 0.9,
  "evidence_precision_at_5": 0.6,
  "evidence_mrr": 0.85,
  "evidence_text_coverage": 0.92,
  "total_evaluations": 5
}
```

---

# MCP

## Execute Tool

`POST /api/v1/mcp/` — requires `tool:execute`

Request:
```json
{
  "tool_name": "sql_agent",
  "parameters": {"query": "SELECT 1"}
}
```

## List Tools

`GET /api/v1/mcp/tools` — requires `tool:execute`

`GET /api/v1/mcp/status` — requires `tool:execute`

---

# Infrastructure

## Health Check (no auth)

`GET /health` — 兼容性状态报告，固定返回 HTTP 200，调用方检查响应内 `status`

`GET /health/live` — 进程存活检查，不访问下游依赖

`GET /health/ready` — MySQL、Redis、Milvus、RabbitMQ 全部就绪时返回 200，否则返回 503

Response:
```json
{
  "status": "ok",
  "components": {
    "mysql": {"status": "ok", "latency_ms": 1.2},
    "redis": {"status": "ok", "latency_ms": 0.8},
    "milvus": {"status": "ok", "latency_ms": 3.1},
    "rabbitmq": {"status": "ok", "latency_ms": 5.0}
  }
}
```

## Metrics (Prometheus, no auth)

`GET /metrics`

Exposes:
- `http_requests_total` (counter)
- `http_request_duration_seconds` (histogram)
- `process_*` (Python process metrics)
