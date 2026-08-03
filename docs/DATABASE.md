# Database Design

Database: MySQL 8.4 (`mysql+asyncmy`, `utf8mb4`)

> **Note:** All ID fields use `String(36)` (UUID as string) for cross-database compatibility. All tables use `Base, UUIDMixin, TimestampMixin` from `copilot.infrastructure.database.models.base`.
>
> The Vue frontend rewrite introduces no database schema changes. Locale and the
> short-lived browser authentication state are stored client-side; users, roles,
> documents, chat, evaluation and knowledge-gap records continue to use the tables below.

---

# Identity & Access

## users

System user table

| Field         | Type         | Description                          |
| ------------- | ------------ | ------------------------------------ |
| id            | String(36)   | Primary key, UUID                    |
| username      | VARCHAR(50)  | Unique, indexed                      |
| email         | VARCHAR(100) | Unique, indexed                      |
| password_hash | VARCHAR(255) | bcrypt hash                          |
| credential_version | INT | Incremented on password change; invalidates old JWTs |
| department_id | String(36)   | FK → departments.id                  |
| status        | SMALLINT     | 1=active, 0=disabled (default 1)     |
| created_at    | TIMESTAMP    | Auto-generated                       |
| updated_at    | TIMESTAMP    | Auto-updated                         |

## departments

| Field       | Type         | Description       |
| ----------- | ------------ | ----------------- |
| id          | String(36)   | Primary key, UUID |
| name        | VARCHAR(100) |                   |
| description | TEXT         | Nullable          |

## roles

| Field       | Type         | Description       |
| ----------- | ------------ | ----------------- |
| id          | String(36)   | Primary key, UUID |
| name        | VARCHAR(50)  |                   |
| code        | VARCHAR(50)  | Unique (for example ADMIN, ENGINEER, KNOWLEDGE_MANAGER, FINANCE, HR) |
| description | TEXT         | Nullable          |

## permissions

| Field | Type         | Description       |
| ----- | ------------ | ----------------- |
| id    | String(36)   | Primary key, UUID |
| name  | VARCHAR(100) |                   |
| code  | VARCHAR(100) | Unique capability code (for example document:read, chat:use, rag:query, tool:execute, observability:read) |

## user_roles

Composite primary key table for User-Role many-to-many

| Field   | Type       |
| ------- | ---------- |
| user_id | String(36) |
| role_id | String(36) |

## role_permissions

Composite primary key table for Role-Permission many-to-many

| Field         | Type       |
| ------------- | ---------- |
| role_id       | String(36) |
| permission_id | String(36) |

Administrator access changes replace the target association set in one
request-scoped transaction: `users.department_id` and `users.status` are updated
together with `user_roles`; role-permission changes replace `role_permissions`.
Each HTTP mutation also writes an audit record in the same Unit of Work. The
application service prevents self-disable and self-removal of the `ADMIN` role.

The demo seed separates responsibilities instead of exposing every governance
feature to every user. `FINANCE` and `HR` receive business Q&A/document access;
`KNOWLEDGE_MANAGER` owns document maintenance, the content backlog, and quality
evaluation; `ENGINEER` owns RAG/MCP/Trace/system diagnostics; and `ADMIN` is
treated as an implicit all-capabilities principal. Dedicated
audit access is intentionally not a default role; administrators may compose a
read-only role later if the organization actually needs one.
These are data mappings and require no schema migration.

---

# Documents

## documents

| Field          | Type         | Description                                |
| -------------- | ------------ | ------------------------------------------ |
| id             | String(36)   | Primary key, UUID                          |
| tenant_id      | String(36)   | Nullable                                   |
| title          | VARCHAR(255) |                                            |
| filename       | VARCHAR(255) |                                            |
| object_key     | VARCHAR(500) | MinIO object key                           |
| file_size      | BIGINT       | Default 0                                  |
| file_type      | VARCHAR(50)  |                                            |
| document_hash  | VARCHAR(64)  | SHA-256, default ""                        |
| upload_user_id | String(36)   | FK → users.id                              |
| status         | VARCHAR(50)  | UPLOADING, PROCESSING, READY, FAILED       |
| created_at     | TIMESTAMP    | Auto-generated                             |
| updated_at     | TIMESTAMP    | Auto-updated                               |

## document_acl

| Field         | Type       | Description       |
| ------------- | ---------- | ----------------- |
| id            | String(36) | Primary key, UUID |
| document_id   | String(36) | FK → documents    |
| department_id | String(36) | FK → departments  |
| role_id       | String(36) | FK → roles        |
| user_id       | String(36) | FK → users; direct user grant |

Exactly one of `department_id`, `role_id`, or `user_id` is populated for a
restricted ACL row. Together with the document visibility mode, these rows
support tenant-, department-, role-, user-, and public-document decisions.
The database enforces the one-principal rule and separate
`(document_id, principal_id)` uniqueness for each principal type, avoiding
MySQL's NULL-distinct composite-key behavior.

## document_chunks

| Field       | Type        | Description        |
| ----------- | ----------- | ------------------ |
| id          | String(36)  | Primary key, UUID  |
| document_id | String(36)  | FK → documents     |
| chunk_index | INT         |                    |
| chunk_text  | TEXT        |                    |
| chunk_hash  | VARCHAR(64) | Default ""         |
| chunk_type | VARCHAR(20) | `parent` context container or retrievable `child` |
| parent_chunk_id | String(36) | Nullable self FK → document_chunks.id |
| chunk_strategy | VARCHAR(40) | Chunking strategy provenance |
| chunk_metadata | JSON | Section title and parent/child ordinals |
| created_at  | TIMESTAMP   | Auto-generated     |

---

# Chat

## chat_sessions

| Field      | Type         | Description       |
| ---------- | ------------ | ----------------- |
| id         | String(36)   | Primary key, UUID |
| user_id    | String(36)   | FK → users        |
| title      | VARCHAR(255) | Default ""        |
| summary    | TEXT         | Default ""        |
| created_at | TIMESTAMP    | Auto-generated     |
| updated_at | TIMESTAMP    | Auto-updated       |

## chat_messages

| Field       | Type        | Description                |
| ----------- | ----------- | -------------------------- |
| id          | String(36)  | Primary key, UUID          |
| session_id  | String(36)  | FK → chat_sessions         |
| role        | VARCHAR(20) | user, assistant, system    |
| content     | TEXT        |                            |
| token_count | INT         | Default 0                  |
| feedback | VARCHAR(20) | positive/negative, nullable |
| feedback_reason | VARCHAR(50) | Structured negative reason |
| negative_gap_recorded | BOOLEAN | Idempotency guard for knowledge-gap creation |
| feedback_updated_at | TIMESTAMP | Last rating update |
| created_at  | TIMESTAMP   | Auto-generated             |
| updated_at  | TIMESTAMP   | Auto-updated               |

---

# RAG & Knowledge Gaps

## document_outbox

Transactional Outbox rows are inserted in the same database transaction as a
document change. A dispatcher claims `PENDING` rows with `FOR UPDATE SKIP
LOCKED`, publishes with RabbitMQ confirms, and then advances the dispatch
status.

| Field | Type | Description |
|---|---|---|
| id | String(36) | UUID primary key |
| event_id | String(36) | Unique delivery/deduplication key |
| document_id | String(36) | FK → documents |
| document_version | INT | Monotonic version for stale-event rejection |
| event_type / routing_key | VARCHAR(50) | Canonical event and broker route |
| payload | TEXT | Serialized event payload |
| correlation_id | String(36) | Optional trace correlation |
| status | VARCHAR(20) | PENDING, DISPATCHED, COMPLETED, FAILED |
| attempts / last_attempted_at | INT / TIMESTAMP | Retry state |
| occurred_at | TIMESTAMP | Domain-event ordering time |

Indexes support pending claims and per-document lookup. `event_id` is unique.

## processed_events

Consumer-side idempotency ledger. `event_id` is the primary key; a redelivered
event therefore cannot apply the same database side effect twice. The row also
stores `document_id`, `event_type`, `document_version`, and `processed_at` for
debugging and stale-version analysis.

Schema migration: `d7e9f0a2c4b1_add_outbox_and_processed_events`. Pipeline
constraints and supporting indexes are finalized by
`e8f1a3b7c9d2_add_pipeline_constraints`.
The complete remediation loop is added by
`0b7d3e5f9a21_complete_knowledge_gap_loop`.

## knowledge_gaps

| Field | Type | Description |
| --- | --- | --- |
| id | String(36) | Primary key, UUID |
| tenant_id | String(36) | Tenant boundary used by every queue lookup |
| question / normalized_question | TEXT / VARCHAR(500) | Original display text and deterministic aggregation key |
| gap_type | VARCHAR(50) | no_result, low_relevance, hallucination, user_feedback |
| frequency | INT | Backward-compatible failure occurrence counter |
| question_count / failure_count | INT | Denominator and numerator of the observed failure rate |
| business_weight | FLOAT | Operator-controlled impact weight, 0.1–10 |
| priority_score | FLOAT | question_count × failure_rate × business_weight |
| category | VARCHAR(100) | Targeted evaluation slice |
| assigned_to | String(36) | Knowledge operator responsible for remediation |
| remediation_document_id | String(36) | FK → documents; content added or revised for this gap |
| remediation_document_version | INT | Exact version whose index completion triggers regression |
| remediation_ground_truth | TEXT | Business-approved expected answer |
| verification_requested_by / at | String(36) / TIMESTAMP | Operator and request time |
| evaluation_dataset_id | String(36) | FK → evaluation_datasets; generated verification case |
| baseline_score / latest_score | FLOAT | Category quality before and after remediation |
| baseline_metrics / latest_metrics | JSON | Full Recall/MRR/faithfulness/relevance comparison |
| target_score / min_improvement | FLOAT | Automatic archive gates |
| verification_attempts | INT | Number of targeted evaluation attempts |
| resolution_notes | TEXT | Auditable score/case summary |
| last_evaluation_error / at | TEXT / TIMESTAMP | Last automatic regression outcome |
| status | VARCHAR(50) | OPEN, IN_PROGRESS, WAITING_FOR_INDEX, REEVALUATION_QUEUED, REEVALUATING, REEVALUATION_FAILED, ARCHIVED, RESOLVED |
| resolved_at | TIMESTAMP | Set only by archive/manual resolution |
| created_at / updated_at | TIMESTAMP | Audit timestamps |

Automatic archive requires the composite target and improvement delta, plus
`Recall@K = 1` for the linked remediation document and faithfulness at or above
the target.

## knowledge_gap_occurrences

Each row is one idempotent failure observation contributing to a merged gap.
`(tenant_id, idempotency_key)` is unique.

| Field | Type | Description |
|---|---|---|
| id / gap_id / tenant_id | String(36) | UUID, parent gap and tenant boundary |
| source_type / source_id | VARCHAR / String(36) | Origin such as chat feedback and its message |
| idempotency_key | VARCHAR(160) | Prevents repeated feedback inflation |
| user_id | String(36) | Feedback actor |
| question / answer_snapshot | TEXT | Evidence captured at failure time |
| reason / details | VARCHAR / JSON | Selected failure reason and context |
| created_at / updated_at | TIMESTAMP | Audit timestamps |

---

# Evaluation

## evaluation_datasets

| Field              | Type       | Description       |
| ------------------ | ---------- | ----------------- |
| id                 | String(36) | Primary key, UUID |
| question           | TEXT       |                   |
| ground_truth       | TEXT       |                   |
| expected_documents | JSONB      | Default []        |
| tenant_id          | String(36) | Tenant scope      |
| category           | String(100)| Evaluation slice  |

## evaluation_records

| Field             | Type       | Description            |
| ----------------- | ---------- | ---------------------- |
| id                | String(36) | Primary key, UUID      |
| dataset_id        | String(36) | FK → evaluation_datasets |
| recall_at_k       | FLOAT      | Default 0.0            |
| mrr               | FLOAT      | Default 0.0            |
| faithfulness      | FLOAT      | Default 0.0            |
| context_precision | FLOAT      | Default 0.0            |
| answer_relevancy  | FLOAT      | Default 0.0            |
| completeness      | FLOAT      | Default 0.0            |
| knowledge_gap_id  | String(36) | Optional FK → knowledge_gaps for remediation audit |
| run_phase         | VARCHAR(30)| GENERAL, BASELINE or POST_REMEDIATION |
| created_at        | TIMESTAMP  | Auto-generated         |
| updated_at        | TIMESTAMP  | Auto-updated           |

---

# Audit

## audit_logs

| Field         | Type         | Description       |
| ------------- | ------------ | ----------------- |
| id            | String(36)   | Primary key, UUID |
| user_id       | String(36)   | FK → users        |
| action        | VARCHAR(100) |                   |
| resource_type | VARCHAR(100) |                   |
| resource_id   | String(36)   | Nullable          |
| created_at    | TIMESTAMP    | Auto-generated    |
| updated_at    | TIMESTAMP    | Auto-updated      |

Records: login, upload, delete, permission change, MCP call, evaluation run.

## tool_approvals

Persisted explicit allow/deny verdicts for HIGH-risk tool invocations
(`ToolSpec.risk_level == HIGH`). Absence of a row means `deny`
(deny-by-default): a HIGH-risk tool is never auto-approved. Being an admin does
NOT bypass approval - administrators are approvers, not auto-executors.

| Field       | Type         | Description                                                        |
| ----------- | ------------ | ------------------------------------------------------------------ |
| id          | String(36)   | Primary key, UUID                                                  |
| tool_name   | String(100)  | Tool name                                                          |
| user_id     | String(36)   | User the approval applies to                                       |
| param_hash  | String(64)   | `sha256(json.dumps(parameters, sort_keys=True))[:16]`             |
| verdict     | String(10)   | `allow` or `deny`                                                  |
| approver_id | String(36)   | User who issued the verdict                                         |
| reason      | String(500)  | Nullable justification                                             |
| created_at  | TIMESTAMP    | Auto-generated                                                     |
| updated_at  | TIMESTAMP    | Auto-updated                                                       |

Unique constraint: `(tool_name, user_id, param_hash)` - at most one verdict
governs a given (user, tool, parameter-set) triple. Migration:
`a1f4c7e8b2d0_add_tool_approvals`.

## agent_approval_requests

Durable Web/HITL state for a paused multi-agent graph. `payload` stores the
exact tool, parameters, risk, plan step and `param_hash`; `tool_approvals` is
updated only after the human verdict.

| Field | Type | Description |
|---|---|---|
| id / session_id / requester_id / tenant_id | String | Identity and isolation |
| question | TEXT | Original request |
| payload | JSON | Exact operation awaiting approval |
| status | VARCHAR(20) | pending, approved, rejected, completed, failed |
| approver_id / reason / decided_at | mixed | Human decision audit |
| result_answer / result_message_id | TEXT / String(36) | Resumed workflow result |

## system_settings

Allowlisted non-secret runtime configuration. `key` is the primary key,
`value` is JSON, and `version` provides optimistic concurrency. `updated_by`
and timestamps make every admin update attributable.
