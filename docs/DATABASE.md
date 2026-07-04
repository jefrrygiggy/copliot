# Database Design

Database: PostgreSQL

> **Note:** All ID fields use `String(36)` (UUID as string) for cross-database compatibility. All tables use `Base, UUIDMixin, TimestampMixin` from `copilot.infrastructure.database.models.base`.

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
| code        | VARCHAR(50)  | Unique (ADMIN, KNOWLEDGE_MANAGER, EMPLOYEE) |
| description | TEXT         | Nullable          |

## permissions

| Field | Type         | Description       |
| ----- | ------------ | ----------------- |
| id    | String(36)   | Primary key, UUID |
| name  | VARCHAR(100) |                   |
| code  | VARCHAR(100) | Unique (document:upload, document:delete, gap:view, user:manage) |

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

## document_chunks

| Field       | Type        | Description        |
| ----------- | ----------- | ------------------ |
| id          | String(36)  | Primary key, UUID  |
| document_id | String(36)  | FK → documents     |
| chunk_index | INT         |                    |
| chunk_text  | TEXT        |                    |
| chunk_hash  | VARCHAR(64) | Default ""         |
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
| created_at  | TIMESTAMP   | Auto-generated             |
| updated_at  | TIMESTAMP   | Auto-updated               |

---

# RAG & Knowledge Gaps

## knowledge_gaps

| Field      | Type        | Description                                      |
| ---------- | ----------- | ------------------------------------------------ |
| id         | String(36)  | Primary key, UUID                                |
| tenant_id  | String(36)  | Nullable                                         |
| question   | TEXT        |                                                  |
| gap_type   | VARCHAR(50) | no_result, low_relevance, hallucination          |
| frequency  | INT         | Default 1; same question + type auto-increments  |
| status     | VARCHAR(50) | OPEN, PROCESSING, RESOLVED (default OPEN)        |
| created_at | TIMESTAMP   | Auto-generated                                   |
| updated_at | TIMESTAMP   | Auto-updated                                     |

---

# Evaluation

## evaluation_datasets

| Field              | Type       | Description       |
| ------------------ | ---------- | ----------------- |
| id                 | String(36) | Primary key, UUID |
| question           | TEXT       |                   |
| ground_truth       | TEXT       |                   |
| expected_documents | JSONB      | Default []        |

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
