# Enterprise Knowledge Copilot — 企业知识治理智能助手

<p align="center">
  <b>FastAPI · LangGraph · Milvus · Elasticsearch · RabbitMQ</b><br>
  <sub>Enterprise-grade Agentic RAG platform with Clean Architecture & DDD</sub>
</p>

<p align="center">
  <a href="./docs/API.md">📚 API 文档</a> ·
  <a href="./docs/ARCHITECTURE.md">🏗 架构</a> ·
  <a href="./docs/DATABASE.md">🗄 数据模型</a> ·
  <a href="./docs/LANGGRAPH_WORKFLOW.md">🤖 RAG 工作流</a> ·
  <a href="./START.md">🚀 启动指南</a>
</p>

---

## ✨ 项目简介

Enterprise Knowledge Copilot 是一个**企业级知识治理与智能问答平台**，融合：

- **Agentic RAG** — 基于 LangGraph 的智能检索增强生成工作流，支持意图识别、混合检索、文档重排、忠实度校验、知识缺口分析
- **混合检索** — Milvus 向量 + Elasticsearch 全文双路召回，BGE-reranker-large 重排
- **RBAC 鉴权** — JWT + 角色权限，文档级 ACL 细粒度控制
- **异步流水线** — RabbitMQ 驱动文档解析 → 向量化 → 索引链路
- **监控** — Prometheus + LangSmith 全链路可观测

---

## 🏗 技术栈

| 层 | 技术 |
|---|---|
| **语言** | Python 3.12+ |
| **包管理** | [uv](https://github.com/astral-sh/uv) |
| **Web 框架** | FastAPI + Uvicorn |
| **ORM** | SQLAlchemy 2.0 (async) + Alembic |
| **验证** | Pydantic v2 |
| **鉴权** | JWT (python-jose) + bcrypt |
| **缓存** | Redis（会话 / RAG / Embedding） |
| **消息队列** | RabbitMQ (aio-pika) |
| **对象存储** | MinIO |
| **全文搜索** | Elasticsearch 8.x (ik_max_word) |
| **向量数据库** | Milvus 2.4+ |
| **LLM** | GPT-4o (OpenAI) |
| **Embedding** | BAAI/bge-large-zh-v1.5 |
| **Reranker** | BAAI/bge-reranker-large |
| **RAG** | LangChain + LangGraph |
| **监控** | Prometheus + prometheus-fastapi-instrumentator |
| **构建** | Hatchling / Wheel |

---

## 🎯 功能特性

### 🤖 智能问答（Agentic RAG）
- 意图分析 → 闲聊 / 知识 / 歧义判断
- 双路召回：Milvus 语义 + ES 关键词
- BGE-reranker 精排 → Top-K 上下文
- GPT-4o 生成 → 忠实度校验 → 反思重写
- 自动识别知识缺口并归档

### 📄 文档管理
- 支持 PDF / DOCX / PPTX / XLSX / Markdown / 纯文本
- MinIO 对象存储 + 缩略图预览
- RabbitMQ 异步解析流水线
- 文档级 ACL 权限

### 👥 用户与权限
- JWT (access + refresh) 双 token
- RBAC 角色权限矩阵
- 部门 / 岗位维度控制

### 🧪 评测体系
- RAG 质量多维评估 (正确性 / 忠实度 / 相关性)
- LLM-as-Judge 自动评分
- A/B 实验对比

### 🔌 MCP 工具
- 暴露文档搜索、知识缺口等能力为 MCP Tool
- 对接 Claude / Cursor 等 agentic client

---

## 🗂 项目结构（DDD + Clean Architecture）

```
src/copilot/
├── main.py                    # FastAPI 应用入口
├── config.py                  # Pydantic Settings
├── dependencies.py            # 全局 DI
│
├── domain/                    # 领域层（纯 Python，零依赖）
│   ├── auth/                  # User · Role · Permission
│   ├── chat/                  # Session · Message
│   ├── document/              # Document · Chunk · ACL
│   ├── evaluation/            # Dataset · Record
│   └── knowledge_gap/         # KnowledgeGap
│
├── application/               # 应用层（Service + DTO）
│   ├── auth/service.py
│   ├── chat/service.py
│   ├── document/service.py
│   ├── evaluation/service.py
│   ├── knowledge_gap/service.py
│   └── audit/                 # Audit Service
│
├── infrastructure/            # 基础设施层
│   ├── database/              # SQLAlchemy models + connection
│   ├── repositories/          # 仓储实现
│   ├── redis/                 # Redis 客户端
│   ├── rabbitmq/              # 生产者 + 消费者
│   ├── minio/                 # 对象存储
│   ├── elasticsearch/         # 全文检索
│   ├── milvus/                # 向量库
│   ├── langchain/             # LLM / Embedding / Reranker 工厂
│   ├── llamaindex/            # LlamaIndex 查询引擎
│   └── monitoring/            # Prometheus 指标
│
├── interfaces/                # 接口层（APIRouter）
│   ├── auth/router.py
│   ├── users/router.py
│   ├── documents/router.py
│   ├── chat/router.py
│   ├── rag/router.py
│   ├── gaps/router.py
│   ├── evaluation/router.py
│   ├── mcp/router.py
│   └── health/router.py
│
└── rag/                       # RAG 引擎
    ├── state.py               # AgentState
    ├── graph.py               # LangGraph StateGraph
    └── nodes/                 # 11 个图节点
        ├── intent_analysis.py
        ├── chat.py
        ├── clarification.py
        ├── retrieval.py
        ├── document_grading.py
        ├── query_rewrite.py
        ├── answer_generation.py
        ├── faithfulness_check.py
        └── fallback.py
```

### 架构约束

- **领域层** 不依赖任何基础设施
- **应用层** 仅依赖 Repository 接口
- **路由层** 统一在 `interfaces/`，仅处理 HTTP 协议
- **业务逻辑** 全部下沉到 Service / Domain

---

## 🔁 RAG 工作流

```
用户提问
   │
   ▼
┌─────────────────┐
│ Intent Analysis │──── chat ──────→ Chat Node ──────→ END
└─────────────────┘
   │
   ├──── ambiguous ──→ Clarification ─┐
   │                                    │
   ▼                                    ▼
 Retrieval (Hybrid)                 (再次进入意图分析)
   │
   ▼
 Document Grading
   │
   ├── pass ─────→ Answer Generation ──→ Faithfulness Check ──→ END
   │
   └── fail ─────→ Query Rewrite ──→ Retrieval (retry)
```

**混合检索管道**

```
Milvus (BGE 向量)  +  Elasticsearch (ik 分词)
        │                      │
        └────── 合并去重 ──────┘
                    │
                    ▼
           BGE-reranker-large
                    │
                    ▼
              Top-K 上下文 → GPT-4o
```

---

## 🚀 快速开始

> 完整启动流程请参阅 [START.md](./START.md)

### 前置依赖

- Docker Desktop（含 Compose）
- Python 3.12+
- Node.js 18+ / npm
- [uv](https://github.com/astral-sh/uv)

### 启动

```bash
# 1. 克隆项目
git clone git@github.com:jefrrygiggy/copliot.git
cd copliot

# 2. 启动中间件
make infra          # 或: docker compose up -d

# 3. 安装 Python 依赖
uv sync

# 4. 初始化数据库
uv run alembic upgrade head

# 5. 启动 API (开发模式)
uv run uvicorn copilot.main:app --reload --host 0.0.0.0 --port 8000

# 6. 浏览器打开 Swagger
# http://localhost:8000/docs
```

---

## 🔑 环境变量（最小配置）

复制 `.env.example` 为 `.env`，至少填写以下关键项：

| 变量 | 说明 |
|---|---|
| `OPENAI_API_KEY` | OpenAI API Key |
| `JWT_SECRET_KEY` | JWT 签名密钥 |
| `DATABASE_URL` | PostgreSQL DSN |
| `REDIS_URL` | Redis 连接串 |
| `RABBITMQ_URL` | RabbitMQ AMQP 地址 |
| `MINIO_ENDPOINT` | MinIO 服务地址 |
| `ELASTICSEARCH_URL` | ES 服务地址 |
| `MILVUS_URI` | Milvus HTTP 地址 |
| `BGE_MODEL_SERVER` | 自部署 BGE 模型服务地址（见下方说明） |

---

## 📡 BGE 模型服务

项目默认使用本地部署的 **BGE Embedding + Reranker** 服务：

- 协议：OpenAI 兼容（`/v1/embeddings`，`/v1/rerank`）
- 部署：Nginx 反代到自部署 BGE 容器

在 `.env` 中配置：

```
BGE_MODEL_SERVER=http://<server-ip>/bge
```

---

## 📡 API 概览

| 模块 | 前缀 | 说明 |
|---|---|---|
| 认证 | `/api/v1/auth` | 注册 / 登录 / Token 刷新 |
| 用户 | `/api/v1/users` | 用户 CRUD / 角色管理 |
| 文档 | `/api/v1/documents` | 上传 / 列表 / ACL |
| 聊天 | `/api/v1/chat` | 会话 / 消息 / SSE |
| RAG | `/api/v1/rag` | 问答 / 重排 / 评估 |
| 知识缺口 | `/api/v1/gaps` | 知识缺口管理 |
| 评测 | `/api/v1/evaluation` | 数据集 / 评估任务 |
| MCP | `/api/v1/mcp` | MCP 工具暴露 |
| 健康 | `/health` | 健康检查 |

详细 API 文档：[docs/API.md](./docs/api.md)

---

## 🧪 测试

```bash
# 单元测试
uv run pytest tests/unit -v

# 集成测试
uv run pytest tests/integration -v

# 覆盖率
uv run pytest --cov=src/copilot --cov-report=html
```

测试结构：

- `tests/unit/` — 仓储层 mock 测试
- `tests/integration/` — FastAPI TestClient + 测试数据库
- `tests/security/` — 鉴权 / ACL 测试

---

## 🛠 开发工具链

| 工具 | 用途 |
|---|---|
| `ruff` | Lint + Format（`uv run ruff check .` / `uv run ruff format .`） |
| `mypy` | 静态类型检查（`uv run mypy src/copilot`） |
| `pytest` | 测试框架（asyncio mode） |
| `alembic` | 数据库迁移 |

---

## 📋 路线图

- [x] Phase 0 · 项目脚手架 + Docker 基础设施
- [x] Phase 1 · JWT 鉴权 + RBAC + 用户管理
- [x] Phase 2 · 文档上传 + MinIO + RabbitMQ 异步流水线
- [x] Phase 3 · 聊天会话 + 消息 + SSE 流式
- [x] Phase 4 · LangGraph RAG 引擎 + 混合检索 + 知识缺口
- [x] Phase 5 · RAG 质量评估 + LLM-as-Judge
- [x] Phase 6 · MCP + Prometheus + 中间件
- [ ] Phase 7 · 前端管理后台（Vite + React）

---

## 📄 License

[MIT](./LICENSE)

---

<p align="sub">Built with · FastAPI · LangGraph · DDD</p>
