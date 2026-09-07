# Enterprise Knowledge Copilot — 企业知识治理智能助手

<p align="center">
  <b>FastAPI · LangGraph · Milvus · MySQL BM25 · RabbitMQ</b><br>
  <sub>Enterprise-grade Supervisor Multi-Agent RAG & Knowledge Governance Platform</sub>
</p>

<p align="center">
  <a href="./docs/API.md">📚 API 文档</a> ·
  <a href="./docs/ARCHITECTURE.md">🏗 架构</a> ·
  <a href="./docs/DATABASE.md">🗄 数据模型</a> ·
  <a href="./docs/LANGGRAPH_WORKFLOW.md">🤖 RAG 工作流</a> ·
  <a href="./docs/INTERVIEW_GUIDE.md">🎯 面试与演示指南</a> ·
  <a href="./docs/interview_10h/README.md">⏱️ 10 小时面试冲刺</a> ·
  <a href="./START.md">🚀 启动指南</a>
</p>

---

## ✨ 项目简介

Enterprise Knowledge Copilot 是一个**企业级知识治理与智能问答平台**，融合：

- **Supervisor Multi-Agent 编排** — 简单问答直达 RAG 快路径，复杂任务由
  Supervisor 拆解为 1–5 个步骤，按依赖并行调度 Research、Ops、Quality、Reviewer
- **可恢复自纠错 RAG** — Research Agent 复用 LangGraph RAG 子图，通过文档评分、
  查询改写、答案规则验证和忠实度检查约束回答，Redis Checkpoint 支持恢复
- **3 档确定性检索策略** — RAG 子图根据意图、复杂度、关键词和延迟预算，
  零额外 LLM 调用控制 Multi-Query、TopK、缓存和验证深度
- **混合检索** — Milvus Dense + MySQL 语料上的进程内中文 BM25 双路召回，
  RRF 消除异构分数不可比问题，单路故障降级及 Reranker 失败时保留融合顺序
- **三阶段零信任 ACL** — 可见集计算、双存储预过滤、Rerank 后复核，并将
  tenant、权限指纹、语料版本和策略绑定到缓存键
- **可靠异步流水线** — MySQL Transactional Outbox + RabbitMQ 驱动
  解析 → 向量化 → 索引，使用 SKIP LOCKED、Publisher Confirm、版本与消费幂等
- **知识治理闭环** — 幂等记录点踩原因与失败快照，归一化合并相似问题；
  补全文档索引完成后自动回归原问题，质量达标后自动归档
- **流式问答** — Token 级 SSE 输出，客户端断连时取消后端生成任务
- **监控** — Prometheus + LangSmith 全链路可观测

---

## 🏗 技术栈

| 层 | 技术 |
|---|---|
| **语言** | Python 3.12+ |
| **包管理** | [uv](https://github.com/astral-sh/uv) |
| **Web 框架** | FastAPI + Uvicorn |
| **ORM** | SQLAlchemy 2.0 (async) + Alembic |
| **数据库** | MySQL 8.4 + asyncmy |
| **验证** | Pydantic v2 |
| **鉴权** | JWT (python-jose) + bcrypt |
| **缓存** | Redis（会话 / RAG / Embedding） |
| **消息队列** | RabbitMQ (aio-pika) |
| **对象存储** | MinIO |
| **词法检索** | rank_bm25 + jieba（语料来自 MySQL `document_chunks`） |
| **向量数据库** | Milvus 2.4+ |
| **LLM** | 工厂化配置，支持 OpenAI / Anthropic 兼容协议 |
| **Embedding** | 当前：阿里云百炼 DashScope `text-embedding-v4`；可选远程/本地 BGE |
| **Reranker** | 当前：阿里云百炼 DashScope `qwen3-rerank`；可选远程/本地 BGE |
| **RAG** | LangChain + LangGraph |
| **前端** | Vue 3 + TypeScript + Pinia + Vite |
| **监控** | Prometheus + prometheus-fastapi-instrumentator |
| **构建** | Hatchling / Wheel |

---

## 🎯 功能特性

### 🤖 Supervisor Multi-Agent 问答
- 能力路由 → RAG 快路径 / Ops / Quality / Supervisor
- Supervisor 动态拆解任务，通过 LangGraph `Send` 并行调度无依赖专家步骤
- Research Agent 内部执行自纠错 RAG，Reviewer 负责事实一致性与引用覆盖校验
- 双路召回：Milvus 语义 + 进程内 BM25 关键词
- 百炼 `qwen3-rerank` 远程精排 → Top-K 上下文
- 可配置 LLM 生成 → 规则验证 → 忠实度校验 → 安全兜底

### 🔄 知识治理闭环
- 点踩选择失败原因，保留原问题、回答快照和操作人证据
- 租户内幂等去重并保守合并相似问题，按频次、失败率和业务权重排序
- 绑定修复文档版本，索引完成后由 Outbox 自动触发原问题回归
- 对比修复前后 Recall、MRR、忠实度等指标，通过门禁后自动归档

### 📄 文档管理
- 支持 PDF / DOCX / Markdown / 纯文本，并按类型执行独立清洗
- MinIO 对象存储 + 缩略图预览
- RabbitMQ 异步解析流水线
- 租户 / 部门 / 角色 / 用户 / 文档可见性五维 ACL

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
├── multi_agent/               # Supervisor + 专家 Agent 编排
│   ├── engine.py             # 快路径 / Multi-Agent 入口
│   ├── supervisor.py         # 规划、并行派发与结果综合
│   └── experts/              # Research / Ops / Quality / Reviewer
│
├── workers/                   # Consumer Worker + Outbox Dispatcher
│
└── rag/                       # RAG 引擎
    ├── state.py               # AgentState
    ├── graph.py               # LangGraph StateGraph
    └── nodes/                 # 多节点自纠错问答子图
        ├── intent_analysis.py
        ├── chat.py
        ├── clarification.py
        ├── retrieval.py
        ├── document_grading.py
        ├── query_rewrite.py
        ├── answer_generation.py
        ├── answer_verification.py
        ├── faithfulness_check.py
        └── fallback.py
```

### 架构约束

- **领域层** 不依赖任何基础设施
- **应用层** 仅依赖 Repository 接口
- **路由层** 统一在 `interfaces/`，仅处理 HTTP 协议
- **业务逻辑** 全部下沉到 Service / Domain

---

## 🔁 Supervisor Multi-Agent 与 RAG 工作流

```
用户请求 → Capability Router
              ├─ 单一知识问答 → RAG 快路径
              ├─ 单一操作     → Ops Agent
              ├─ 单一统计分析 → Quality Agent
              └─ 复杂任务     → Supervisor
                                   ├─ 生成 1–5 步依赖计划
                                   ├─ 并行派发 Research / Ops / Quality / Reviewer
                                   ├─ 高风险工具暂停并等待人工审批
                                   └─ 综合各 Agent 结果并流式输出
```

**Research Agent 内部自纠错 RAG 子图**

```
Intent Analysis → Retrieval → Document Grading
                                      ├─ 通过 → Answer Generation
                                      │          → Rule Verification
                                      │          → Faithfulness Check → END
                                      ├─ 不足 → Query Rewrite → Retrieval
                                      └─ 耗尽 → Safe Fallback → END
```

**混合检索管道**

```
Milvus (BGE 向量)  +  MySQL chunks → rank_bm25 + jieba
        │                      │
        └────── RRF 融合 ──────┘
                    │
                    ▼
 Configured Reranker → failure preserves RRF order
                    │
                    ▼
          Chunk 去重/文档限额 → ACL Context Guard
                    │
                    ▼
              Top-K 上下文 → 可配置 LLM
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
make up             # 或: docker compose up -d mysql redis rabbitmq minio milvus-standalone

# 3. 安装后端与前端依赖
uv sync
cd frontend && npm install && cd ..

# 4. 初始化数据库
uv run alembic upgrade head

# 5. 启动 API (开发模式)
uv run uvicorn copilot.main:app --reload --host 0.0.0.0 --port 8000

# 6. 启动可靠异步管线
make worker-up      # Compose 同时启动 Consumer Worker 与 Outbox Dispatcher

# 7. 启动 Vue 前端（新终端）
make frontend

# 8. 浏览器打开
# http://localhost:8000/docs
# http://localhost:5173
```

### 一键准备面试演示数据

```bash
# 完整写入 MySQL、MinIO 和 Milvus；脚本可重复执行
uv run python scripts/seed_demo.py --prune-legacy-demo

# API 启动后验证登录、ACL、看板和知识缺口
uv run python scripts/demo_smoke.py

# 额外执行两条真实混合检索 + LLM 问答
uv run python scripts/demo_smoke.py --rag

# 执行 15 条真实事实、引用来源和 ACL 防泄漏测试
uv run python scripts/demo_rag_matrix.py
```

演示账号为 `admin_demo`、`engineer_demo`、`knowledge_demo`、`finance_demo`，
默认密码均为 `Demo@2026!`。种子包含 14 篇文档、40 个索引分块和 35 条黄金问答。
详细讲解顺序、预设问题和面试追问见
[知识库演示手册](./docs/DEMO_KNOWLEDGE_BASE.md)与
[面试与演示指南](./docs/INTERVIEW_GUIDE.md)。

---

## 🔑 环境变量（最小配置）

复制 `.env.example` 为 `.env`，至少填写以下关键项：

| 变量 | 说明 |
|---|---|
| `OPENAI_API_KEY` | OpenAI API Key |
| `JWT_SECRET_KEY` | JWT 签名密钥 |
| `DATABASE_URL` | MySQL asyncmy DSN |
| `REDIS_URL` | Redis 连接串 |
| `RABBITMQ_URL` | RabbitMQ AMQP 地址 |
| `MINIO_ENDPOINT` | MinIO 服务地址 |
| `MILVUS_URI` | Milvus HTTP 地址 |
| `DASHSCOPE_API_KEY` | 阿里云百炼 API Key；当前 Embedding 与 Rerank 共用 |
| `EMBEDDING_PROVIDER` / `RERANK_PROVIDER` | 当前均为 `dashscope`；也支持切换为 `bge` |
| `RAG_ENGINE` | `multi_agent` 启用 Supervisor 分层编排；`langgraph` 仅使用 RAG 子图 |

---

## 📡 远程模型服务（当前基线）

项目当前运行和量化测评均调用**阿里云百炼（DashScope）**：Embedding 使用
`text-embedding-v4`（1024 维），Reranker 使用 `qwen3-rerank`。前者走 DashScope
OpenAI 兼容 Embedding 接口，后者走百炼原生文本排序接口，后端进程不加载这两个模型。

在 `.env` 中配置当前基线：

```ini
EMBEDDING_PROVIDER=dashscope
RERANK_PROVIDER=dashscope
DASHSCOPE_API_KEY=<your-api-key>
DASHSCOPE_EMBEDDING_MODEL=text-embedding-v4
DASHSCOPE_EMBEDDING_DIMENSIONS=1024
DASHSCOPE_RERANK_MODEL=qwen3-rerank
```

代码也支持 `bge` Provider：配置 `EMBEDDING_SERVICE_URL` / `RERANK_SERVICE_URL`
时调用自托管远程 BGE 的 `/embed` / `/rerank`；URL 留空时才在后端本地加载 BGE。
这属于可选部署方式，不是当前测评结果的模型来源。切换 Embedding Provider 后必须清理
`embedding:*` 缓存并全量重建 Milvus 向量，禁止混用不同模型的向量空间。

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
| 健康 | `/health`、`/health/live`、`/health/ready` | 状态、存活与就绪检查 |

详细 API 文档：[docs/API.md](./docs/API.md)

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
- [x] Phase 7 · 前端管理后台（Vue 3 + TypeScript + Vite，中英文切换）
- [x] Phase 8 · Supervisor Multi-Agent + Human-in-the-loop 高风险审批
- [x] Phase 9 · 反馈 → 补全 → 自动回归 → 归档的知识治理闭环

---

<p align="sub">Built with · FastAPI · LangGraph Supervisor · Milvus · Vue 3 · DDD</p>
