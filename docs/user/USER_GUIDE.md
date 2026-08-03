# Enterprise Knowledge Copilot — 用户手册

> 版本：v1.0 | 更新日期：2026-07-01
>
> 注意：本文是早期 UI 操作手册，部分端口和 Elasticsearch 描述已过时。当前启动、知识库演示与架构请以 [START.md](../../START.md)、[DEMO_KNOWLEDGE_BASE.md](../DEMO_KNOWLEDGE_BASE.md) 和 [INTERVIEW_GUIDE.md](../INTERVIEW_GUIDE.md) 为准；当前词法检索为 PostgreSQL chunks + `rank_bm25` + `jieba`，不需要 Elasticsearch/Kibana。

---

## 目录

1. [产品概述](#1-产品概述)
2. [快速开始](#2-快速开始)
3. [登录与认证](#3-登录与认证)
4. [Dashboard 仪表盘](#4-dashboard-仪表盘)
5. [Chat 智能对话](#5-chat-智能对话)
6. [文档管理](#6-文档管理)
7. [Knowledge Gap 知识缺口](#7-knowledge-gap-知识缺口)
8. [RAG 质量评估](#8-rag-质量评估)
9. [MCP 工具平台](#9-mcp-工具平台)
10. [RAG Debug 调试](#10-rag-debug-调试)
11. [设置](#11-设置)
12. [常见问题 FAQ](#12-常见问题-faq)

---

## 1. 产品概述

**Enterprise Knowledge Copilot** 是一套企业级知识治理与智能问答平台。基于 RAG（检索增强生成）技术，将企业内部文档（制度手册、操作指南、FAQ 等）转化为可交互、可溯源、可控权限的智能知识助手。

### 核心能力

| 能力 | 描述 |
|------|------|
| **混合检索** | Milvus 向量检索 + Elasticsearch 全文检索，Rerank 精排 |
| **多轮对话** | 基于 LangGraph / LlamaIndex 的 Agentic RAG 工作流 |
| **权限隔离** | ACL 基于部门/角色的文档访问控制 |
| **知识缺口发现** | 自动识别检索不到或回答不佳的知识点 |
| **质量评估** | LLM-as-Judge 驱动的 RAG 质量持续监控 |
| **工具调用** | MCP 协议支持 Agent 调用内部工具 |
| **可观测性** | 请求 Trace、Prometheus 监控、告警 |

### 技术架构图

```
┌──────────────┐     ┌──────────────┐     ┌──────────────────┐
│   Frontend   │────▶│   FastAPI    │────▶│   RAG Engine     │
│ Vue3+TypeScript│    │   Backend    │     │ LangGraph/LlamaIndex│
└──────────────┘     └──────┬───────┘     └────────┬─────────┘
                            │                       │
                     ┌──────▼───────┐        ┌──────▼───────┐
                   ┌─│  PostgreSQL  │        │   Milvus     │ ┐
                   │ │    Redis     │        │Elasticsearch │ │
                   │ │   RabbitMQ   │        └──────────────┘ │
                   │ │    MinIO     │                         │
                   │ └─────────────┘                         │
                   └─────────────────────────────────────────┘
```

---

## 2. 快速开始

### 2.1 环境要求

| 组件 | 最低版本 |
|------|---------|
| Docker Desktop | 4.x |
| Python | 3.12+ |
| Node.js | 18+ |
| 内存 | ≥ 8 GB（推荐 16 GB） |

### 2.2 启动项目

需要同时运行 3 个服务：

#### 终端 1 — 启动中间件（首次约 1-2 分钟）

```bash
# Windows
.\scripts\start-middleware.ps1 up
.\scripts\start-middleware.ps1 health

# 中间件端口
# PostgreSQL: 25432  Redis: 26379  RabbitMQ: 25672/25673
# MinIO: 29000/29001  Elasticsearch: 29200  Milvus: 29530/29091
```

#### 终端 2 — 配置并启动后端

**第一步：配置 LLM API Key**

编辑项目根目录的 `.env` 文件：

```ini
# DeepSeek（推荐，中文效果好）
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-你的DeepSeek_Key
OPENAI_BASE_URL=https://api.deepseek.com
OPENAI_MODEL=deepseek-chat

# 或 OpenAI 官方
# OPENAI_API_KEY=sk-你的OpenAI_Key
# OPENAI_BASE_URL=https://api.openai.com/v1
# OPENAI_MODEL=gpt-4o
```

> ⚠️ API Key 无效会导致 Chat 功能返回 "Empty Response"。

**第二步：数据库迁移 + 启动**

```bash
# 首次需运行迁移
uv run alembic upgrade head

# 启动 FastAPI（端口 3000）
uv run uvicorn copilot.main:app --host 0.0.0.0 --port 3000
```

#### 终端 3 — 启动前端

```bash
cd frontend
npm run dev
# 运行在 http://localhost:5173
```

### 2.3 首次登录

打开浏览器访问 **http://localhost:5173**

| 字段 | 默认值 |
|------|--------|
| 用户名 | `admin_demo` |
| 密码 | `Demo@2026!` |

> 该账户由 `uv run python scripts/seed_demo.py --prune-legacy-demo` 创建，仅用于本地演示。

---

## 3. 登录与认证

### 3.1 注册

当前前端只提供登录入口；注册新账号请调用 API：

```
POST /api/v1/auth/register
{
  "username": "your_name",
  "email": "your@email.com",
  "password": "your_password"
}
```

### 3.2 登录

```
POST /api/v1/auth/login
{
  "username": "admin_demo",
  "password": "Demo@2026!"
}
```

登录成功后返回：
- `access_token`：JWT 访问令牌（2 小时有效）
- `refresh_token`：刷新令牌（7 天有效）

### 3.3 Token 自动续期

前端 axios 拦截器在收到 401 时自动使用 `refresh_token` 刷新 `access_token`，用户无需手动重新登录。

### 3.4 退出登录

点击顶部导航右侧的退出图标。Token 立即失效。

---

## 4. Dashboard 仪表盘

登录后进入 Dashboard，展示系统核心指标：

| 指标 | 含义 |
|------|------|
| **Chat Sessions** | 历史会话总数 |
| **Documents** | 已索引文档总数 |
| **Knowledge Gaps** | 待解决知识缺口 |
| **Avg Faithfulness** | RAG 回答忠实度均值 |

点击各指标卡片可跳转至对应页面。

---

## 5. Chat 智能对话

### 5.1 创建会话

1. 点击左侧 **"+ New Chat"** 创建新会话
2. 会话自动分配到当前登录用户

### 5.2 发送问题

1. 在底部输入框输入问题
2. 按 **Enter** 发送（Shift+Enter 换行）
3. 系统自动展示 "Thinking" 思维链

### 5.3 回答结构

```
┌─────────────────────────────────────────┐
│ ◉ Analyzing intent              120ms   │
│ ◉ Searching knowledge base      350ms   │
│ ◉ Generating answer             1.2s    │
├─────────────────────────────────────────┤
│ 根据《员工手册》第 3 章，年假申请需提前...   │
│                                         │
│ [1] 员工手册.pdf 95%  [2] 考勤制度.pdf 88%│
└─────────────────────────────────────────┘
```

- **思维链**：展示意图分析 → 检索 → 生成各阶段
- **引用来源**：每个来源带相关性分数和文档名
- **流式输出**：token-by-token 实时渲染

### 5.4 停止生成

点击输入框右上角 **■ Stop** 即可中断生成。

### 5.5 切换会话

左侧栏显示所有历史会话，点击切换上下文。

### 5.6 使用技巧

- **明确提问**："年假申请流程是什么？" 比 "年假" 效果更好
- **多轮追问**：支持基于上下文的追问，如 "那试用期员工呢？"
- **查看来源**：点击引用编号可跳转到原文档

---

## 6. 文档管理

### 6.1 上传文档

1. 导航至 **Documents** 页面
2. 点击 **"Upload Document"** 按钮
3. 选择文件（支持 PDF、DOCX、TXT、MD）
4. 等待索引完成

### 6.2 支持的文件格式

| 格式 | 扩展名 | 说明 |
|------|--------|------|
| PDF | `.pdf` | 需为文本型 PDF（非扫描件） |
| Word | `.docx` | Office Open XML 格式 |
| 纯文本 | `.txt` | UTF-8 编码 |
| Markdown | `.md` | 保留标题结构 |

### 6.3 索引流程

上传后异步处理：
```
上传 → 解析（Parse）→ 切分（Chunk）→ Embedding → 索引（Milvus + ES）
```

状态变化：`uploaded → parsing → parsed → embedding → embedded → indexing → indexed`

### 6.4 设置文档权限（ACL）

点击文档行 **"ACL"** 按钮可设置：
- **部门可见**：指定可访问的部门
- **角色可见**：指定可访问的角色
- **公开**：所有内部用户可见

> 无权限的用户在检索时无法看到该文档。

### 6.5 管理用户和角色权限（管理员）

管理员登录后，左侧会出现 **系统管理 → 权限管理**：

- 在“用户授权”中配置用户的部门、一个或多个角色以及账户启停状态。
- 在“角色权限”中维护每个角色拥有的权限集合。
- 系统禁止管理员停用自己或移除自己的 `ADMIN` 角色，避免误操作锁死后台。
- 所有授权变更均由后端再次校验管理员身份，并记录审计日志。

### 6.6 删除文档

点击 **"Delete"** 移除文档及其向量索引。

### 6.7 通过 API 上传

```bash
curl -X POST http://localhost:8000/api/v1/documents/upload \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@/path/to/document.pdf"
```

---

## 7. Knowledge Gap 知识缺口

### 7.1 什么是知识缺口？

知识缺口是系统自动检测到的"用户频繁问但回答不好/无结果"的问题领域。帮助运营团队持续补充知识库。

### 7.2 优先级评分

```text
priority_score = question_count × failure_rate × business_weight
```

页面顶部自动展示当前租户得分最高的 Top N。`business_weight` 由知识运营在
分级时设置，适合区分财务结算、合规等核心业务与普通内部问答。

### 7.3 Gap 状态流转

```
OPEN → IN_PROGRESS → VERIFYING → ARCHIVED
                         └─ quality gate failed → IN_PROGRESS
```

- **OPEN**：待处理
- **IN_PROGRESS**：已经分级并开始补充知识
- **VERIFYING**：正在运行当前租户/类目的定向评测
- **ARCHIVED**：最新质量达到目标且较基线有足够提升，由系统自动归档

### 7.4 查看与处理

1. 进入 **内容待办** 页面，从 Top N 队列选择一个问题。
2. 点击“治理并验证”，设置业务权重、评测类目、目标质量和最小提升幅度。
3. 选择已完成索引的补充文档，并录入业务确认的标准答案。
4. 系统创建 Golden Case、重跑该类目并记录基线与最新综合分。
5. 两项质量门禁都通过时自动归档；否则任务继续保留，不允许伪完成。

---

## 8. RAG 质量评估

### 8.1 评估维度

| 指标 | 定义 | 目标值 |
|------|------|--------|
| **Faithfulness** | 回答与文档内容的一致性 | ≥ 0.85 |
| **Answer Relevancy** | 回答与问题的相关度 | ≥ 0.85 |
| **Context Precision** | 检索结果中有效文档占比 | ≥ 0.80 |
| **Recall@5** | 前 5 个检索结果包含有效文档的概率 | ≥ 0.85 |
| **MRR** | 第一个有效结果的平均倒数排名 | ≥ 0.75 |

### 8.2 创建评估数据集

进入 **Evaluation** 页面 → **"New Dataset"**：

```json
{
  "name": "HR Policy QA",
  "description": "人力资源政策测试集"
}
```

### 8.3 添加测试用例

```json
{
  "question": "年假申请需要提前多久？",
  "ground_truth": "根据《员工手册》第 3 章...",
  "expected_documents": ["doc-001", "doc-002"]
```

或通过 API 批量导入（JSONL 格式）。

### 8.4 运行评估

1. 选择数据集
2. 点击 **"Run Evaluation"**
3. 系统逐条调用 RAG Engine，用 LLM-as-Judge 打分
4. 完成后展示 Dashboard 趋势

### 8.5 评估报告

Dashboard 展示：
- 各指标雷达图
- 按时间的变化趋势
- 低于阈值的个案列表

---

## 9. MCP 工具平台

### 9.1 可用工具

| 工具 | 描述 | 风险等级 |
|------|------|---------|
| `search_documents` | 语义检索文档 | 低 |
| `get_document_detail` | 获取文档详情 | 低 |
| `create_knowledge_gap` | 创建知识缺口 | 中 |
| `run_rag_evaluation` | 运行 RAG 评估 | 中 |
| `get_ingestion_status` | 查询文档索引状态 | 低 |

### 9.2 工具列表 API

```bash
GET /api/v1/mcp/tools
Authorization: Bearer $TOKEN
```

### 9.3 执行工具

```bash
POST /api/v1/mcp/
Authorization: Bearer $TOKEN
{
  "name": "search_documents",
  "arguments": {"query": "年假制度", "top_k": 5}
}
```

### 9.4 高风险工具审批

`risk_level=high` 的工具（如 `run_rag_evaluation`）需管理员审批：
1. 用户发起执行请求
2. 管理员在 **Approvals** 页面审批
3. 审批通过后自动执行

---

## 10. RAG Debug 调试

### 10.1 查看 Trace

进入 **RAG Debug** 页面，展示最近请求的 Trace：

| 阶段 | 描述 |
|------|------|
| **Intent Analysis** | 意图识别结果 |
| **Retrieval** | Milvus + ES 检索结果 |
| **Rerank** | 重排序分数 |
| **Generation** | LLM 输入输出 |

### 10.2 Trace 详情

点击 Trace 展开：
- 每阶段耗时
- 检索到的文档块（含分数）
- 最终 Prompt
- LLM 原始回复

### 10.3 用途

- 排查 "答非所问"：看 Retrieval 阶段
- 排查 "幻觉生成"：看 Generation 阶段输入输出
- 排查 "检索不到"：对比 Query 和文档 Embedding

---

## 11. 设置

### 11.1 修改密码

进入 **Settings** → 输入当前密码 → 输入新密码

### 11.2 系统配置

| 配置项 | 说明 |
|--------|------|
| RAG Engine | 切换 `langgraph` / `llamaindex` |
| Streaming | 启用/禁用流式输出 |
| Theme | 深色（默认）/浅色 |

### 11.3 用户管理（管理员）

管理员在 **Settings → Users** 可：
- 创建/禁用用户
- 分配角色（admin / manager / viewer）
- 设置部门

---

## 12. 常见问题 FAQ

### Q: 回答返回 "Empty Response" 或 "服务暂时不可用"？

1. **检查 API Key**：确认 `.env` 中 `OPENAI_API_KEY` 有效且未过期
2. **检查 API 连通性**：
   ```bash
   curl https://api.deepseek.com/v1/models \
     -H "Authorization: Bearer $OPENAI_API_KEY"
   ```
3. **检查后端日志**：`uvicorn` 输出会显示具体错误信息
4. **更换模型**：尝试 `deepseek-chat` 或 `gpt-4o-mini`

### Q: 回答完全错误/答非所问？

1. 检查文档已上传且状态为 `indexed`
2. 使用 RAG Debug 查看检索结果是否命中
3. 若检索结果正确但回答错误 → 查看 "Faithfulness" 指标
4. 在 Evaluation 页面创建评估集，验证质量

### Q: 上传的文档索引进度卡住？

1. 检查 RabbitMQ 队列是否有 `\cline堆积
2. 查看容器日志：`docker compose -f docker-compose.middleware.yml logs rabbitmq`
3. 确认 Elasticsearch / Milvus 服务健康

### Q: 服务启动后页面白屏？

1. 检查前端是否正常运行在 http://localhost:5173
2. 检查后端是否运行在 http://localhost:8000
3. 清除浏览器缓存和 localStorage
4. 检查控制台（F12）是否有 JS 错误

### Q: 登录后立即 401？

1. 检查后端日志是否有 Token 解析错误
2. 确认 `.env` 中 `JWT_SECRET_KEY` 前后一致
3. 清除 localStorage 重新登录

### Q: 修改密码后还能用旧 token 吗？

修改密码后所有旧 token 立即失效（通过 refresh token family 机制），需重新登录。

---

## 附录

### A. API 端点速览

| 方法 | 路径 | 描述 |
|------|------|------|
| POST | `/api/v1/auth/register` | 注册 |
| POST | `/api/v1/auth/login` | 登录 |
| POST | `/api/v1/auth/refresh` | 刷新 token |
| GET | `/api/v1/users/me` | 当前用户信息 |
| GET | `/api/v1/chat/sessions` | 列出会话 |
| POST | `/api/v1/chat/sessions` | 创建会话 |
| GET | `/api/v1/chat/sessions/{id}/messages` | 获取消息 |
| POST | `/api/v1/chat/chat/stream` | 发送流式消息 |
| GET | `/api/v1/documents` | 列出文档 |
| POST | `/api/v1/documents/upload` | 上传文档 |
| GET | `/api/v1/gaps` | 列出知识缺口 |
| GET | `/api/v1/evaluation/datasets` | 列出评估集 |
| POST | `/api/v1/evaluation/datasets/{id}/run` | 运行评估 |
| GET | `/api/v1/mcp/tools` | 列出 MCP 工具 |
| POST | `/api/v1/mcp/` | 执行 MCP 工具 |
| GET | `/health` | 健康检查 |

### B. 监控地址

| 服务 | URL |
|------|-----|
| MinIO Console | http://localhost:29001 (minioadmin / minioadmin) |
| RabbitMQ Management | http://localhost:25673 (copilot / copilot) |
| Kibana | http://localhost:25601 |
| Milvus HTTP | http://localhost:29091/healthz |
| Prometheus Metrics | http://localhost:8000/metrics |

### C. 联系方式

| 角色 | 渠道 |
|------|------|
| 平台问题 | GitHub Issues |
| 安全漏洞 | security@company.com |
| 功能建议 | GitHub Discussions |
