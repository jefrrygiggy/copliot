# 企业级 RAG 知识治理 Copilot — 项目介绍文档集

> 本目录是基于**逐文件代码核对**生成的项目介绍文档（生成于 2026-09-04，对应 git `4695a0b`）。
> 所有数字、常量、状态机均标注了代码出处（`文件:行号`）或实测产物路径，可直接用于面试与对外介绍。

---

## 一、项目定位

**企业内部知识治理与问答平台**：以"权限感知的混合检索 + LangGraph 可信 RAG + Supervisor Multi-Agent"为核心，为员工提供**带来源引用、可拒答、可治理**的企业知识问答；并打通"文档入库 → 知识缺口发现 → 修复 → 回归验证"的治理闭环。

一句话概括三层价值：

1. **可信问答**：答案必须来自检索证据并带 `[N]` 引用；知识库不覆盖时明确拒答，不编造。
2. **权限隔离**：租户 / 部门 / 角色 / 用户 / 文档五维 ACL 贯穿检索、重排、生成的全链路，异常默认拒绝。
3. **持续治理**：点踩与"答非所问"反馈自动沉淀为知识缺口，按 频次 × 失败率 × 业务权重 排序，文档修复后自动回归原问题，质量达标自动归档。

## 二、核心技术栈

| 层 | 技术 | 说明 |
|---|---|---|
| 语言/包管理 | Python 3.12+ / uv | mypy strict、ruff、覆盖率 fail_under=80 |
| Web 框架 | FastAPI + Uvicorn | 10 个业务 Router，SSE 流式 |
| RAG 框架 | LangGraph + LangChain + LlamaIndex | 自纠错 RAG 图 + 多智能体图，Redis 持久 checkpoint |
| 数据库 | MySQL 8.4 + SQLAlchemy 2.0 + Alembic | 21 张表，UUID/Timestamp Mixin，事务性 Outbox |
| 缓存 | Redis 7 | 答案缓存（ACL 指纹入键）、embedding 缓存、LangGraph checkpoint、JWT 吊销黑名单 |
| 消息队列 | RabbitMQ 3.13 (aio-pika) | parse → embed → index → knowledge_gap.reverify 四队列 + DLQ + publisher confirm |
| 对象存储 | MinIO | 原文档存储，SHA-256 幂等上传 |
| 词法检索 | Elasticsearch 8.15 (BM25) | `copilot_chunks` 索引，查询时 ACL/版本过滤（2026-08-28 恢复，取代进程内 rank_bm25） |
| 向量检索 | Milvus 2.4 | 子块 + 父块双集合（`document_chunks_v2` / `document_chunks_parents_v2`），父向量 = 子向量均值 |
| Embedding | DashScope `text-embedding-v4`（1024 维） | BGE 远程/本地为可选后备，禁止跨 provider 混存 |
| Rerank | DashScope `qwen3-rerank` | 三级降级：DashScope → BGE（远程/本地）→ RRF 保序 |
| LLM | Anthropic 协议（实测生成模型 mimo-v2.5；评测裁判 DashScope qwen-max，temperature=0） | `OPENAI_MODEL="gpt-4o"` 仅为未启用的 openai 分支默认值，见 [08 核对文档](08-简历表述与代码核对.md) |
| 监控 | Prometheus + prometheus-fastapi-instrumentator | RAG/治理/管道 20+ 自定义指标 |

## 三、顶层架构

```
┌────────────────────────── Interfaces (FastAPI) ──────────────────────────┐
│  auth · users · documents · chat(SSE) · rag · gaps · evaluation          │
│  mcp · agent-approvals(HITL) · settings · health · /metrics              │
└──────────────────────────────┬───────────────────────────────────────────┘
                               │ SecurityContext (身份+ACL快照, 不可变)
┌──────────────────────────────▼───────────── Application (用例层) ────────┐
│ AuthService · DocumentService · ChatService · RAGApplicationService      │
│ EvaluationService · KnowledgeGapService · ApprovalWorkflowService        │
│           │ 依赖 Protocol 接口 (application/ports.py)                     │
┌───────────▼────────────── Domain (纯领域层, 零框架依赖) ─────────────────┐
│ auth(User/Role/SecurityContext) document(Document/Chunk/ACL/Outbox)      │
│ chat(Session/Message) evaluation(Dataset/Record) knowledge_gap(Gap+打分) │
└───────────▲──────────────────────────────────────────────────────────────┘
            │ 实现 Protocol
┌───────────┴────────────── Infrastructure (适配层) ───────────────────────┐
│ MySQL(SQLAlchemy+Alembic) · Redis · MinIO · RabbitMQ(Outbox+4消费者)      │
│ Milvus(v2双集合) · Elasticsearch(copilot_chunks) · LangChain(LLM/嵌入/重排)│
│ LlamaIndex(HybridLlamaRetriever+RRF) · Monitoring(Prometheus)            │
└──────────────────────────────────────────────────────────────────────────┘

RAG 运行时（rag/ + multi_agent/ + agent/）:
  MultiAgentEngine(默认) ─ rag_fast 直通 ──► LangGraphRAGEngine
        │ multi_agent                          意图→检索→评分→改写→生成→校验→兜底
        ▼
  Supervisor ─ Send fan-out ─ research/ops/quality/reviewer ─┐
        ▲──────────── Command(goto) 循环 ◄───────────────────┘
        └─ update_document_acl(HIGH) → interrupt() → 人工审批 → resume
```

## 四、文档导航

| 文档 | 内容 | 对应简历亮点 |
|---|---|---|
| [01-总体架构与工程实践](01-总体架构与工程实践.md) | DDD 分层、事务性 Outbox 入库管道、数据模型、部署、测试体系 | — |
| [02-混合检索链路](02-混合检索链路.md) | Milvus Dense + ES BM25 + RRF(k=60) + qwen3-rerank，含消融数据 | 亮点 1 |
| [03-LangGraph 自纠错可信 RAG](03-LangGraph自纠错可信RAG.md) | 11 节点图、意图/评分/改写/生成/校验/兜底、300 条端到端实测 | 亮点 2 |
| [04-Supervisor 多智能体编排](04-Supervisor多智能体编排.md) | 能力目录、任务拆解、依赖+并行、HITL 审批、规则兜底 | 亮点 3 |
| [05-权限隔离与安全](05-权限隔离与安全.md) | 五维 ACL 全链路执行点、fail-closed、JWT/RBAC、安全测试 | 亮点 4 |
| [06-知识治理闭环](06-知识治理闭环.md) | 反馈→缺口→优先级→修复→自动回归→门禁归档全状态机 | 亮点 5 |
| [07-评测体系与量化指标](07-评测体系与量化指标.md) | 指标定义、LLM 裁判、门禁、11 个数据集、离线工具链、已发布结果 | 支撑全部数字 |
| [08-简历表述与代码核对](08-简历表述与代码核对.md) | 简历每条声明 vs 代码证据的逐条核对表 + 面试口径建议 | — |

## 五、关键指标速查（出处见 07/08 文档）

| 指标 | 数值 | 出处 |
|---|---|---|
| 混合检索 vs 纯向量，Doc MRR@5 | **+3.1pp**（95% CI [+1.0, +5.4]，显著） | `runs/resume_quant/20260829-e1e7/retrieval/report.md` |
| qwen3-rerank 边际，证据级 MRR@5 | **+7.2pp**（95% CI [+3.7, +11.2]，显著） | 同上 |
| 端到端忠实度（300 条冷缓存） | **0.944**（门禁 ≥0.85 通过） | `runs/resume_quant/20260829-e1e7/rag_e2e/report.md` |
| 答案正确性（qwen-max 独立裁判） | **0.87**（门禁 ≥0.80 通过） | 同上 |
| 知识库外问题正确拒答率 | **93.3%**（28/30，门禁 ≥90% 通过） | 同上 |
| 端到端运行质量 | 300/300 完成，0 超时、0 生成错误、0 空答案、缓存 0 命中 | 同上 |
| 测试规模 | 93 个测试文件（74 单元 / 10 集成 / 7 安全 / 1 e2e / 1 评测），覆盖率门槛 80% | `tests/`、`pyproject.toml` |
