# Enterprise Knowledge Copilot：面试与演示指南

> 本文以当前代码为准，目标是帮助你在 30 分钟内理解项目，在 10 分钟内完成稳定演示，并能回答大厂面试官对架构、一致性、安全、RAG 质量和扩展性的追问。

如果只有 10 小时准备时间，请优先使用按时间段拆分的
[10 小时面试冲刺讲义](./interview_10h/README.md)。该讲义以当前简历五项职责为主线，
并包含每阶段验收、20 道模拟面试题和考前一页速记。

## 1. 先记住这句话

这是一个面向企业内部知识治理的 Agentic RAG 平台。它把文档上传、异步解析与索引、租户与文档级 ACL、Milvus + BM25 混合检索、BGE 重排、LangGraph 反思工作流、知识缺口和离线评测串成了一条完整链路；代码按 Clean Architecture 分层，并用 Unit of Work、Transactional Outbox、幂等消费和可观测性处理工程化问题。

### 30 秒电梯陈述

> 我做的不是一个把向量库接到 LLM 的 Demo，而是一套企业知识平台。离线侧通过 MinIO、MySQL Outbox 和 RabbitMQ 完成 parse → embed → index，在线侧始终执行 Milvus 语义检索与 DB 语料 BM25 的双路召回，用 RRF 解决异构分数不可比，再经过三级 rerank 降级和 LangGraph 的评分、改写、规则验证、忠实度检查。请求从 JWT、RBAC 到文档 ACL 都携带统一 SecurityContext，缓存键也包含租户、权限指纹、语料版本和策略，避免跨用户知识泄漏。

### 3 分钟项目陈述

按“问题—方案—难点—证据—边界”讲：

1. 企业知识分散、权限复杂，而且仅向量检索对数字、制度编号和专有名词不稳定。
2. 离线用可靠消息流水线构建可搜索知识，在线用混合检索和可反思 RAG 回答问题。
3. 最难的不是调用模型，而是异构召回分数融合、数据库与消息队列一致性、ACL 贯穿检索与缓存，以及外部模型失败时的降级。
4. 项目有单元、集成、安全、E2E 测试；演示脚本还能从公开 HTTP API 验证四个身份之间的文档隔离和真实 RAG 答案。
5. 当前 BM25 适合小中型语料，SSE 是结果生成后分块输出，多智能体高级路径仍属实验能力；这些是下一阶段的明确优化项。

## 2. 一张图讲清系统

```text
Browser / MCP Client
        │ JWT
        ▼
FastAPI Interfaces ── SecurityContext(user, tenant, roles, ACL fingerprint)
        │
        ├── Auth / Document / Chat / Evaluation / Gap application services
        │       └── Ports + Unit of Work ── MySQL repositories
        │
        └── RAGApplicationService
                 │ strategy
                 ▼
              LangGraph
                 │
       ┌─────────┴──────────┐
       │                    │
 Milvus dense       MySQL chunks → jieba + BM25
       └─────────┬──────────┘
                 ▼
             RRF fusion → BGE rerank → context → LLM → verification
                 │
                 ├── Redis cache / chat history
                 └── trace / metrics / knowledge gaps

Offline ingestion:
Upload → MinIO + MySQL(document + initial ACL + outbox, one transaction)
       → Outbox dispatcher → RabbitMQ
       → parse → embed → index Milvus → document READY
```

核心组件的职责：

| 组件 | 职责 | 关键取舍 |
|---|---|---|
| MySQL | 身份、文档元数据、chunk、聊天、评测、缺口、Outbox | 事实源；BM25 语料也来自这里 |
| MinIO | 原始文件对象 | 数据库只保存对象键，不保存大文件 |
| RabbitMQ | 长任务解耦 | 持久消息、publisher confirm、DLQ、重试 |
| Milvus | 稠密向量召回 | 擅长语义相似，不独自承担最终召回 |
| rank_bm25 + jieba | 词法召回 | 部署简单，但语料大时要换增量倒排服务 |
| Redis | RAG、会话、embedding 缓存 | key 必须绑定 tenant、ACL 和 corpus version |
| LangGraph | 有状态 RAG 编排 | 适合条件分支、重试、验证，而不是简单线性 chain |

## 3. 在线问答链路

一次知识问题的主路径是：

```text
鉴权 → 构造 SecurityContext → 选择策略 → Intent / Query Understanding
→ Milvus + BM25 并行召回 → RRF 合并去重 → BGE Rerank
→ Document Grading
   ├── 通过：构建上下文 → 生成 → Faithfulness / Answer Verification
   └── 不通过：Query Rewrite → 最多有限次数重试 → Fallback
→ 最终 ACL 过滤 → 缓存、追踪、知识缺口 → 响应
```

重点源码：

- HTTP 边界与应用服务：[rag/router.py](../src/copilot/interfaces/rag/router.py)、[rag/service.py](../src/copilot/application/rag/service.py)
- 策略路由：[orchestrator.py](../src/copilot/rag/orchestrator.py)
- 图与状态：[graph.py](../src/copilot/rag/graph.py)、[state.py](../src/copilot/rag/state.py)
- 混合召回与 RRF：[retriever.py](../src/copilot/infrastructure/llamaindex/retriever.py)
- BM25 语料读取：[bm25.py](../src/copilot/infrastructure/llamaindex/bm25.py)
- 检索与生成节点：[retrieval.py](../src/copilot/rag/nodes/retrieval.py)、[answer_generation.py](../src/copilot/rag/nodes/answer_generation.py)
- 回答验证：[answer_verification.py](../src/copilot/rag/answer_verification.py)
- ACL 安全上下文：[value_objects.py](../src/copilot/domain/auth/value_objects.py)

### 为什么必须是 Hybrid Search

向量召回擅长同义表达，BM25 擅长精确数字、缩写、错误码和制度名称。企业问题经常同时包含两类信号，所以任何策略都保留两路召回；低延迟策略通过减少 top-k、关闭 multi-query 或降低验证级别节省延迟，而不是退化成单路检索。

### 为什么用 RRF，不能直接加分

Milvus cosine 通常在有限区间内，BM25 分数没有相同量纲。直接相加会让某一路因数值尺度而天然占优。RRF 只使用排名：

```text
score(d) = Σ 1 / (k + rank_i(d))
```

它不要求校准原始分数，也能自然奖励被两路同时召回的文档。缺点是丢失了原始分数的置信信息；数据规模和标注量足够时，可以升级为学习排序或校准后的加权融合。

### 策略不是“换检索器”

`fast_faq`、`standard`、`procedural`、`deep_research`、`low_latency`、`high_accuracy` 都执行 hybrid + rerank，区别是 multi-query、召回/重排 top-k、缓存、上下文预算和验证等级。这样保证产品规则“永远混合检索”不会被性能策略绕过。

## 4. 离线文档链路与一致性

上传不能先提交数据库再直接发 RabbitMQ，否则进程可能在两步之间崩溃，产生“数据库有文档但永远没有消息”。当前设计在同一数据库事务中写 `documents` 和 `outbox_events`，再由独立 dispatcher 发布消息：

```text
事务 T1: INSERT document + INSERT outbox → COMMIT
dispatcher: SELECT pending → publish with confirm → mark published
consumer: check event_id/version → process → record processed event → ACK
```

重点源码：

- 文档应用服务：[service.py](../src/copilot/application/document/service.py)
- 领域事件与 Outbox：[events.py](../src/copilot/domain/document/events.py)、[outbox.py](../src/copilot/domain/document/outbox.py)
- UoW：[unit_of_work.py](../src/copilot/infrastructure/database/unit_of_work.py)
- Dispatcher：[outbox_dispatcher.py](../src/copilot/infrastructure/messaging/outbox_dispatcher.py)
- RabbitMQ 拓扑：[topology.py](../src/copilot/infrastructure/rabbitmq/topology.py)
- 三段消费者：[parse.py](../src/copilot/infrastructure/rabbitmq/consumers/parse.py)、[embedding.py](../src/copilot/infrastructure/rabbitmq/consumers/embedding.py)、[index.py](../src/copilot/infrastructure/rabbitmq/consumers/index.py)

### 面试官问“这是不是 exactly-once”

标准回答：

> 不是端到端 exactly-once，而是 at-least-once delivery + 幂等副作用。Outbox 解决 DB 与 MQ 原子性，publisher confirm 只证明 broker 接收；消费者仍可能在完成副作用后、ACK 前崩溃，所以通过 event_id、document version、processed_events 和索引前 delete/replace 把重复交付收敛为相同结果。

### 乱序与旧消息怎么处理

事件携带文档版本。消费者发现版本落后于数据库当前版本时跳过，避免旧的 embed/index 覆盖新文档。失败消息按策略重试，超过阈值进入 DLQ；业务状态不能伪装成 READY。

## 5. 安全模型

安全链路不是只校验一个 JWT：

```text
Access token(type + exp + user status)
→ RBAC role / permission
→ tenant scope
→ document ACL(public / department / role / user)
→ retrieval metadata filter
→ final result ACL filter
→ tenant + ACL fingerprint cache isolation
```

关键点：

- `SecurityContext` 是不可变对象，从接口层贯穿服务和检索层，不让下游自行猜测身份。
- 普通用户只拿到租户内、未删除且 ACL 可见的文档；管理员也要受 tenant 边界约束。
- 缓存 key 不仅包含 question，还包含 tenant、ACL fingerprint、corpus version 和 strategy，避免 A 用户的命中直接返回给 B 用户。
- 文档删除状态同时作用于文档列表、ACL 可见集合和 BM25 corpus，防止“UI 已删除但仍能被 RAG 召回”。
- 高风险工具采用显式授权/审批；工具执行器每次调用使用独立事务，避免并发共享 SQLAlchemy session。
- 配置优先级是进程环境变量高于 `.env`，生产密钥不会被仓库中的开发配置反向覆盖。

安全相关源码和测试：

- [auth/service.py](../src/copilot/application/auth/service.py)
- [acl_service.py](../src/copilot/application/document/acl_service.py)
- [cache.py](../src/copilot/rag/cache.py)
- [test_cache_acl_isolation.py](../tests/security/test_cache_acl_isolation.py)
- [test_document_tenant_isolation.py](../tests/security/test_document_tenant_isolation.py)
- [test_tool_authorization.py](../tests/unit/test_tool_authorization.py)

## 6. Clean Architecture 怎么落地

依赖方向是：

```text
interfaces → application → domain
interfaces → infrastructure adapters → application ports
domain ─X→ application / infrastructure / FastAPI / SQLAlchemy
```

面试时不要只说“分了四个文件夹”，要举出具体约束：

- Domain event 放在 `domain/document/events.py`，应用层不再 import RabbitMQ event。
- `application/ports.py` 定义 Repository、RAG engine、审计/知识缺口等抽象。
- 路由只处理 HTTP、鉴权和 DTO，RAG 状态构建与 gap 记录在 `RAGApplicationService`。
- 一个用例内的 repository 共用 UoW session，由 service/UoW 决定 commit/rollback。
- `tests/unit/test_dependency_direction.py` 与 router guard test 防止架构回退。

仍要诚实说明：评测模块是较早实现，`EvaluationService` 仍直接依赖 SQLAlchemy model/repository，路由也使用 legacy `get_db`。它是下一轮迁移到 EvaluationPort + UoW 的明确对象，不要声称整个仓库已经 100% 纯净。

## 7. 演示数据里有什么

种子脚本是幂等的：稳定 ID + 自然键复用，重复运行会更新而不是无限插入。默认会写 MySQL、上传 MinIO、生成 embedding 并写 Milvus。

### 账号

| 账号 | 角色/部门 | 应看到的重点内容 |
|---|---|---|
| `admin_demo` | ADMIN / 研发 | 全部 14 篇文档与权限管理 |
| `engineer_demo` | ENGINEER / 研发 | 8 篇公共知识 + 4 篇研发知识；看不到财务和知识运营私有文档 |
| `knowledge_demo` | KNOWLEDGE_MANAGER / 知识运营 | 8 篇公共知识 + 知识运营手册；内容待办和评测入口 |
| `finance_demo` | FINANCE / 财务 | 8 篇公共知识 + 财务预算；看不到研发和知识运营私有文档 |

默认密码均为 `Demo@2026!`，只用于本地演示，可用 `DEMO_PASSWORD` 覆盖。

### 内容

- 14 篇文档：员工制度、差旅、考勤、IT、安全、采购、远程办公、客服 SLA、研发入职、RAG、事故、发布、财务预算和知识运营。
- 35 条 golden dataset；其中前 8 条带确定性看板样例记录。当前完整索引为 40 个 chunk。
- 6 条知识缺口、3 个角色化聊天会话及消息、1 条演示审计记录。

注意：种子看板记录是为了展示 UI 和数据模型而生成的确定性样例，不是线上实验结果。真实质量结论必须由 `scripts/quant_eval.py` 或评测 API 重新跑出，并记录数据集、模型、策略、时间和成本。

## 8. 从零启动与验收

在项目根目录执行：

```powershell
# 1. 启动中间件
docker compose -f docker-compose.middleware.yml -p copilot-middleware up -d

# 2. 安装依赖并迁移数据库
uv sync
uv run alembic upgrade head

# 3. 完整灌入；清理早期同名同内容演示副本
uv run python scripts/seed_demo.py --prune-legacy-demo

# 4. 启动 API
uv run uvicorn copilot.main:app --host 127.0.0.1 --port 8000

# 5. 快速验收（另一个终端）
uv run python scripts/demo_smoke.py

# 6. 真实 RAG 验收，会调用 embedding/reranker/LLM
uv run python scripts/demo_smoke.py --rag

# 7. 完整真实问答矩阵：事实、引用来源、跨文档和 ACL 防泄漏
uv run python scripts/demo_rag_matrix.py
```

辅助命令：

```powershell
# 只校验 manifest，不连接任何基础设施
uv run python scripts/seed_demo.py --dry-run

# 仅写关系数据，文档保持 PROCESSING，不伪装成可检索
uv run python scripts/seed_demo.py --database-only

# 健康检查
Invoke-RestMethod http://127.0.0.1:8000/health/live
Invoke-RestMethod http://127.0.0.1:8000/health/ready
```

`--database-only` 适合只开发前端。完整演示必须使用默认 full-index 模式。种子程序为了确定性和速度会直接完成 MinIO/Milvus 写入；它不等同于异步生产链路的验证，异步链路应通过真实上传接口和 worker 单独演示。

### 当前真实问答基线

2026-07-18 在本地完整中间件和真实模型配置下，对新增知识库执行 6 个核心
`demo_rag_matrix.py` case：6/6 通过，总耗时 194.6 秒。覆盖远程办公、客户数据删除、
研发发布、财务预算、知识运营流程，以及财务用户不得读取事故手册的 ACL 负向测试。
数据库核验结果为 14 篇 READY 文档、40 个 chunk、35 条稳定种子数据集。

这组数字是特定本地环境的一次可复现运行记录，不等同于生产 SLO 或模型长期准确率；面试演示前应重新执行并保存当次输出。

## 9. 10 分钟演示脚本

### 第 0–1 分钟：健康与架构

打开 `/health/ready`，说明 liveness 只表示进程活着，readiness 才探测 MySQL、Redis、Milvus、RabbitMQ；每个探针有超时，Milvus 同步 SDK 被放入线程，避免阻塞事件循环。

### 第 1–3 分钟：身份与 ACL

分别以 `engineer_demo`、`knowledge_demo` 和 `finance_demo` 登录并打开文档列表：

- 工程师看得到 `incident_response.md`，看不到 `finance_budget_2026.md`。
- 财务人员正好相反。
- 知识运营只额外看到知识运营手册，财务只额外看到预算制度。
- 管理员看到全部 14 篇标准文档。

这一步比只演示登录更重要，因为它证明权限真正进入数据与检索边界。

### 第 3–6 分钟：真实 RAG

工程师在 RAG 实验室提问：

> 常规生产发布窗口是什么时候？灰度放量经过哪些阶段？

期望关键内容：周二/周四 14:00–17:00，5% → 25% → 50% → 100%。

财务人员提问：

> 2026 年第三季度云资源预算总额及三个分项是多少？

期望包含 280/180/70/30 万元。然后用工程师身份问同一财务问题，系统不应引用财务预算文档；这是 ACL 防泄漏的关键证明。完整逐分钟脚本和更多标准问题见 [DEMO_KNOWLEDGE_BASE.md](./DEMO_KNOWLEDGE_BASE.md)。

### 第 6–8 分钟：可靠流水线

上传一份小 Markdown，展示状态从 PROCESSING 到 READY，并在 RabbitMQ 管理页解释 parse/embed/index 队列。重点口述 Outbox、publisher confirm、幂等与 DLQ，不要把 RabbitMQ 说成天然 exactly-once。

### 第 8–10 分钟：评测与缺口

打开 evaluation dashboard 和 knowledge gaps：说明检索指标、生成指标如何分层；无结果/低置信问题如何沉淀成知识治理任务。明确当前预置分数是 UI 样例，现场真实问答与 smoke test 才是这次演示的运行证据。

## 10. 高频追问与答题模板

### Q1：为什么不用 Elasticsearch？

> 当前目标是降低本地演示和中小团队部署成本，所以 BM25 在进程内运行，语料以 MySQL chunks 为事实源，不维护第二份倒排索引。代价是请求时加载/构建 corpus 的 CPU 和内存开销，不适合百万级 chunk。扩容路径是做 corpus-version 级内存索引与增量更新，再在规模超过单机边界时切 OpenSearch/Elasticsearch；上层 HybridRetrieverPort 和 RRF 合同不变。

### Q2：如何防止 RAG 越权？

> 不信任前端传 doc id。服务端从 JWT 构造不可变 SecurityContext，repository 计算租户内可见集合，Milvus/BM25 都应用 accessible ids，结果返回前再 fail-closed 过滤。Redis key 包含 tenant 和 ACL fingerprint，因此即使问题相同也不会跨权限复用缓存。

### Q3：Outbox 发布后、标记前宕机会怎样？

> 消息会重复投递，这是预期的 at-least-once。消费者用 event_id 去重并校验 document version，索引使用 replace 语义，因此重复执行收敛到相同状态。

### Q4：如何衡量 RAG 质量？

> 检索层看 Recall@K、MRR、nDCG 和 ACL violation；生成层看 faithfulness、answer relevancy、completeness、citation coverage；系统层看 P50/P95/P99、cache hit、重写率、降级率、模型成本。先用可版本化 golden set 做离线回归，再用匿名化反馈和 bad case 驱动数据集增长。LLM-as-Judge 要抽样人工校准，不能当唯一真值。

### Q5：怎样降低延迟和成本？

> 先用 trace 拆分 query understanding、embedding、dense、BM25、rerank、generation。短问题关闭 multi-query、减小 top-k 和上下文预算；embedding、RAG 使用有权限隔离的缓存；两路召回并行；同步 SDK 用 `to_thread`；给外部调用设置 timeout/circuit breaker。不能为了快取消 hybrid，否则会破坏召回质量的产品约束。

### Q6：规模增长到一亿 chunk 怎么办？

> API 与 worker 横向扩容；Milvus 按 tenant/业务分区并规划 index；BM25 从进程内迁到分布式倒排服务；Outbox 用批量领取、`SKIP LOCKED` 和分片 dispatcher；RabbitMQ 按 routing key/队列分片；冷热对象仍在 MinIO；Redis 做 cluster。还要重做 ACL 表达，避免把超大 accessible-id 列表塞进每次向量查询，改为可过滤标量、分区或预计算权限组。

### Q7：为什么 LangGraph，不用一个 LangChain chain？

> 主流程有意图分支、文档评分、有限次 query rewrite、fallback、验证和可追踪状态，它本质是状态机。LangGraph 能把条件边和重试上限显式化。若只是 retrieve → prompt → LLM 的线性流程，普通 chain 更简单，不应为了技术栈而用图。

### Q8：如果 Milvus 或 reranker 挂了呢？

> 单个召回器失败时保留另一条检索路径并记录 degradation metric；两路都失败则返回安全 fallback，而不是让 LLM 凭空回答。reranker 有远程、可选本地与融合顺序回退。外部失败必须有超时，错误响应对用户脱敏、详细原因留在 trace/log。

### Q9：为什么删除文档后还可能被搜到？你怎么避免？

> 这是多存储系统的典型最终一致性问题。查询侧首先排除数据库 DELETED 状态，BM25 corpus 不读取 deleted chunks，可见文档集合也排除 deleted；异步清理 Milvus/MinIO。这样即使物理索引清理稍晚，权限与状态过滤也先阻断返回。

### Q10：你做过最关键的优化是什么？

推荐答三个有因果链的点：

1. 发现 cosine 与 BM25 原始分数不可比，改成 RRF，从融合根因修复排序偏置。
2. 发现 ACL 只在 API 列表生效但没有完整进入 RAG/cache，改成 SecurityContext + tenant/ACL fingerprint + 最终过滤。
3. 发现 DB commit 与 MQ publish 有双写窗口，改成 Transactional Outbox + confirm + 幂等消费者。

## 11. 当前实现边界与后续优化优先级

这些不是“项目失败”，而是工程演进顺序。面试时主动说清边界会更可信。

### P0：上线前必须补齐

1. 将 demo 默认密码与任何开发密钥从生产部署彻底隔离，接入 Secret Manager，并做 key rotation。
2. 将 Evaluation 模块迁到 application port + UoW，消除 service 对 ORM/repository 实现的直接依赖。
3. 建立 CI quality gate：全量 pytest、Ruff、mypy、迁移测试、覆盖率阈值和依赖漏洞扫描。
4. 用真实上传 + worker + broker 重启做端到端故障注入，不只验证直接 seed 索引。

### P1：性能与质量

1. BM25 按 corpus version 缓存索引并增量更新；达到阈值后迁移外部倒排服务。
2. 当前 SSE 是完整答案生成后的分块输出；改为模型 token 真流式，同时处理取消、背压和断连后的消息一致性。
3. 用生产问题构建版本化 golden set，给每次策略/模型变更生成带置信区间的对比报告。
4. 补 MinIO、LLM、embedding/reranker 的 readiness 或独立 dependency health，并增加 circuit breaker。

### P2：规模化能力

1. 将超大 ACL 集合从 ID 枚举升级为 Milvus 标量过滤、权限组或分区策略。
2. 多智能体只用于确实需要工具协作的复杂任务；当前简单问答会委托稳定的 LangGraph RAG 主路径，高级 handoff/HITL 仍需更多 E2E 验证。
3. 增加 OpenTelemetry trace、SLO/错误预算、队列积压告警、成本归因和数据保留策略。

## 12. 面试前一小时检查单

- `docker compose ... ps` 所有中间件 healthy。
- `uv run alembic current` 在最新 head。
- 再跑一次 `seed_demo.py --prune-legacy-demo`，确认幂等。
- `/health/ready` 返回 200。
- `demo_smoke.py` 和 `demo_smoke.py --rag` 均 PASS。
- 三个账号都能登录，工程/财务文档互不可见。
- 准备一条失败问题，展示 fallback 或 knowledge gap。
- 能白板画出在线 RAG、离线 Outbox 两张图。
- 能解释 RRF、at-least-once + idempotency、ACL cache isolation。
- 不把预置评测分数说成线上效果，不把分块 SSE 说成 token 真流式。

## 13. 可写在简历上的表述

必须按你实际参与程度调整措辞，并用真实测试/压测数据替换占位内容：

> 设计并实现企业知识治理与 Agentic RAG 平台，基于 LangGraph 编排意图识别、Milvus + BM25 混合召回、RRF 融合、BGE 重排、query rewrite 与回答验证；将租户/文档 ACL 贯穿检索、结果过滤和 Redis cache key，构建跨权限泄漏安全回归测试。

> 设计 MySQL Transactional Outbox + RabbitMQ at-least-once 文档流水线，将元数据、初始 ACL 和首事件同事务提交，结合 SKIP LOCKED、publisher confirm、持久化消息、event/version 幂等、DLQ 与索引 replace 语义，消除数据库提交与消息发布之间的双写窗口。

> 建立包含检索、生成、安全与系统指标的可复现评测及演示工具，提供幂等数据种子和多身份 HTTP smoke test，使环境可一键恢复并验证真实 ACL 与 RAG 链路。

不要编造 QPS、准确率提升或线上用户规模。没有可复现实验报告的数据，不写百分比。
