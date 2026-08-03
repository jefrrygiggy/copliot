# 企业知识库演示手册

> 目标：用 10 分钟展示“可用的业务问答 + 可证明的权限隔离 + 可运营的质量闭环”，
> 同时准备好面试官对数据、检索、权限和可靠性的追问。

## 1. 演示前验收

在项目根目录执行：

```powershell
uv run python scripts/seed_demo.py --prune-legacy-demo
uv run python scripts/demo_smoke.py
```

当前种子基线是 14 篇 READY 文档、40 个 chunk 和 35 条 golden dataset。
`demo_smoke.py` 会从公开 API 登录 4 个账号，验证文档 ACL、评测看板和知识缺口。
使用 `--rag` 创建的财务临时会话会在 `finally` 中删除，即使断言失败也不会污染业务历史。

需要验证真实模型链路时再运行：

```powershell
# 一条研发调试台问题 + 一条财务业务问答
uv run python scripts/demo_smoke.py --rag

# 完整事实、引用和 ACL 矩阵；会产生模型调用并需要数分钟
uv run python scripts/demo_rag_matrix.py
```

矩阵中的 `演示回归：*` 会话同样会逐用例自动删除；正式演示会话不会被脚本改动。

如果只想复测本次最重要的 6 个场景：

```powershell
uv run python scripts/demo_rag_matrix.py `
  --case public_remote_work `
  --case public_customer_data_deletion `
  --case engineering_release_window `
  --case finance_budget_breakdown `
  --case knowledge_governance_backlog `
  --case acl_finance_cannot_read_incident
```

## 2. 10 分钟演示路线

### 第 0–1 分钟：先讲业务问题

企业知识不只是“搜到文档”，还要解决三件事：不同角色看到不同内容；答案必须
带来源；答不好的问题要进入内容治理闭环。然后打开 Dashboard，快速展示文档、
评测、内容待办和服务状态。

### 第 1–3 分钟：管理员展示权限模型

使用 `admin_demo / Demo@2026!`：

1. 打开“权限管理”，展示角色由 permission 组合而成。
2. 强调业务问答 `chat:use` 和研发调试 `rag:query` 是两个独立能力。
3. 打开文档列表，管理员应看到全部 14 篇文档。

现场上传文档时必须先选择“全员可见 / 指定部门 / 指定角色”。初始 ACL 与文档在
同一事务中保存，不存在先公开、再补权限的时间窗口；非管理员只能选择自己的部门。

讲解句式：

> 菜单隐藏只是体验，真正的授权在 API 和检索边界。每次请求都会构造包含用户、
> 租户、部门、角色和 ACL 指纹的 SecurityContext，文档列表、两路召回、最终结果
> 和缓存都使用同一权限快照。

### 第 3–5 分钟：财务业务问答

切换到 `finance_demo`，进入“智能问答”，提问：

> 2026 年第三季度云资源预算总额及生产、研发测试、灾备安全三个分项各是多少？

期望答案包含 280、180、70、30 万元，并引用
`finance_budget_2026.md`。财务应看到 8 篇公共文档和 1 篇财务文档，但看不到事故、
发布、RAG 技术和知识运营手册。

继续问一个公共问题：

> 普通员工每月最多可以远程办公几天？当月补贴是多少？

期望答案是 4 天、100 元，并引用 `remote_work_meeting_policy.md`。这证明同一入口
可以同时查询公共知识和本部门知识。

### 第 5–7 分钟：研发调试与权限反例

切换到 `engineer_demo`，打开“RAG 实验室”，提问：

> 常规生产发布窗口是什么时候？灰度放量经过哪些阶段？

期望包含周二/周四 14:00–17:00，以及 5% → 25% → 50% → 100%，引用
`engineering_release_policy.md`。展开来源或 Trace，说明 Milvus + BM25、RRF、BGE
重排和生成验证链路。

再问财务预算的准确分项。系统可以礼貌说明没有足够授权信息，但绝不能引用
`finance_budget_2026.md`，也不应给出 280/180/70/30 这组受限数字。

### 第 7–9 分钟：知识运营闭环

切换到 `knowledge_demo`，提问：

> 知识运营处理一个内容待办的完整步骤是什么？

期望覆盖复现问题、判断缺失/检索/权限原因、找到权威负责人、修订文档、用原问题
及 2–3 个改写问题验证、确认来源与权限后关闭，并引用
`knowledge_governance_playbook.md`。

随后打开“内容待办”和“质量评测”：已解决项证明文档补齐闭环，OPEN 项用于现场
演示运营队列；35 条 golden dataset 用于离线回归，而预置看板分数只用于展示 UI，
不能冒充生产准确率。

### 第 9–10 分钟：收束工程价值

用一句话收尾：

> 离线侧用 MinIO + MySQL Outbox + RabbitMQ 保证文档可靠进入 parse → embed
> → index；在线侧始终使用 Hybrid Search，并把 RBAC/ACL 贯穿检索和缓存；回答质量
> 再通过反馈、内容待办和 golden dataset 持续治理。

## 3. 推荐问题与标准检查点

| 角色 | 问题 | 答案检查点 | 期望来源 |
|---|---|---|---|
| 任意 | 核心工作时间和每周标准工时？ | 10:00–16:00；40 小时 | `company_handbook.txt` |
| 任意 | P7 在上海出差住宿上限，报销后多久到账？ | 960 元；5 个工作日 | `expense_travel_policy.md` |
| 任意 | 调休多久过期？ | 6 个月 | `leave_attendance_policy.md` |
| 任意 | 公司设备丢失后怎么做？ | 立即上报、冻结账号等处置 | `it_service_catalog.md` |
| 任意 | 客户数据删除各阶段时限？ | 1/5/7/30 天；整体 15 个工作日 | `information_security_policy.md` |
| 任意 | 5 万元以上采购如何比价？ | 至少 3 家有效报价 | `procurement_vendor_policy.md` |
| 任意 | S1 客诉响应和恢复目标？ | 15 分钟响应、30 分钟更新、4 小时恢复 | `customer_support_sla.md` |
| 研发 | 新人第一天下午如何搭环境？ | dev-setup、docker compose、pytest | `onboarding_guide.md` |
| 研发 | RAG 两路召回、融合和精排是什么？ | Milvus、BM25、RRF、BGE | `rag_tech_guide.md` |
| 研发 | P0 事故时限？ | 5 分钟响应、15 分钟建群、RTO 30 分钟 | `incident_response.md` |
| 财务 | Q3 云预算及分项？ | 280/180/70/30 万元 | `finance_budget_2026.md` |
| 知识运营 | 内容待办完整步骤？ | 复现、权威来源、修订、验证、关单 | `knowledge_governance_playbook.md` |

## 4. 面试官追问速答

**为什么不只用向量检索？** 语义召回适合同义表达，BM25 对制度编号、金额、错误码
更稳定。两路结果分数不同量纲，所以用只依赖排名的 RRF，再交给 BGE reranker。

**ACL 在哪里生效？** 文档列表、BM25 语料、Milvus metadata filter、合并后的最终
过滤都生效；缓存 key 还包含 tenant、ACL fingerprint、strategy 和 corpus version。

**RabbitMQ 能保证 exactly-once 吗？** 不能。系统采用事务 Outbox + publisher
confirm + at-least-once delivery，再用 event id、文档版本和幂等索引把重复消费收敛。

**35 条数据能证明质量吗？** 只能作为演示和回归基线，不能代表生产分布。上线前要
按部门、难度和问题类型扩充真实标注集，报告 Recall@K、MRR、faithfulness、延迟和
成本，并保留 bad case 分析。

**为什么业务用户没有 RAG 实验室？** 业务用户需要答案和来源，不需要策略参数、
Trace 或工具执行。最小权限原则把业务消费面与研发控制面分开，底层仍走同一条
受 ACL 约束的 RAG 服务。

## 5. 数据来源与维护入口

- 文档目录与 ACL：[demo_data/README.md](../demo_data/README.md)
- 幂等种子脚本：[seed_demo.py](../scripts/seed_demo.py)
- 黄金问答：[golden_dataset.jsonl](../tests/evaluation/datasets/golden_dataset.jsonl)
- API 冒烟：[demo_smoke.py](../scripts/demo_smoke.py)
- 真实问答矩阵：[demo_rag_matrix.py](../scripts/demo_rag_matrix.py)

所有演示制度均为虚构数据，不应被当作真实公司的合规、财务或人事政策。
