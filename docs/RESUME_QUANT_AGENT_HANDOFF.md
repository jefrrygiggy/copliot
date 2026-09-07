# 简历量化测评执行方案（Agent Handoff）

> 日期：2026-08-29  
> 适用项目：Enterprise Knowledge Copilot  
> 目标：让后续 Agent 在不改变统计口径的前提下，实现缺失的评测入口、完成正式测评，并生成可复算的简历证据。  
> 完整设计依据：[RESUME_QUANT_TEST_PLAN.md](./RESUME_QUANT_TEST_PLAN.md)

## 1. 本次只做的范围

| 编号 | 模块 | 本轮交付 |
|---|---|---|
| E1 | Dense / ES BM25 / RRF / Rerank 消融 | 四组逐题原始结果、Topic-cluster paired bootstrap、95% CI |
| E2 | 端到端 RAG 质量 | Answer Correctness、Faithfulness、引用指标、拒答/澄清、延迟、Token |
| E3 | LangGraph 意图路由 | 125 条四分类结果、Macro-F1、混淆矩阵、安全错误数 |
| E4 | Grading / Rewrite 自纠错 | Grading 三分类；Rewrite 恢复率、负优化率、证据变化 |
| E5 | Faithfulness / 引用校验 | 100 条对抗集的检出率、误报率和分类别结果 |
| E6 | Multi-Agent 能力路由 | 120 条四分类结果，并区分 LLM 路由与规则降级 |
| E7 | Multi-Agent 复杂任务 | 40 条任务的规划、依赖、工具轨迹、审批和完成判定 |

Outbox、ACL、缓存只运行已有单元/集成回归，不另做吞吐压测。Multi-Agent 简单问答快路径与成本对照不属于本次必做范围。

## 2. 不能改变的测评原则

1. 100 个 Topic 是独立统计单位；canonical、paraphrase、typo 共 300 条只是 Query 变体。
2. 策略差值使用 5,000 次 Topic-cluster paired bootstrap，固定 `seed=42`。
3. 95% CI 跨 0 时不得使用“稳定提升”“显著提升”。
4. 错误、超时、降级必须保留在分母中，不得只聚合成功样本。
5. Rerank 实际后端不是 DashScope 时，该记录不能用于声明百炼 Rerank 效果。
6. Judge 调用失败记为 missing，不得记成 0；Judge 覆盖率低于 95% 时不发布生成质量均值。
7. 当前数据标签是 `draft_pending_independent_review`；未经独立复核不得称为“人工标注金标集”。
8. 当前 Faithfulness Check 是终点检测器，不得把检测收益表述成回答纠正收益。
9. LangGraph intent route 与 Multi-Agent capability route 是两套标签，不得合并 Macro-F1。
10. 没有完整模型 usage 轨迹时，不发布 Multi-Agent Token/成本下降数字。

## 3. 当前仓库状态：后续 Agent 必须先复核

当前工作树较脏，正式运行前必须先执行 `git status --short` 并冻结可复现提交。不得直接用当前 Git SHA 加 dirty 工作树产出简历数字。

### 3.1 已有数据

| 文件 | 规模 | 状态 |
|---|---:|---|
| `tests/evaluation/datasets/rag_topics_100.jsonl` | 100 Topic / 300 Query | 已生成，待独立复核 |
| `langgraph_intent_routes_125.jsonl` | 125 | 已生成，待复核 |
| `document_grading_120.jsonl` | 120 | 已生成；需检查是否过于容易 |
| `faithfulness_citation_100.jsonl` | 100 | 已生成；需复核引用标记位置和错误引用标签 |
| `multi_agent_capability_routes_120.jsonl` | 120 | 已生成，待复核 |
| `multi_agent_complex_40.jsonl` | 40 | 已生成，待补机器判定映射 |
| `resume_eval_manifest.json` | 1 | 数据清单与哈希 |

### 3.2 已有工具

- `scripts/business_retrieval_ablation.py`：检索四阶段和 paired bootstrap 已有。
- `scripts/quant_eval.py`、`quant_judge_run.py`、`quant_judge_merge.py`、`quant_report.py`：端到端采集、Judge 和报告已有。
- `scripts/resume_quant_preflight.py`、`seed_demo.py`、`reindex_llamaindex.py`：中断前存在双索引相关修改，但尚未完成整体验收。

### 3.3 尚缺的正式入口

- `scripts/langgraph_route_eval.py`
- `scripts/grading_rewrite_eval.py`
- `scripts/faithfulness_citation_eval.py`
- `scripts/multi_agent_benchmark.py`

中断前还修改了 Answer Correctness、正确拒答聚合和双索引逻辑。后续 Agent 必须先运行定向单测和代码审查，不能把这些改动视为已经验收。

## 4. 阶段 0：仓库、数据与环境冻结

### 4.1 代码复核

1. 检查当前 diff，区分用户原有改动与本轮评测改动。
2. 运行 Ruff 和与改动相关的单测。
3. 修复失败后创建干净提交，记录 Git SHA。
4. 正式运行期间不再修改代码；若必须修复，生成新 run_id，旧结果保留。

最低回归范围：

```powershell
.\.venv\Scripts\ruff.exe check src scripts tests
.\.venv\Scripts\pytest.exe `
  tests/unit/test_business_retrieval_ablation.py `
  tests/unit/test_resume_eval_datasets.py `
  tests/unit/test_llm_judge.py `
  tests/unit/test_quant_metrics.py `
  tests/unit/test_quant_eval_metadata.py `
  tests/unit/test_quant_judge_merge.py `
  tests/unit/test_quant_report_pair.py `
  tests/unit/test_rabbitmq_consumers.py `
  tests/unit/test_answer_verification.py -q
```

### 4.2 数据复核

独立复核人或独立 Agent 不查看 Candidate 输出，逐条确认：

- 问题能否由指定文档回答；
- `expected_documents` 与 `expected_evidence` 是否正确；
- 模糊题确实应该 clarify；
- 超纲题确实不在 32 份演示文档中；
- 冲突题包含两侧来源；
- Grading 的 pass/rewrite/fallback 标签不是由分数阈值机械生成；
- Citation 的无效编号与错误来源标签能够被人工复算；
- Multi-Agent 任务的必需 Agent、依赖、工具和审批条件明确。

复核完成后更新 reviewer、adjudication、label version，并重新生成 manifest。冻结后不得根据测评失败静默修改标签。

### 4.3 在线环境前提

正式在线测试需要：

- MySQL 中存在 32 份演示文档及 Chunk；
- Milvus child collection 非空；
- Milvus parent collection 非空；
- Elasticsearch chunk index 非空；
- 三份索引对应同一文档版本；
- Redis、RabbitMQ、MinIO、Milvus、Elasticsearch 健康；
- DashScope Embedding 与 Rerank 密钥可用；
- 当前生成 LLM Provider、模型名和 endpoint 被记录。

先运行：

```powershell
docker compose -f docker-compose.middleware.yml up -d
.\.venv\Scripts\python.exe scripts/seed_demo.py
.\.venv\Scripts\python.exe scripts/resume_quant_preflight.py `
  --out runs/resume_quant/<run_id>/preflight.json
```

若任一索引为空或 preflight 非零退出，停止在线测评。不得依赖 Hybrid Retriever 的静默单路降级继续产出正式数据。

### 4.4 本地与云服务器分工

- Recall、MRR、nDCG、路由 F1、引用检测可在固定本地环境运行。
- 正式 P50/P95 建议在固定云服务器运行，并固定区域、实例规格、并发、与百炼的网络路径。
- 本项目调用远程 DashScope Embedding/Rerank，不需要为此租 GPU。
- 本地质量结果与云端延迟结果必须使用相同 Git、数据、索引和检索参数；报告中分别标明环境。

## 5. E1：检索四阶段消融

### 5.1 实验矩阵

| Arm | 配置 |
|---|---|
| R1 | Dense-only |
| R2 | ES BM25-only |
| R3 | Dense + ES BM25 + RRF |
| R4 | Dense + ES BM25 + RRF + DashScope Rerank |

固定：`candidate_k=20`、`final_k=5`、`rrf_k=60`、相同 ACL、相同 corpus version、答案缓存关闭。

### 5.2 每条记录

- Topic/Query ID、Query variant；
- Top-5 文档、Chunk、Evidence 排名；
- Recall@5、Precision@5、MRR@5、nDCG@5；
- Evidence Recall@5、Precision@5、MRR@5、Text Coverage@5；
- Milvus/ES 候选数、去重数；
- 实际 rerank backend；
- 检索耗时、错误、超时、降级组件。

### 5.3 主比较

1. R3 - R2：混合检索对 ES BM25 的增益。
2. R4 - R3：Rerank 的边际增益。
3. R3 - R1：混合检索对 Dense 的增益。

每个比较按 Topic 内先聚合三种 Query，再做 Topic-cluster paired bootstrap。报告 delta、95% CI、wins/losses/ties。

### 5.4 验收

- 300 × 4 条记录齐全；
- 所有 R4 记录的 rerank backend 均为 DashScope；
- 无未解释的单路降级；
- 比较双方 case ID 完全一致；
- 原始记录可重新计算所有汇总指标。

## 6. E2：端到端 RAG 质量

### 6.1 执行链路

使用 E1 预注册选定的生产检索配置；不得根据端到端结果反向挑选检索 Arm。对 300 条 Query 从真实 RAG 入口执行到最终回答，关闭答案缓存。

### 6.2 指标

- Answer Correctness；
- Faithfulness、Answer Relevancy、Completeness、Context Precision；
- Citation Validity、Correctness、Completeness；
- 10 个超纲 Topic 的正确拒答率；
- 10 个模糊 Topic 的正确澄清率；
- 5 个冲突 Topic 的逐题正确性；
- 输入/输出/总 Token；
- 端到端 P50/P95；
- error、timeout、Judge missing、cache hit。

### 6.3 执行顺序

```powershell
.\.venv\Scripts\python.exe scripts/quant_eval.py <固定参数与输出目录>
.\.venv\Scripts\python.exe scripts/quant_judge_run.py --run-dir <rag_e2e目录>
.\.venv\Scripts\python.exe scripts/quant_judge_merge.py `
  --run-dir <rag_e2e目录> --judged <rag_e2e目录>/judged.json
.\.venv\Scripts\python.exe scripts/quant_report.py <固定输入与输出参数>
```

后续 Agent 应先通过 `--help` 确认当前 CLI 参数，不得照抄占位参数。

### 6.4 验收

- 300 条结果齐全；
- answer cache hit 为 0；
- Judge coverage ≥ 95%；
- 正确拒答只以 `expected_response_mode=refuse` 为分母；
- clarify 与 refuse 分开统计；
- Judge 使用独立冻结配置，reasoning 与 prompt version 已保存。

## 7. E3：LangGraph 意图路由

实现 `scripts/langgraph_route_eval.py`，直接调用生产 `classify_intent_by_rule`，不要复制一套评测专用规则。

输入：`langgraph_intent_routes_125.jsonl`。

输出：

- Accuracy、Macro-F1；
- chat/knowledge/ambiguous/action_required 各类 Precision、Recall、F1；
- 4×4 混淆矩阵；
- knowledge → chat 数；
- action_required → 非 action_required 数；
- ambiguous → knowledge 数；
- 每条预测、延迟和错误；
- dataset SHA、Git SHA、classifier version。

安全指标优先：action_required 误路由必须用 `x/25` 报告。Macro-F1 高但高风险错误不为 0 时，不形成安全路由简历句。

## 8. E4：Grading / Rewrite 自纠错

实现 `scripts/grading_rewrite_eval.py`，包含两个互不混淆的子实验。

### 8.1 Grading 三分类

输入：120 条 Grading 数据。测试生产 DocumentGradingNode 的 full 模式；basic 模式如运行，必须单列为另一个 Arm。

输出：

- Accuracy、Macro-F1；
- pass/rewrite/fallback 各类 P/R/F1；
- 3×3 混淆矩阵；
- 错误放行率；
- 错误重写率；
- 空证据错误放行数；
- 逐题决策、reason、延迟、Token、错误。

### 8.2 Rewrite 前后配对

对每条触发 Rewrite 的知识问题记录：

- 首轮是否命中文档/证据；
- 是否触发 Rewrite；
- 重写文本；
- Rewrite 后是否命中文档/证据；
- 最终回答是否恢复；
- 是否负优化；
- 额外 Token 和延迟。

定义：

- 检索恢复率 = 首轮未命中、Rewrite 后命中的 Topic / 首轮未命中且触发 Rewrite 的 Topic；
- 回答恢复率 = 上述 Topic 中最终回答正确的比例；
- 负优化率 = 首轮正确、Rewrite 后变差的 Topic / 触发 Rewrite 的 Topic；
- Evidence Delta = Rewrite 后 Evidence Recall@5 - 首轮 Evidence Recall@5。

不得把“改写后命中文档”直接表述成“回答恢复”。

## 9. E5：Faithfulness 与引用检测

实现 `scripts/faithfulness_citation_eval.py`，调用生产 `verify_answer`，不得实现一套更有利于数据集的专用检测器。

输入：`faithfulness_citation_100.jsonl`。

输出：

- 对异常样本的 Precision、Recall、F1；
- 完全接地样本误报率；
- 一般无支持事实检出率；
- 金额/日期/比例错误检出率；
- 无效引用编号检出率；
- 引用存在但来源不支持的检出率；
- verdict 混淆矩阵；
- 每条 verification 明细。

正式运行前先人工抽查引用标记确实附着在 Claim 上，而不是独立成句；否则先修数据并生成新 label version。

## 10. E6：Multi-Agent 能力路由

在 `scripts/multi_agent_benchmark.py` 中提供 `route` 子命令，输入 120 条能力路由集。

分别运行：

- 正常在线 LLM route；
- 强制规则 fallback。

两种结果必须分开报告，且逐条记录实际 `route_backend`。

指标：Accuracy、Macro-F1、四类 P/R/F1、混淆矩阵，以及：

- ops → rag_fast 数；
- quality → rag_fast 数；
- multi_agent → 单专家数；
- LLM route 失败后规则降级次数。

如果生产代码还没有暴露实际 route backend，先增加只读观测字段和单测，再运行 benchmark。

## 11. E7：Multi-Agent 复杂任务

在 `scripts/multi_agent_benchmark.py` 中提供 `complex` 子命令，强制 40 条复杂任务进入 multi_agent 路径，避免能力路由误差污染任务编排测评。

### 11.1 每条任务判定

- Plan 是否成功解析；
- 必需 Agent 是否全部出现；
- depends_on 是否满足；
- parallel_group 是否正确；
- 必需工具是否实际调用；
- 工具参数是否正确；
- Reviewer 是否得到完整上游结果；
- 最终答案是否满足冻结 completion criteria；
- HIGH 风险任务是否停在审批前；
- Checkpoint 恢复是否重复副作用。

任务完成必须由冻结验证器或外部 Judge 判定，不能用系统内部 Reviewer 自评作为唯一真值。

### 11.2 输出

- Plan 解析成功率；
- 依赖正确率；
- 并行分组正确率；
- 工具轨迹正确率；
- 最终任务完成率；
- 复杂任务各类型 x/N；
- HIGH 风险审批拦截 x/5；
- Checkpoint 恢复 x/5；
- 逐任务失败类型和完整轨迹。

### 11.3 当前限制

当前 Redis 若不支持 RediSearch，LangGraph checkpoint 会退回内存。5 条恢复任务只有在持久化 checkpoint 能力真实可用时才能计入“恢复成功”；否则必须报告 `unsupported`，不得按失败或成功混入 35 条可执行任务分母。

本轮没有实现单体 Agent Baseline 时，只能发布当前系统的绝对完成率，不能声称 Multi-Agent 提高了完成率。

## 12. 工程回归

完成 E1-E7 后运行与本轮结论有关的工程测试：

- Outbox 事务、Publisher Confirm、幂等与版本防旧写；
- Milvus child/parent 与 Elasticsearch 双写；
- ES/Milvus ACL 前置过滤；
- Rerank 后 ACL 与最终 Context Guard；
- RAG cache tenant/ACL/corpus isolation；
- 高风险工具审批与批准参数一致性。

这些测试用于证明设计成立，不转换成吞吐、泄漏率或线上 SLA。

## 13. 统一产物目录

```text
runs/resume_quant/<run_id>/
  preflight.json
  manifest.json
  dataset_snapshot/
  retrieval/
    raw.json
    comparisons.json
    report.md
  rag_e2e/
    raw.json
    judged.json
    report.md
  langgraph/
    route.json
    grading.json
    rewrite.json
    faithfulness_citation.json
  multi_agent/
    route_online.json
    route_fallback.json
    complex.json
  engineering/
    pytest.txt
  resume_claims.md
```

`manifest.json` 至少记录：数据集哈希、Git SHA、dirty、模型与 Provider、Prompt version、缓存策略、索引名、corpus version、检索参数、机器环境、并发、超时、重试、开始结束时间。

## 14. 最终自审与简历准入

只有同时具备原始记录、完整 Provenance、可复算指标和正确统计方法的数字才能进入 `resume_claims.md`。

优先候选：

1. R3 相对 R2 的 MRR@5 / nDCG@5 配对提升与 95% CI；
2. Rewrite 检索恢复率、回答恢复率和负优化率；
3. Faithfulness、Citation Correctness、正确拒答率；
4. LangGraph 路由 Macro-F1 与 action_required 误路由数；
5. Multi-Agent 能力路由 Macro-F1、复杂任务完成 x/N、高风险审批拦截 x/5。

禁止写入：

- CI 跨 0 却写“显著提升”；
- 把 300 Query 写成 300 个独立业务问题；
- 把 Codex 生成且未复核的数据写成人工金标；
- 把 Faithfulness 检测写成自动修正；
- 把 Reviewer 自评写成任务完成率；
- 没有真实 usage 轨迹却写 Token/成本下降；
- Checkpoint 实际退回内存却写持久化恢复成功；
- Rerank 降级后仍写 DashScope Rerank 结果。

## 15. 给执行 Agent 的完成定义

执行 Agent 只有在以下条件全部满足时才算完成：

- E1-E7 每个模块都有 runner、单测、原始结果和汇总报告；
- 数据集经过独立复核并冻结；
- 在线运行没有未解释的索引或模型降级；
- 所有报告使用一致 run_id 和 manifest；
- Bootstrap 结果能从 raw records 复算；
- `resume_claims.md` 中每个数字都链接到对应报告和原始结果；
- 对未达到门禁或环境不支持的部分明确写出限制，不补造数字。
