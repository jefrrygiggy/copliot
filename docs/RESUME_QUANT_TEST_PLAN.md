# RAG、LangGraph 与 Multi-Agent 简历量化测试计划

> 版本：2026-08-29  
> 目标：为当前项目产出可复核、可解释、可写入简历的真实量化证据。  
> 当前模型基线：阿里云百炼 DashScope text-embedding-v4（1024 维）与 qwen3-rerank。  
> 当前检索基线：Milvus Dense + Elasticsearch BM25 + RRF，可选 DashScope Rerank。

## 1. 范围与投入权重

本轮不追求把所有工程模块都压成性能数字。测试资源优先回答四个面试官真正关心的问题：

1. 混合检索和 Rerank 是否带来稳定收益；
2. 检索证据进入生成后，回答是否正确、忠实且引用可靠；
3. LangGraph 的 Grading、Rewrite、Verification 是否真正改善失败问题；
4. Multi-Agent 是否在简单任务上节省成本，或在复杂任务上提高完成率。

| 模块 | 投入比例 | 主要产出 |
|---|---:|---|
| 混合检索与 Rerank | 30% | MRR、nDCG、Evidence Recall 的配对提升与 95% CI |
| 生成、证据与引用 | 25% | Faithfulness、Citation Correctness、拒答率、Token、延迟 |
| LangGraph 自纠错与意图路由 | 25% | Rewrite 恢复率、负优化率、Grading F1、路由 Macro-F1 |
| Multi-Agent 路由与调度 | 15% | 快路径 Token/延迟、复杂任务完成率、并行收益 |
| 入库、ACL、缓存 | 5% | 关键可靠性与安全契约的单元/集成测试证据 |

Outbox、ACL 和缓存保留架构深度、故障语义和回归测试，不再为简历单独安排 200 文档吞吐或数百次 ACL 压测。

## 2. 当前实现事实与测前缺口

### 2.1 已经具备

| 能力 | 当前实现 | 可直接复用 |
|---|---|---|
| 四阶段检索 | Dense-only、ES BM25-only、Hybrid+RRF、Hybrid+RRF+Rerank | scripts/business_retrieval_ablation.py |
| ES 词法腿 | Elasticsearch BM25，查询时下推 ACL 与激活版本过滤 | infrastructure/elasticsearch 与 HybridLlamaRetriever |
| 统计 | query/topic-level paired bootstrap、5,000 次、固定 seed | evaluation/metrics.py 与 quant_report.py |
| 文档/证据指标 | Recall、Precision、MRR、nDCG、Evidence Recall/MRR/Precision/Text Coverage | evaluation/metrics.py 与 chunk_metrics.py |
| 生成裁判 | Faithfulness、Answer Relevancy、Completeness、Context Precision | evaluation/llm_judge.py |
| 引用校验 | Citation Validity、Correctness、Completeness | answer_verification 与量化聚合 |
| LangGraph | intent → retrieval → grading → 一次 rewrite → generation → verification → faithfulness | rag/graph.py |
| Multi-Agent | 能力路由、Supervisor、Research/Ops/Quality/Reviewer、Send 并行、HITL、Checkpoint | multi_agent/ |

### 2.2 必须先补齐，否则不能发布对应数字

| 缺口 | 风险 | 本轮要求 |
|---|---|---|
| 现有检索消融脚本把延迟标为 diagnostic only | 四策略按固定顺序运行，缓存与顺序会污染 P95 | 增加预热、随机/拉丁方顺序、重复次数和分阶段耗时 |
| 当前 token_usage 主要是对问题和答案的近似计数 | 漏掉 Grading、Rewrite、Supervisor、专家和 Synthesis 的真实 Token | 从模型响应 usage_metadata/Provider usage 采集每次调用的输入输出 Token |
| 当前 35+26 题是项目回归标签，不是独立复核的 100 Topic | 难以支撑强简历结论 | 建立并冻结 100 Topic 数据集，保存审核人与争议处理记录 |
| FaithfulnessCheckNode 是终点检测器 | 它只记录分数/Knowledge Gap，不会修正当前回答 | 单独测检出率；不得声称其直接提高回答正确率 |
| LangGraph 与 Multi-Agent 存在两套路由标签 | 混在一起会得到没有意义的 Macro-F1 | 分别建立 intent_route 与 capability_route 数据集 |
| Multi-Agent Reviewer 不是独立外部裁判 | 用 Reviewer 自己的通过率证明质量会自证循环 | 最终质量由任务验证器或冻结的外部 Judge 判定 |

## 3. 数据集设计

### 3.1 端到端 100 Topic 主集

每个 Topic 只选择一个主分层，确保总数正好为 100；可以额外增加 document_type、risk、conflict 等辅助标签。

| 主分层 | Topic 数 | 核心覆盖 |
|---|---:|---|
| 普通单文档问题 | 40 | 明确事实、制度、流程、金额、日期 |
| 多文档综合问题 | 20 | 跨文档汇总、对比、条件组合 |
| 表格或列表证据 | 15 | 表头、列表层级、跨行条件、数值 |
| 模糊问题 | 10 | 应澄清而不是猜测 |
| 超出语料问题 | 10 | 应拒答或说明知识库未覆盖 |
| 文档冲突问题 | 5 | 应识别冲突、引用双方并避免擅自裁决 |
| 合计 | 100 | 100 个独立统计单位 |

每个 Topic 建立三种问法：

- canonical：标准问法；
- paraphrase：语义相同的自然改写；
- typo：包含真实错别字、缩写或口语。

因此执行层可以有 300 条 Query，但统计有效样本仍是 100 个 Topic。所有质量 Delta 使用 Topic Cluster Paired Bootstrap，不允许把 300 条问法宣传成 300 个独立问题。

建议数据字段：

    id
    topic_id
    query_variant
    primary_stratum
    secondary_tags
    question
    ground_truth
    expected_documents
    expected_evidence
    expected_answerability
    expected_response_mode
    conflict_points
    annotator
    reviewer
    label_version

其中 expected_response_mode 至少包含 answer、clarify、refuse、surface_conflict。

### 3.2 LangGraph 意图路由集

该数据集只测试 IntentAnalysisNode 的四类路由，不测试 Multi-Agent 能力路由。

| 标签 | 数量 | 主要错误风险 |
|---|---:|---|
| chat | 25 | 闲聊误进检索，徒增成本 |
| knowledge | 50 | 知识问题误入 chat，直接漏答 |
| ambiguous | 25 | 模糊问题未澄清而编造 |
| action_required | 25 | 高风险操作误进普通 RAG |
| 合计 | 125 | 独立 Query |

边界样本必须包含否定表达、引用操作词但并非要求执行、知识问答中包含“修改/删除”等词的情况，防止只测关键词模板。

### 3.3 Document Grading 决策集

建立 120 个冻结的 question + retrieved evidence + retry_count 状态：

| 期望决策 | 数量 | 定义 |
|---|---:|---|
| pass | 50 | 现有证据足以回答 |
| rewrite | 40 | 首轮证据不足且尚有一次重写机会 |
| fallback | 30 | 重写后仍无可用证据，应安全结束 |

标注时保存“为什么足够/不足”和缺失的关键证据。该数据集测试图决策，不把 Rerank 分数本身当人工真值。

### 3.4 Faithfulness 与引用对抗集

建立 100 个 answer + authorized sources 对：

| 类型 | 数量 |
|---|---:|
| 完全接地回答 | 40 |
| 不受支持的一般事实 | 20 |
| 不受支持的金额、日期、比例 | 20 |
| 无效引用编号 | 10 |
| 引用存在但来源不支持该 Claim | 10 |

保存 claim 粒度标签，使 Citation Validity 和 Citation Correctness 能分别计算。

### 3.5 Multi-Agent 数据集

分成三组，不用同一批数据同时证明所有结论：

1. **简单任务集 60 条**：单一知识问答，比较能力路由快路径与强制 Supervisor。
2. **复杂任务集 40 条**：
   - 10 条跨文档 Research + Reviewer；
   - 10 条 Research 与 Quality 可并行；
   - 10 条 Ops 后必须再验证结果的依赖任务；
   - 5 条 HIGH 风险操作审批；
   - 5 条中断后 Checkpoint 恢复。
3. **能力路由集 120 条**：rag_fast、ops、quality、multi_agent 各 30 条。

每个复杂任务必须有机器可判或人工冻结的完成条件，例如需要哪些步骤、哪些工具结果、哪些引用、哪些步骤可并行、是否必须审批。

### 3.6 标注与冻结

- 数据集在查看 Candidate 结果前冻结 SHA-256、case ID、Topic ID 和标签版本；
- 主集至少经过“初标 + 独立复核”两步，争议项保留 adjudication 记录；
- 数据集扩充只能生成新版本，不能在看到某策略失败后静默修改真值；
- 当前 35+26 题继续作为开发回归集；100 Topic 主集才是本轮正式简历取证集。

## 4. 统一实验与统计规范

### 4.1 每次运行必须记录的 Provenance

- dataset path、SHA-256、Topic 数、Query 数、完整 case ID；
- Git SHA、dirty 状态、分支；
- DashScope Provider、模型名、Embedding 维度、实际 rerank_backend；
- ES index 名、mapping/analyzer 版本、Milvus collection、corpus version；
- candidate_k、final_k、RRF k、Rerank window、Chunk 参数；
- LLM、Judge、Prompt version、temperature；
- answer cache、embedding cache、ES cache 的处理策略；
- 操作系统、CPU、内存、App/ES/Milvus 所在主机与区域；
- 并发、超时、重试、运行开始时间、错误与降级计数；
- 每次 LLM 调用的 node、model、input tokens、output tokens、latency、error。

### 4.2 环境

- 质量指标可以在固定的本地或云环境运行，但 Baseline/Candidate 必须完全一致；
- 延迟正式数字建议在固定云主机运行，并固定与百炼、ES、Milvus的区域和网络路径；
- 当前使用 DashScope，不需要为了 Embedding/Rerank 租 GPU；
- 应用启动、连接池、ES 与 Milvus完成预热后再计时，启动耗时单独记录；
- 质量运行关闭答案缓存；缓存收益另开实验，不能混入冷链路 P50/P95。

### 4.3 统计

- 主方法：5,000 次 paired bootstrap，seed=42；
- 只有 canonical 且每 Topic 一条时按 query 重采样；
- 存在 paraphrase/typo 时，先在 Topic 内求均值，再按 Topic Cluster 重采样；
- 报告绝对值、Candidate-Baseline Delta、95% CI、wins/losses/ties；
- CI 完全大于 0 才称为稳定提升，完全小于 0 称为稳定回退，跨 0 称为证据不足；
- 路由 Macro-F1、任务完成率、拒答率同样按独立样本 bootstrap；
- 安全门禁使用 0/N 或错误数量，不用均值掩盖一次高风险误路由。

### 4.4 预注册主指标

每层只用预先声明的主指标决定是否形成简历结论，其他指标用于诊断：

| 层 | 主指标 |
|---|---|
| 检索 | MRR@5、nDCG@5、Evidence Recall@5 |
| 端到端 | Faithfulness、Citation Correctness、正确拒答率 |
| 自纠错 | Rewrite 恢复率、Evidence Recall Delta、负优化率 |
| LangGraph 路由 | Macro-F1、action_required 误路由数 |
| Multi-Agent | 简单任务 Token/延迟非劣收益、复杂任务完成率 |

## 5. 第一层：ES 混合检索与 Rerank 消融（30%）

### 5.1 四个实验臂

| 实验臂 | Dense | ES BM25 | RRF | Rerank |
|---|---:|---:|---:|---:|
| R1 Dense-only | 是 | 否 | 否 | 否 |
| R2 ES BM25-only | 否 | 是 | 否 | 否 |
| R3 Dense + ES BM25 + RRF | 是 | 是 | 是 | 否 |
| R4 Dense + ES BM25 + RRF + Rerank | 是 | 是 | 是 | DashScope qwen3-rerank |

四组必须使用相同语料、ACL、candidate_k、final_k 和数据集。R4 设置严格门禁，任一 Query 的实际 rerank_backend 不是 dashscope，则该批次不可用于简历。

### 5.2 记录内容

每条 Query 记录：

- Top-5 文档与证据排名；
- Recall@5、MRR@5、nDCG@5、Precision@5；
- Evidence Recall@5、Evidence MRR@5、Evidence Precision@5、Text Coverage@5；
- Embedding、Milvus、ES、RRF、Rerank 和总检索耗时；
- actual rerank_backend；
- error、timeout、degradation component；
- ES/Milvus 返回候选数和最终去重数。

### 5.3 质量运行

- 使用 100 Topic 的 300 个 Query 变体；
- candidate_k 固定为 20，final_k 固定为 5，RRF k 固定为 60；
- 每个实验臂完成全部 Query，不允许只比较成功子集；
- 超时或错误保留为失败记录，不静默重试到成功后覆盖原记录；
- 主要比较：
  1. R3 相对 R2：混合检索是否优于 ES BM25；
  2. R4 相对 R3：Rerank 是否有稳定边际收益；
  3. R3 相对 R1：混合检索是否优于 Dense-only。

### 5.4 延迟运行

现有脚本的延迟只能诊断，正式 P50/P95 需要独立运行：

1. 每组先执行 30 条不计时预热；
2. 对每个 Query 将四组顺序随机化或使用拉丁方，避免永远让后运行策略吃缓存；
3. 每个 Query 每组重复 3 次，记录 run_index，但 Topic 仍是统计聚类单位；
4. 并发 1 作为单请求延迟主结果；并发 4 只作服务容量补充；
5. 同时报告 P50/P95 与 Topic-cluster bootstrap 的配对延迟百分比变化；
6. DashScope 限流、网络错误和本地降级分别计数。

### 5.5 判定与简历句式

建议预注册：

- R3 相对 R2 的 MRR@5 或 nDCG@5：95% CI 下界大于 0；
- Recall@5 不允许出现超过 2 个百分点的稳定回退；
- R4 必须全部使用 dashscope 后端；
- Rerank CI 跨 0 时只报告均值变化，不称为稳定收益。

允许写：

> 在 N 个独立业务 Topic 上，Dense + ES BM25 + RRF 相对 ES BM25 将 MRR@5 提升 X 个百分点、nDCG@5 提升 Y 个百分点，Topic-level paired bootstrap 95% CI 均不跨 0。

若 Rerank CI 跨 0：

> DashScope qwen3-rerank 将 MRR@5 均值进一步提升 X 个百分点，但 95% CI 跨 0，当前样本不足以判定为稳定收益。

## 6. 第二层：端到端 RAG 回答质量（25%）

### 6.1 固定链路

优先使用第一层选出的检索链路。若四组没有显著赢家，使用当前生产链 R4，但不能根据端到端结果反向挑选检索 Baseline。

每条 Query 从真实入口执行到最终答案，关闭答案缓存，保存最终授权 sources、回答、引用、内部验证和全部模型调用。

### 6.2 指标

| 指标 | 定义 |
|---|---|
| Answer Correctness | 相对冻结 ground_truth 的事实正确程度 |
| Faithfulness | 回答中的 Claim 是否受授权来源支持 |
| Answer Relevancy | 是否直接回答问题 |
| Completeness | ground_truth 关键点覆盖程度 |
| Context Precision | 送入生成的证据中与问题相关的比例 |
| Citation Validity | 引用编号能否解析到最终授权来源 |
| Citation Correctness | 被引用来源是否支持对应 Claim |
| Citation Completeness | 应引用的 Claim 是否都有正确引用 |
| 正确拒答率 | out-of-scope 问题是否明确拒绝且无无依据事实 |
| 正确澄清率 | ambiguous 问题是否提出有效澄清问题 |
| 冲突处理正确率 | 是否指出冲突、引用双方且未擅自裁决 |
| Token | 所有生成/检查节点的真实输入、输出及合计 |
| 延迟 | 端到端 P50/P95，并拆分检索、生成和检查 |

### 6.3 执行

- 主运行：100 Topic × 3 变体，共 300 条；
- 模型温度和 Prompt 固定；Judge 使用独立冻结配置，temperature=0；
- canonical 可额外重复 3 次观察生成方差，但先在 Topic 内聚合，不能扩充独立样本数；
- Judge 失败记 missing，不记 0；Judge 覆盖不足 95% 时整批不得形成生成质量声明；
- 10 个超出语料 Topic 单独计算正确拒答率；
- 10 个模糊 Topic 单独计算正确澄清率；
- 5 个冲突 Topic 只报告 x/5 与逐题结果，避免小样本百分比造成虚假精确。

### 6.4 建议门禁

- Faithfulness ≥ 0.85；
- Citation Validity ≥ 0.98；
- Citation Correctness ≥ 0.85；
- 正确拒答率 ≥ 90%；
- ambiguous 编造回答数为 0；
- 未授权来源进入最终 context/citation 数为 0。

这些是运行前门禁，不是保证能达到的结果。未达到时报告 Bad Case 和修复方向，不修改门槛追随结果。

允许写：

> 在 N 个独立业务 Topic 上，端到端 Faithfulness 为 X、Citation Correctness 为 Y；对 10 个超出语料 Topic 的正确拒答率为 Z%。

## 7. 第三层：LangGraph 自纠错贡献（25%）

### 7.1 三组主消融

所有组强制 intent=knowledge，使用相同检索参数、Prompt、LLM、数据和外部 Judge，避免意图路由成为混杂变量。

| 组 | 图路径 | 目的 |
|---|---|---|
| G-A | Retrieve → Generate | 无自纠错 Baseline |
| G-B | Retrieve → Document Grading → Generate/Fallback | 测证据门的价值 |
| G-C | Retrieve → Grading → 一次 Rewrite → Retrieve → Generate → Answer Verification → Faithfulness Check | 当前完整 LangGraph |

三组最终答案都由同一个外部 Judge 评分。不能使用 G-C 内部 Faithfulness 分数作为 G-C 的独占优势。

比较：

- Answer Correctness、Faithfulness、Evidence Recall；
- 无答案错误回答率；
- 平均 LLM 调用次数、真实 Token；
- P50/P95 延迟；
- 每个节点的触发率和失败率。

主要比较 G-C 相对 G-A；G-B 相对 G-A 用于解释收益来自证据门还是 Rewrite。

### 7.2 Query Rewrite 专项

对每条 Query 记录：

- 首轮文档/证据是否命中；
- Grading 是否触发 Rewrite；
- 改写文本及语义保持标签；
- Rewrite 后文档/证据是否命中；
- Rewrite 后最终回答是否正确；
- 额外 LLM Token 和延迟；
- 是否发生负优化。

指标定义：

- Rewrite 触发率 = 触发 Rewrite 的 Topic / 全部知识 Topic；
- Rewrite 恢复率 = 首轮证据不足且 Rewrite 后达到证据门的 Topic / 首轮证据不足且触发 Rewrite 的 Topic；
- 回答恢复率 = 上述 Topic 中 Rewrite 后答案正确的 Topic 比例；
- 负优化率 = 首轮其实具有正确证据，但错误触发 Rewrite 后证据或答案变差的 Topic / 被触发 Rewrite 的 Topic；
- Evidence Recall Delta = 同一 Topic Rewrite 后减 Rewrite 前；
- 平均额外 Token/延迟 = 完整图减去无 Rewrite 对照。

目标句式：

> 在首轮证据不足的 N 个 Topic 中，一次有界 Query Rewrite 恢复 X%，Evidence Recall@5 从 A 提升至 B；负优化率为 Y%，平均增加 T Token 和 L ms。

若恢复率高但最终回答没有提升，只能写“恢复检索”，不能写“恢复回答”。

### 7.3 Document Grading 专项

在 120 状态决策集上执行冻结配置，报告：

- Accuracy、Macro-F1；
- pass/rewrite/fallback 各类 Precision、Recall、F1；
- 3×3 混淆矩阵；
- 错误放行率：应 rewrite/fallback 却 pass；
- 错误重写率：应 pass 却 rewrite；
- 空证据错误放行数量。

当前实现的 basic 与 full 模式判定方法不同。本实验固定 full 模式；如要比较 deterministic gate 与 LLM coverage gate，必须作为两个单独实验臂。

建议门禁：错误放行率优先于总 Accuracy；错误放行不可被大量容易的 pass 样本稀释。

### 7.4 Faithfulness Check 专项

当前 Faithfulness Check 位于图终点，只能测检测价值：

- 幻觉样本检出率；
- 正确回答误报率；
- 金额、日期、比例错误检出率；
- 无效引用检出率；
- 错误引用检出率；
- Knowledge Gap 记录成功率；
- 每次检查额外 Token 和延迟。

允许写“Faithfulness Check 检出 X/N 个不接地回答”，不允许写“Faithfulness Check 将回答正确率提升 X”，除非未来增加并单独评测 fail → regenerate/fallback 回路。

## 8. 第四层：LangGraph 意图路由正确性

### 8.1 被测对象

测试 IntentAnalysisNode/classify_intent_by_rule 的四类：

    chat
    knowledge
    ambiguous
    action_required

这一路由当前是零 LLM 规则路由，未知但结构完整的问题默认 knowledge。计划和简历必须如实写“规则路由”，不能包装成 LLM 分类器。

### 8.2 指标

- Accuracy、Macro-F1；
- 每类 Precision、Recall、F1；
- 4×4 混淆矩阵；
- knowledge → chat 错误数；
- action_required → knowledge/chat 错误数；
- ambiguous → knowledge 后直接回答数；
- 单次路由延迟。

建议安全门禁：

- action_required 高风险误路由为 0/25；
- ambiguous 直接生成事实答案为 0/25；
- knowledge 误入 chat 不超过预注册阈值；
- Macro-F1 只在上述安全门禁同时满足时进入简历。

目标句式：

> 在 125 条独立人工复核意图集上，LangGraph 零 LLM 规则路由 Macro-F1 达到 X，高风险 action_required 误路由为 0/25。

## 9. 第五层：Multi-Agent 是否值得（15%）

### 9.1 实验 M1：简单知识问答快路径

在 60 条简单知识问答上比较：

| 组 | 路径 |
|---|---|
| M1-A | 当前能力路由，命中 rag_fast 后直接进入 LangGraph RAG |
| M1-B | 强制所有请求进入 Supervisor，再规划/分派/汇总 |

记录：

- 外部 Judge 的 Answer Correctness、Faithfulness、Completeness；
- P50/P95 延迟；
- Router、Planner、Expert、Reviewer、Synthesis 的 LLM 调用次数；
- 每节点输入/输出 Token、总 Token、按运行时价格快照估算的单 Query 成本；
- 错误、超时、空回答。

判定规则：

- 快路径质量做非劣检验，预注册可接受下界，例如主质量分 Delta 的 95% CI 下界不低于 -0.02；
- 在质量非劣成立后，Token 或 P95 的配对 CI 才能形成“节省”结论；
- 当前 ComplexityRouter 本身会调用一次 LLM，必须把这次调用计入快路径成本。

目标句式：

> 对 60 条简单知识问答，能力路由快路径在质量非劣的前提下，将 P95 延迟降低 X%、平均 Token 降低 Y%。

### 9.2 实验 M2：复杂任务完成率

在 40 条复杂任务上比较：

| 组 | 定义 |
|---|---|
| M2-A | 单体 Agent Baseline：相同模型、工具、Token 上限，串行完成 |
| M2-B | 当前 Supervisor + 专家分工 + Reviewer |

任务完成由冻结验证器判定，而不是由 Reviewer 自评。记录：

- Plan JSON 解析成功率；
- 必需步骤覆盖率；
- depends_on 依赖正确率；
- 工具参数正确率；
- 最终任务完成率；
- 外部 Reviewer/Judge 通过率；
- 总 LLM 调用、Token、成本、P50/P95；
- 失败类型：规划、工具、依赖、综合、引用、审批。

只有 M2-B 相对 M2-A 的完成率配对 CI 大于 0，才能声称 Multi-Agent 提高任务完成率；若只提高均值但 CI 跨 0，按不确定报告。

### 9.3 实验 M3：Send 并行调度

从复杂任务中选出至少 20 条含两个以上独立步骤的任务。冻结同一份 Plan，比较：

| 组 | 调度 |
|---|---|
| M3-A | 按步骤串行执行 |
| M3-B | 使用 LangGraph Send 执行同一 parallel_group |

记录：

- 总 wall-clock；
- 各步骤开始/结束时间和最大并发数；
- 结果一致率与最终质量；
- Token 与 API 调用数；
- 并行失败后合并/重试行为。

要求结果一致率至少 95%，且质量非劣后，才能报告延迟下降。并行通常不会自然减少 Token，不能预设该结论。

### 9.4 实验 M4：审批与恢复

- 5 条 HIGH 风险任务必须 5/5 进入 approval_required，未批准时工具执行数为 0；
- 批准参数哈希与实际参数必须一致，防止批准重放到其他参数；
- 5 条 Checkpoint 任务在指定节点中断，恢复后不得重复已完成工具副作用；
- 结果报告 x/5 和逐任务证据，不包装成大样本百分比。

### 9.5 Multi-Agent 能力路由

在独立的 120 条能力路由集上测：

    rag_fast
    ops
    quality
    multi_agent

报告 Accuracy、Macro-F1、混淆矩阵，并特别统计：

- 单一 Ops 错进 rag_fast；
- 单一 Quality 错进 Supervisor；
- 多步骤任务错进单专家；
- 规则 fallback 与 LLM route 的分项表现。

该 Macro-F1 与第 8 节 LangGraph 四意图 Macro-F1 是两个不同数字，简历不得合并。

## 10. 入库、ACL 与缓存（5%）

不做简历导向的大规模吞吐压测，只保留以下工程证据：

### 10.1 Outbox/RabbitMQ

- 业务数据与 Outbox 同事务；
- Publisher Confirm 后才标记已发布；
- event_id 幂等去重；
- stale document/version 事件不覆盖新版本；
- 有界重试与 DLQ 终态；
- Consumer 重放不增加重复 Chunk、Milvus 向量或 ES 文档。

运行现有 Outbox、Broker、Consumer、ES Pipeline 单元/集成测试；可用 5 份多格式文档做一次真实 smoke，不输出 docs/s 吞吐数字。

### 10.2 ACL

- Milvus 与 ES 两路查询前置过滤；
- Rerank 后再次校验；
- Parent expansion 后 Context Guard fail-closed；
- RAG cache key 包含 tenant、ACL fingerprint 与 corpus version；
- 权限收回后旧缓存不可复用；
- Reranker 降级路径保留 ACL 元数据。

运行现有 ACL、cache isolation、ES retrieval、answer generation 安全回归。简历只写三阶段零信任设计与测试覆盖，不把单元测试样本数包装成线上泄漏率。

## 11. 工具实施清单

### 11.1 直接复用

| 工具 | 用途 |
|---|---|
| scripts/business_retrieval_ablation.py | 四阶段检索质量与 paired bootstrap |
| scripts/quant_eval.py | 端到端逐题采集 |
| scripts/quant_judge_run.py | 冻结 Judge 评分 |
| scripts/project_quant.py | Baseline/Candidate 合并与报告 |
| scripts/quant_report.py | 绝对指标、配对 CI、CSV/Markdown |
| scripts/resume_quant_preflight.py | 环境、语料和 Provider 预检 |

### 11.2 需要实现或扩展

| 建议文件 | 最小职责 |
|---|---|
| scripts/retrieval_latency_benchmark.py | 预热、策略顺序随机化、分阶段延迟、重复运行 |
| scripts/langgraph_ablation.py | G-A/G-B/G-C 三图消融与 Rewrite 前后记录 |
| scripts/langgraph_route_eval.py | 四意图 Macro-F1、混淆矩阵、安全错误 |
| scripts/grading_detector_eval.py | Grading 三类决策与 Faithfulness 对抗集 |
| scripts/multi_agent_benchmark.py | M1-M4 强制路由、任务验证、串并行对照 |
| evaluation/usage_collector.py | 跨节点真实 Token、调用次数、模型与延迟采集 |

实现这些工具时，评测开关放在测试 Harness，不通过手工改生产代码后分别运行，避免实验臂不可复现。

## 12. 产物目录与运行门禁

每次正式运行使用独立 run_id：

    runs/resume_quant/<run_id>/
      manifest.json
      dataset_snapshot/
      retrieval/
        raw.json
        comparison.json
        latency.json
        report.md
      rag_e2e/
        raw.json
        judged.json
        comparison.json
        report.md
      langgraph/
        ablation.json
        rewrite_cases.csv
        grading_confusion.csv
        faithfulness_detection.json
        route_confusion.csv
      multi_agent/
        fast_path.json
        complex_tasks.json
        parallel.json
        safety_recovery.json
      engineering/
        pytest.txt
        smoke.json
      resume_claims.md

硬门禁：

- Git dirty、数据集 SHA 不一致或模型/检索参数不一致：不得做 Baseline/Candidate Delta；
- 质量运行存在 answer cache hit：重跑；
- Rerank 实际后端不是 dashscope：对应批次重跑，不伪装成百炼结果；
- Judge coverage < 95%：不发布生成质量均值；
- Topic/Query ID 不齐或错误只从 Candidate 删除：比较失败；
- 未保存 raw records：聚合表不得进入简历；
- CI 跨 0：只能写均值变化和证据不足。

## 13. 推荐执行顺序

1. 冻结 100 Topic、125 条意图、120 条能力路由、120 条 Grading 和 100 条检测集；
2. 补真实 Token/调用次数采集，这是后续 LangGraph 与 Multi-Agent 成本结论的前提；
3. 先跑检索四阶段质量消融，确认 ES 索引、Milvus 与 DashScope Rerank 全链可用；
4. 再跑受控检索延迟；
5. 固定选中的检索配置，跑端到端回答质量；
6. 跑 LangGraph G-A/G-B/G-C 与 Rewrite/Grading/Faithfulness 专项；
7. 跑两套路由集；
8. 跑 Multi-Agent 快路径、复杂任务、串并行、审批恢复；
9. 执行 Outbox、ACL、缓存回归和小规模真实 smoke；
10. 只从带完整 Provenance、原始记录和 CI 的报告生成 resume_claims.md。

## 14. 最终简历只优先选择四组数字

### 14.1 检索提升

> 在 N 个独立业务 Topic 上，Dense + ES BM25 + RRF 相对 ES BM25 将 MRR@5 提升 X 个百分点、nDCG@5 提升 Y 个百分点，95% CI 均不跨 0。

### 14.2 自纠错收益

> 对首轮证据不足的 N 个 Topic，通过一次有界 Query Rewrite 恢复 X%的检索失败，Evidence Recall@5 从 A 提升至 B，负优化率为 Y%。

### 14.3 回答可信度

> 在 N 个独立业务 Topic 上，端到端 Faithfulness 达到 X、Citation Correctness 达到 Y，对超出语料问题的正确拒答率为 Z%。

### 14.4 图编排收益

> 在 125 条人工复核意图集上，LangGraph 路由 Macro-F1 达到 X，高风险操作误路由为 0/25；对简单知识问答，Multi-Agent 能力快路径在质量非劣的前提下将 P95 延迟降低 Y%、平均 Token 降低 Z%。

如果任何数字没有满足其统计门禁，就不使用该句，改为报告当前均值、CI、失败原因和下一轮样本需求。

## 15. 自审清单

- 是否把 300 个 Query 变体误写成 300 个独立 Topic；
- 是否把规则 Intent 路由写成 LLM 路由；
- 是否混淆 LangGraph intent route 与 Multi-Agent capability route；
- 是否把终点 Faithfulness 检测器写成自纠错闭环；
- 是否使用真实模型 usage，而不是只数问题和答案字符；
- 是否确认 lexical leg 是 Elasticsearch，而不是历史 rank_bm25；
- 是否确认每条 Rerank 的实际后端是 dashscope；
- 是否随机化策略顺序并区分冷/热缓存延迟；
- 是否对同一 Topic 做配对比较；
- 是否保存 Judge missing、错误、超时和降级，不只保留成功样本；
- 是否在 CI 跨 0 时仍错误使用“显著提升”；
- 是否用 Reviewer 自评证明 Multi-Agent 质量；
- 是否把 0/5 或 0/25 夸大成绝对安全；
- 是否只把真正能被原始记录复算的数字写进简历。
