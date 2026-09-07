# 简历量化：首轮分层评测与自审结论

日期：2026-08-27（Asia/Shanghai）

## 1. 结论先行

本轮已经形成一条可执行的分层评测链路，覆盖文档级 IR、证据级检索、生成质量、
回答校验、延迟与 Token，并记录数据集哈希、模型、Git、缓存、检索参数、执行参数和
实际 Reranker 后端。当前结果适合作为**项目绝对基线**；只有公开 T2Retrieval 抽样的
Dense-only 与完整检索管线差值经过 query-level paired bootstrap，可以表述为“提升”。

当前最明确的产品短板是：文档通常能找到，但返回上下文仍偏冗余，且引用覆盖和答案
完整性低于文档召回。证据级测试还定位到一个 PDF 案例：命中了正确文档，却没有把
熔断阈值与半开探测段排进 Top-5。

## 2. 本轮测试口径

| 层级 | 数据/样本 | 口径 | 关键门禁 |
|---|---:|---|---|
| 公开检索对照 | T2Retrieval dev 全语料 118,605 文档；固定 seed=42 抽 100/22,812 查询 | Dense、BM25、RRF、RRF+Rerank；5,000 次 query-level paired bootstrap | 固定 revision、样本指纹和预处理；不冒充官方/全查询成绩 |
| 项目文档级与生成级 | `golden_dataset.jsonl`，35 题；33 题有文档 qrels | Recall/MRR/NDCG/Precision@5；Judge v4 四维；回答校验 | 冷缓存、并发 2、单题 180s、35/35 成功、实际 Reranker 全为 DashScope |
| 项目证据级 | `chunking_dataset.jsonl`，26 题，全部有稳定证据定位 | 文档 IR + Evidence Recall/MRR/Precision/Text Coverage@5 | 冷缓存、并发 2、单题 180s、26/26 成功、实际 Reranker 全为 DashScope |
| ACL 回归 | 安全、租户、缓存 ACL、最终上下文防线等测试 | 测试通过数 | 125/125；这不是线上泄露率压测 |
| 异步入库诊断 | TXT/MD/DOCX/PDF 小样本 | ACK、严格可见时间、MySQL 子块与 Milvus 向量一致性 | `INDEXED` 后继续等待 ID 集合一致，避免最终一致性竞态 |

项目问答模型为 `mimo-v2.5`，Embedding 为 DashScope `text-embedding-v4` 1024 维，
Reranker 为 DashScope `qwen3-rerank`。项目测试时 Git HEAD 为
`525fb470f75491cee64d4d8413108270c2f3dab9`，工作区为 dirty，因此可验证原始证据，
但还不能宣称可由该 Git SHA 严格重现全部结果。

## 3. 可登记的量化结果

### 3.1 项目 35 题绝对基线

| 指标 | 结果 | 解释 |
|---|---:|---|
| 文档 Recall@5 | 0.990 | 33 个带文档真值的问题 |
| 文档 MRR@5 / nDCG@5 | 0.939 / 0.932 | 正确文档通常位于靠前位置 |
| 文档 Precision@5 | 0.242 | 稀疏 qrel 下理论上限为 41/165=0.2485；实际达到该上限的 97.6%，不能解释为 75.8% 真实噪声 |
| Judge Faithfulness | 0.989 | 35/35 已评；Judge=`mimo-v2.5`、temperature=0、prompt v4 |
| Answer Relevancy / Completeness | 0.971 / 0.824 | 相关性高，完整性仍有提升空间 |
| Context Precision | 0.554 | 当前最明显的生成上游短板 |
| 内置校验 pass / warn / fail / none | 32 / 2 / 0 / 1 | pass rate 0.914；`none` 为无需文档的澄清控制流 |
| Grounded Ratio / Citation Coverage | 0.835 / 0.434 | 引用覆盖明显低于事实接地比例 |
| Token | 12,757，总计 364.5/题 | 35 题冷缓存标准策略 |
| 延迟 P50 / P95 / Max | 16.85s / 44.48s / 147.37s | 开发机、并发 2、n=35；仅作诊断，不作生产 SLA |

说明：`eval-031` 的 Judge 把一个有来源支持、但超出问题范围的“20% 时立即回滚”同时
计入忠实度扣分，自动分数中存在 1/35 的可疑判断；没有人工改分。

### 3.2 项目 26 题证据级基线

| 指标 | 结果 |
|---|---:|
| 文档 Recall@5 / MRR@5 / nDCG@5 | 1.000 / 0.981 / 0.986 |
| Evidence Recall@5 | 0.962 |
| Evidence MRR@5 | 0.923 |
| Evidence Precision@5 | 0.246 |
| Evidence Text Coverage@5 | 0.962 |
| DOCX / MD / TXT Evidence Recall@5 | 1.000 / 1.000 / 1.000 |
| PDF Evidence Recall@5 | 0.857（7 题） |

唯一证据漏召回为 `chunk-024`：API 网关文档已命中，但熔断条件与半开探测证据未进入
Top-5。这一问题应优先从 PDF 标题/段落定位、父块扩展和 Reranker 排序检查。

### 3.3 有配对置信区间的公开检索差值

固定 100 查询抽样上，Dense-only 到 Hybrid+RRF+Qwen3-Rerank：

| 指标 | Dense | 完整管线 | 配对差值 | 95% CI |
|---|---:|---:|---:|---:|
| Recall@5 | 0.678363 | 0.718271 | +0.039908 | [0.010356, 0.073145] |
| MRR@5 | 0.876500 | 0.932500 | +0.056000 | [0.013500, 0.100833] |
| nDCG@5 | 0.804786 | 0.862904 | +0.058119 | [0.023501, 0.095676] |

以上区间为 5,000 次 query-level paired bootstrap、seed=42。Recall@10 的区间跨 0，
不能宣称该项有明确提升；RRF 未重排版本的 Recall@5 也不优于 Dense。完整限制见
[`T2_RETRIEVAL.md`](./T2_RETRIEVAL.md)。

### 3.4 项目业务集四阶段检索消融

同一 35 题业务集（33 题含文档 qrel）上，Dense-only / BM25-only / Hybrid+RRF /
Hybrid+RRF+Qwen3-Rerank 均 35/35 成功。相对 BM25-only，Hybrid+RRF 的 MRR@5 提升
`+0.0818`，95% CI `[+0.0162,+0.1566]`；nDCG@5 提升 `+0.0674`，95% CI
`[+0.0139,+0.1245]`，两项区间均不跨 0。RRF→Rerank 的 Recall/MRR/nDCG 差值区间均跨 0，
不能宣称 Rerank 对文档级 IR 有显著提升。完整结果与限制见
[`BUSINESS_RETRIEVAL_ABLATION.md`](./BUSINESS_RETRIEVAL_ABLATION.md)。

## 4. 入库与 ACL：当前只能写工程能力，不能写夸张效果

ACL、安全边界和异步入库相关回归分别为 125/125 和 98 passed、1 个显式 opt-in live
skip。它们证明测试覆盖与关键不变量通过，不等价于“线上 0 泄露”。正式 ACL 数字仍需
至少 2 租户、3 部门、多角色、显式拒绝文档和 360+ principal-query 对的在线矩阵。

20 文档、四格式、并发 4 的入库诊断中，上传 ACK P50/P95 为 190.2/263.4ms；初次严格
检查 19/20 成功，剩余 DOCX 在状态已为 `INDEXED` 时 Milvus 尚不可见，约 29 秒后才与
MySQL 的 2 个子块一致。修正 runner 后，4 格式校准为 4/4 严格一致，但受 PDF 串行消费
影响，严格可见 P95 约 59.3s。由于样本小、顺序不随机且格式大小不平衡，这些数字只作
瓶颈诊断，不能写为稳定吞吐或生产 P95。

## 5. 自审发现与已加防线

1. 原始 `eval-003` 问“准备材料”，标准答案却标注“入职当天事项”；已修正问题并更换
   数据集哈希后全量重跑。
2. Judge v1 只查看前 5 个来源且每段截断 500 字，曾把后序引用误判为不忠实；v3 扩展
   到最多 15 个来源、单段 4,000 字、总计 24,000 字。
3. Judge v3 把正确的越界拒答判为相关性 0，把无检索的正确澄清判为忠实度/上下文精度
   0；v4 引入期望控制流语义并回归验证。
4. 一次 35 题运行中，上游生成服务连续失败，系统返回固定兜底文案；旧 runner 会把它
   当正常结果。现已把生成异常写入元数据，并增加 `--require-success` 门禁。
5. 配置显示 `qwen3-rerank` 不等于实际一定执行该后端。现为每条来源记录
   `rerank_backend`，并增加 `--require-rerank-backend dashscope`，拒绝静默降级批次。
6. 普通 `redis:7-alpine` 不支持 `FT._LIST`；LangGraph checkpoint 当前回退进程内存，
   不能宣称已验证 Redis 持久化断点恢复。
7. 仅看四策略单次均值无法回答融合/Rerank 的边际贡献；已增加业务集逐题 paired bootstrap、
   相邻阶段比较，以及 `topic_id` 重复时自动切换的 topic-cluster bootstrap。
8. 原 `citation_coverage` 只判断句子有没有 `[N]`，可能被无效引用刷高；V2 拆为 coverage、
   validity、correctness、completeness，并校验引用编号与指定 post-ACL 来源的支持关系。

## 6. 当前建议的简历表述

可以写：

> 建立覆盖文档级 IR、证据级检索、LLM-as-Judge 生成质量、引用校验、延迟与 Token 的
> 分层评测流水线，固化数据集/模型/Git/缓存/检索参数及运行时后端；项目业务集达到
> 文档 Recall@5 99.0%、证据 Recall@5 96.2%，35 题 Judge 忠实度 98.9%。

> 在 T2Retrieval dev 118,605 文档、固定 100 查询抽样上，通过 5,000 次 query-level
> paired bootstrap 验证 Hybrid+RRF+Qwen3-Rerank 相对 Dense-only 的 Recall@5 提升
> 3.99 个百分点（95% CI [1.04, 7.31]），避免仅凭单次均值判断优化。

> 在 35 题项目业务回归集（33 题含文档 qrel）上执行 Dense/BM25/RRF/Rerank 四阶段消融；
> Hybrid+RRF 相对 BM25-only 将 MRR@5 提升 8.18 个百分点（95% CI 1.62～15.66），
> nDCG@5 提升 6.74 个百分点（95% CI 1.39～12.45）。

面试中必须主动补充：第一条是当前项目小规模业务集绝对基线；第二条是固定抽样而非
官方 MTEB 全量结果；工作区 dirty，需在 clean commit 上复跑才能达到强可复现口径。

暂时不要写：生产 P95/吞吐提升、ACL 0 泄露、本地 BGE Reranker、Redis checkpoint
恢复成功、官方 MTEB 成绩，或“RRF 单独优于 Dense”。

## 7. 下一轮优先级

1. 已完成当前 35 题业务检索四阶段 paired bootstrap；下一步扩到 150～200 题，补全 Top-20
   qrel pooling，并加入 canonical/paraphrase/typo/ambiguous 变体后按 topic cluster 重采样。
2. 修复 `chunk-024`，并加入同类 PDF 熔断/阈值证据题，确认不是单题过拟合。
3. 建立 360+ 在线 ACL principal-query 矩阵，统计 unauthorized source/citation/answer
   leakage，目标三者均为 0。
4. 随机化格式顺序并把入库样本扩大到至少 200，分别报告 ACK、status-ready、
   index-visible、失败率和各格式分位数。
5. 使用带 RediSearch 的 Redis 镜像后做 consumer/dispatcher/应用进程故障注入，验证
   checkpoint 与消息链路恢复。

## 8. 证据与完整性

| 证据 | SHA-256 |
|---|---|
| `runs/resume_quant/20260827T015600/environment_final.json` | `9478AC05B92CF0D21756CF1AA570169D3F2A5037944831FCDAE1B40C62170FB6` |
| `runs/resume_quant/20260827T015600/rag_golden_v4_pass/current.json` | `1D380326A2804A0E462FE122C18E729C92506F7198A2D7A2FE818C45797EDFA1` |
| `runs/resume_quant/20260827T015600/rag_golden_v4_pass/judged.json` | `B6AED07E442B0230942BFAC494882EE755E94D2BE76A5676A46C47AF09B18DB6` |
| `runs/resume_quant/20260827T015600/rag_evidence/current.json` | `06A091BB40370C688FB3AF88A1D107F146E81796175E5997AC4DC827CB9DD7B0` |
| `runs/resume_quant/20260827T203600/business_ablation_full_v2.json` | `47D6D989C86453B6798D375C455EC0C974F582A784DA4F81AE3606D105D13DF2` |
| `runs/resume_quant/20260826T121149Z/acl_regression.junit.xml` | `DC6627E59BC727FB7BC9F08DA9334BF38AABEC43C6636A9182820F0C6FB0B318` |
| `runs/resume_quant/20260826T121149Z/pipeline_regression.junit.xml` | `28B32893CB2E98CC3E37A54F18A1E7D62280315F235FC32ACFBB28DACD109C5D` |
| `runs/resume_quant/20260826T121149Z/pipeline_20_c4_rerun.json` | `783B74733BF46E095ADCA6F768B6CEB831B8F55DA21666ED0780D47ED2850FE0` |
| `runs/resume_quant/20260826T121149Z/pipeline_4_c4_settle.json` | `0485B7E6528A907FB1DFDA4E1D3CEE1EB61CB570778033BE0FEAFBEF8C0614F1` |
| `runs/resume_quant/20260827T015600/cleanup_executed.json` | `EE67F3770DD8B74E64ECF71F4F3B7A11A2FD89943B97EF9A579B3075947C635F` |

本轮创建的 46 个 `resume-quant-` 前缀基准文档已通过 API 软删除，关联 MinIO 对象已由
删除流程移除；二次查询该前缀为 0。评测结果文件保留在 `.gitignore` 的 `runs/` 下。
