# 业务集检索四阶段消融（2026-08-27）

## 结论

在项目维护的 35 题业务回归集上，四种检索策略均 35/35 成功；其中 33 题带文档真值，另 2 题为
out-of-scope/no-answer。以逐题配对、5,000 次 percentile bootstrap（seed=42）评估策略差值：

| 策略 | Recall@5 | Precision@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| Dense-only | 0.949 | 0.224 | 0.869 | 0.869 |
| BM25-only | 0.929 | 0.224 | 0.823 | 0.837 |
| Hybrid+RRF | 0.975 | 0.236 | 0.905 | 0.905 |
| Hybrid+RRF+Qwen3-Rerank | 0.960 | 0.230 | 0.939 | 0.917 |

相对 BM25-only，Hybrid+RRF 的 MRR@5 提升 `+0.0818`，95% CI `[+0.0162,+0.1566]`；
nDCG@5 提升 `+0.0674`，95% CI `[+0.0139,+0.1245]`。这两项区间不跨 0，可作为本次业务集上
“融合改善首个相关文档排序与整体排序”的证据。Recall@5 提升 `+0.0455`，但 CI `[0,+0.1212]`
触及 0，判定不确定。

Hybrid+RRF → 加 Rerank 后，Recall@5 `-0.0152`（CI `[-0.0455,0]`）、MRR@5 `+0.0343`
（CI `[-0.0455,+0.1202]`）、nDCG@5 `+0.0125`（CI `[-0.0461,+0.0797]`），均不能证明显著改善。
Rerank 的价值还应结合证据级 Context Precision 与生成质量评测，不能只凭这 33 个文档 qrel 下结论。

## 改写与错别字鲁棒性烟测

另以 4 个业务 topic 各构造 canonical/paraphrase/typo 三种问法，共 12 条查询。四路均 12/12 成功；
完整链路的 Recall@5/MRR@5/nDCG@5 为 `0.944/0.958/0.920`。按问法拆分后：

| 问法 | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|
| canonical | 0.917 | 0.875 | 0.828 |
| paraphrase | 1.000 | 1.000 | 1.000 |
| typo | 0.917 | 1.000 | 0.931 |

相同 topic 下的三种问法不是独立样本，因此差值使用 topic-cluster bootstrap，而不是把 12 条都当作独立
query。完整链路相对 Hybrid+RRF 的 MRR@5 为 `+0.0417`，95% CI `[-0.1250,+0.2500]`，结论不确定。
这里只有 4 个独立 topic，且变体由项目维护者构造，所以只作鲁棒性诊断，不能写成统计显著提升。
原始产物：`runs/resume_quant/20260827T203600/query_variants_ablation.json`；SHA-256
`B1DC9D15E29BA56CA63BBD1F1DE729BED66F7C23C48EC23A6DC60F0666D1939D`。

## 固定配置与证据

- 数据集：`tests/evaluation/datasets/golden_dataset.jsonl`，35 queries / 35 topics；SHA-256
  `F6450077ACE016346D00D3F6420FBAEEDA79D4C5510273146E91EFBFB9D4C22A`。
- 检索：candidate K=20，final K=5，RRF k=60，每文档最多 2 个 Chunk。
- 模型：DashScope `text-embedding-v4`（1024 维）；DashScope `qwen3-rerank`。
- 实际 Rerank 后端：35/35 `dashscope`；所有策略错误数均为 0。
- ACL：固定评测主体，运行时解析为 admin；主体 UUID 与权限信息保存在原始产物中。
- Git：`525fb470f75491cee64d4d8413108270c2f3dab9`，`dirty=true`。
- 原始产物：`runs/resume_quant/20260827T203600/business_ablation_full_v2.json`；SHA-256
  `47D6D989C86453B6798D375C455EC0C974F582A784DA4F81AE3606D105D13DF2`。

## 声明边界

这是项目自维护回归标签，尚无独立业务专家逐条审核，不能称为人工金标准；35 题也不足以覆盖全部企业查询。
当前每题均为独立 topic，因此 `auto` 实际使用 query-level paired bootstrap；加入同义改写/错别字变体后，
相同 `topic_id` 会自动切换为 topic-cluster bootstrap。策略按固定顺序运行，Embedding/BM25 缓存及首次
Milvus 初始化没有做延迟随机化，所以产物中的延迟只作诊断，禁止据此声明生产 P95 或策略加速比例。

## 可用于简历的保守表述

> 在 35 题项目业务回归集（33 题含文档 qrel）上构建 Dense/BM25/RRF/Rerank 四阶段检索消融与
> 5,000 次逐题 paired bootstrap；Hybrid+RRF 相对 BM25-only 将 MRR@5 提升 8.18 个百分点
>（95% CI 1.62～15.66），nDCG@5 提升 6.74 个百分点（95% CI 1.39～12.45）。

投递前应在 clean Git commit 上重放，并优先完成 qrel pooling/独立审核与 query variant 扩充。
