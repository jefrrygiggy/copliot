# T2Retrieval 公开检索基准登记

## 结果摘要

本次是项目自定义的**完整语料库 + 固定抽样查询**评测：在 `mteb/T2Retrieval` dev 的
118,605 份文档上执行精确全库检索，从 22,812 个查询中按 seed 42 确定性抽取
100 个带 qrels 的查询。这不是全查询评测，也不是官方 MTEB 提交。

| 策略 | Recall@5 | MRR@5 | nDCG@5 | Recall@10 | MRR@10 | nDCG@10 |
|--------|---------:|------:|-------:|----------:|-------:|--------:|
| Dense-only | 0.678363 | 0.876500 | 0.804786 | 0.812259 | 0.879167 | 0.802268 |
| BM25-only | 0.516384 | 0.764833 | 0.639318 | 0.623682 | 0.768861 | 0.643301 |
| Hybrid+RRF | 0.644151 | 0.886667 | 0.777474 | 0.778572 | 0.888917 | 0.783912 |
| Hybrid+RRF+Qwen3-Rerank | **0.718271** | **0.932500** | **0.862904** | **0.832247** | **0.933500** | **0.850627** |

Qwen3-Rerank 对 RRF 候选的重排在本抽样上给出最佳的六项聚合指标。与 Dense-only 相比，
完整管线的 Recall@5 从 67.84% 到 71.83%（+3.99 个百分点），MRR@5 从 0.8765 到
0.9325（+0.0560）。这是 `qwen3-rerank` 远程重排器结果，**不应写成本地 CrossEncoder**。

## 配对差值与置信区间

区间为 5,000 次 query-level paired bootstrap、95% CI，bootstrap seed=42。

| 指标 | Dense-only → Hybrid+RRF+Qwen3-Rerank | 95% CI | Hybrid+RRF → Hybrid+RRF+Qwen3-Rerank | 95% CI |
|--------|------------------------------------------:|:------:|----------------------------------------:|:------:|
| Recall@5 | +0.039908 | [0.010356, 0.073145] | +0.074120 | [0.041896, 0.111502] |
| MRR@5 | +0.056000 | [0.013500, 0.100833] | +0.045833 | [0.010833, 0.085021] |
| nDCG@5 | +0.058119 | [0.023501, 0.095676] | +0.085430 | [0.054751, 0.119176] |
| Recall@10 | +0.019987 | [-0.000265, 0.043510] | +0.053675 | [0.023840, 0.090041] |
| MRR@10 | +0.054333 | [0.013667, 0.097504] | +0.044583 | [0.011500, 0.083252] |
| nDCG@10 | +0.048358 | [0.018690, 0.078608] | +0.066714 | [0.040398, 0.097182] |

Dense-only → 完整管线的 Recall@10 区间轻微跨 0，不宜宣称该项有明确提升。另外，
Hybrid+RRF 未重排版相对 Dense-only 的 Recall@5 为 -0.034212，95% CI
[-0.068848, -0.001700]；因此本次不支撑“RRF 单独优于 Dense”的说法，可支撑的是
**Hybrid+RRF+Qwen3-Rerank 完整管线相对 Dense-only** 的 @5 提升。

## 数据与运行配置

| 项目 | 值 |
|------|----|
| Dataset / split | `mteb/T2Retrieval` / `dev` |
| Dataset revision | `921dd3af6e78d1ae7ee0368aa8d7eaee02c8f08e` |
| Corpus / query sample | 118,605 文档 / 100 查询（population 22,812） |
| Query selection | query ID 排序后无放回随机抽样，seed=42 |
| Relevant documents | 每题平均 5.13，最少 1，最多 18 |
| Text preprocessing | HTML unescape + strip tags + collapse whitespace，每文档最多 1,600 chars |
| Truncation | 13,351 / 118,605 文档，11.2567% |
| Dense | DashScope `text-embedding-v4`，1,024 维，exact cosine full-corpus top-20 |
| BM25 | 项目 jieba tokenizer + BM25Okapi 语义，k1=1.5，b=0.75，top-20 |
| Fusion | RRF k=60，output top-20，rank origin=0 |
| Rerank | DashScope `qwen3-rerank`，重排 RRF 前 16 |
| Metrics | Recall/MRR/nDCG @5 和 @10 |
| Run time | 首次成功完成的恢复调用 1,315.753 s；此前 56,740 条向量与 BM25/预处理已缓存，不作为从零全量建库或在线性能口径 |

正式命令：

```powershell
.venv\Scripts\python.exe scripts\hf_t2_retrieval_eval.py `
  --query-count 100 `
  --seed 42 `
  --max-doc-chars 1600 `
  --metric-k 5 `
  --secondary-metric-k 10 `
  --output runs/public_eval/t2-retrieval-20260817T123858Z.json
```

## Provenance 与完整性

| 项目 | 值 |
|------|----|
| Raw report | `runs/public_eval/t2-retrieval-20260817T123858Z.json` |
| Raw report SHA-256 | `56cea8783d3be993781abb206cef13676c71ca712a781d58fe54c87959675b97` |
| Evaluator | `scripts/hf_t2_retrieval_eval.py` |
| Evaluator SHA-256 | `98ed1898bef78e7ad74136728e7377fafa2fd9084031f1cfdb4eff0f34e0bfe7` |
| Data fingerprint | `b7206813ceae357a2aabf921a0a01c89b7b7a066b5768fed9cb8f2d84fe3051a` |
| Sample fingerprint | `4ba11c9c8ce3fa3f0797a1c157e16092612661fa9648ef45025d04d0393f2179` |
| Run fingerprint | `0b12d98bf6438e9e6b804a99d1d9e01eaa9c78b1f63e1b106aca1627647409b8` |
| Corpus file SHA-256 | `8f0400530c6ba664e580e2ae7bb5ed41a908b8abc17c3b3934f42cc65992ac1e` |
| Qrels file SHA-256 | `c4c6ffd715faf151e0832a26dfcf2d7ec1edc17d9620a9aa99e721cc2436d7d2` |
| Queries file SHA-256 | `186b4d0a13cc4d8339eccfc6d465d1b2d4d1f6572defa8d39f3c8da3b66b0210` |
| Git HEAD at run | `525fb470f75491cee64d4d8413108270c2f3dab9` |
| Git worktree at run | **dirty** |

`runs/` 已被 `.gitignore` 忽略，因此本文档是可追踪的结果登记，原始 JSON 以上述 SHA-256
校验。运行时 worktree 为 dirty，Git HEAD 单独不足以重建当时代码；本结果可作当前项目
评测记录，若用于更强的可复现性声明，应在提交评测实现后重跑并登记 clean commit。

## 声明边界

- 这是 100-query 抽样而非 22,812 查询全量评测，且使用项目自定义清洗、截断和检索管线；
  不得写为“官方 MTEB 榜单成绩”或“T2Retrieval 全查询分数”。
- 11.2567% 文档在清洗后超过 1,600 字符并被截断，分数只适用于该固定预处理配置。
- Canonical report 是全部 cache hit 的完整性重放；其 2.076 s 和 0 ms rerank 记录反映缓存命中，不得当作检索、重排或端到端延迟。
- 公开 qrels 支撑检索相关性指标，**不支撑**答案正确率、Faithfulness、引用准确率、OOS
  无答案拒答、ACL 泄露率、缓存命中率、Token 成本或在线问答 P95；这些需用项目业务集和
  实际服务链路另行评测。
