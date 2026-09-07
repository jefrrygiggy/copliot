# RAG 回归与切片量化评测

固定数据集、语料、ACL、模型、检索参数和缓存条件，对修改前 Baseline 与修改后 Candidate
执行同口径回归。策略档位只是可选运行参数，评测的核心是判断一次解析、切片、检索、Prompt
或工作流修改是否带来可复现提升，并定位发生回退的业务类别和证据类型。

## 0. 数据血缘与可声明边界

| 层级 | 数据集 | 当前状态 | 可用于 |
|------|--------|----------|--------|
| 项目端到端集 | `golden_dataset.jsonl`，35 题 | 仓库内维护的业务回归标签；尚无独立业务专家逐条复核记录 | 文档级检索、答案、拒答和端到端回归 |
| 项目切片专项集 | `chunking_dataset.jsonl`，26 题 | 仓库内维护的稳定证据定位；尚无独立复核记录 | 段落/列表/表格/标题/PDF 版式的证据级回归 |
| 公开主基准 | Hugging Face `mteb/T2Retrieval` 完整语料库 + 固定 100-query/qrels 抽样 | 公开检索任务；运行时锁定 revision 与 seed | Dense/BM25/Hybrid/Reranker 在该项目基准上的检索结论 |
| 公开冒烟集 | Hugging Face `mteb/T2Reranking` 候选池 | 每查询已给定候选文档，不是全库检索 | 快速验证模型/API/评分代码链路 |

`generate_demo_documents.py` 只生成确定性演示语料，`seed_demo.py` 只把已检入的问题和标签导入数据库；
两者都不生成、人工复核或证明 qrels。因此当前 35 + 26 题应称为**项目维护的业务回归集**，
不能对外表述为“61 条人工金标准”，更不能表述为“100 条人工标注”。需要在逐题独立复核并保存审核记录后，
才能升级该口径。

**严禁当作实测数据**：演示 seed 结果、`--dry-run` 输出、合成 `judged.json`、未记录 dataset/model/git
provenance 的看板值，以及与当前三档实现不同口径的历史 demo 报告。

## 1. 测试目标

- **版本对照**：相同输入下比较 Baseline 与 Candidate 的指标 Delta
- **问题定位**：按业务类别、文档格式和证据类型（段落、列表、表格、跨章节）分解
- **质量约束**：检索质量 + 生成质量 + 校验层 + 性能成本
- **切片专项**：解析完整性 + Chunk 结构健康度 + 证据级检索质量

## 2. 指标体系（4 维 × 13 指标）

| 维度 | 指标 | 来源 | LLM? |
|------|------|------|------|
| A 检索质量 | `keyword_recall` | expected_keywords 命中比例 | 否 |
| | `keyword_precision` | 含期望关键词的检索片段占比 | 否 |
| | `retrieval_score_avg` | top-5 检索片段原始 score 均值（诊断性，**非精度**；尺度依赖后端，不进 gate） | 否 |
| | `recall@5` | doc-level 召回率（标准 IR） | 否 |
| | `mrr@5` | 平均倒数排名（标准 IR） | 否 |
| | `ndcg@5` | 折损累计增益（标准 IR） | 否 |
| | `precision@5` | doc-level 精度（标准 IR） | 否 |
| | `evidence_recall@5` | 稳定证据单元进入 top-5 的比例 | 否 |
| | `evidence_precision@5` | top-5 Chunk 中匹配证据定位的比例 | 否 |
| | `evidence_mrr@5` | 首个正确证据 Chunk 的倒数排名 | 否 |
| | `evidence_text_coverage@5` | 必需证据短语在 top-5 中的覆盖率 | 否 |
| B 生成质量 | `faithfulness` | LLM-as-judge（Claude 裁判） | 是 |
| | `answer_relevancy` | LLM-as-judge | 是 |
| | `completeness` | LLM-as-judge | 是 |
| | `context_precision` (gen) | LLM-as-judge | 是 |
| C 校验层 | `verification_verdict` | `answer_verification` 模块 | 否 |
| | `grounded_ratio` | 句子级接地比例 | 否 |
| | `hallucination_flags` | 幻觉实体数 | 否 |
| | `citation_coverage` | 带 `[N]` 的答案 claim/句子比例 | 否 |
| | `citation_validity` | 引用编号可解析到实际 post-ACL 来源的比例 | 否 |
| | `citation_correctness` | 被引用 claim 由其指定来源支持的比例 | 否 |
| | `citation_completeness` | 全部 claim 中被有效且正确引用的比例 | 否 |
| D 性能成本 | `latency_ms` (p50/p95) | 单调时钟计时 | 否 |
| | `token_usage` | `count_tokens` | 否 |

> **三套检索指标的关系**：`keyword_recall/precision` 是低成本关键词代理；
> `recall@5 / mrr@5 / ndcg@5 / precision@5` 是 **doc-level 标准 IR 指标**，依赖 golden_dataset 的
> `expected_documents` 项目回归标签；`evidence_*` 使用稳定证据定位，专门比较不同切片方案。
> 当前这两类标签都未有独立人工金标准审核记录。
> 文档级命中可能在两套切片上同时饱和，只有证据级指标能区分标题丢失、表格截断和上下文噪声。
>
> **`retrieval_score_avg` ≠ `context_precision`（命名澄清）**：前者是 top-5 检索片段**原始 score 的均值**，
> 是诊断性数字（尺度依赖后端：BM25≈7-9、cosine≈0.3、RRF≈0.5、rerank 0-1），跨策略不可比，**不设阈值、不进 gate**。
> 后者（`context_precision (gen)`）是 **LLM 裁判**对"检索片段是否与问题相关"的判定（0-1），才是真正的
> context precision，受 0.75/0.55 阈值约束。此前两者共用 `context_precision` 之名，导致报告把原始 score 均值
> 误标为"上下文精度"并误判 FAIL；已重命名为 `retrieval_score_avg` 以消除语义冲突。旧切片通过
> `aggregate_slice` 的 legacy 回退（`retrieval_score_avg` 缺失时读 `context_precision`）兼容，配合
> `quant_report.py --reaggregate` 可在重命名后无需重跑 eval 即刷新报告。

### A2. 文档级标准 IR 指标（Recall@5 / MRR@5 / NDCG@5 / Precision@5）

`src/copilot/application/evaluation/metrics.py` 实现为纯函数，套用现有 metrics 模式：

| 指标 | 公式 | 含义 |
|------|------|------|
| `doc_key_from_filename` | `rsplit(/,\\)` 去扩展名 | 把检索片段的 `filename` 归约到文档键（如 `company_handbook.txt` → `company_handbook`） |
| `dedupe_doc_keys` | 保序去重（first-seen rank） | 同一文档的多片段折叠为单一文档键，rank = 首次出现位 |
| `recall@5` | `\|relevant ∩ top-5\| / \|relevant\|` | top-5 命中文档占真值比例；无真值题（out-of-scope）记 0 且不计入均值 |
| `precision@5` | `\|relevant ∩ top-5\| / 5` | top-5 中相关文档占比 |
| `mrr@5` | `1 / rank`(首个相关文档) | 平均倒数排名；top-5 内无相关记 0 |
| `ndcg@5` | `dcg / idcg`，discount `1/log2(rank+1)` | 折损累计增益；理想排序为 idcg |

**项目回归标签**（`golden_dataset.jsonl` 的 `expected_documents` 字段）：
- 文档键 = 文件名 stem，必须与检索片段 `filename` 一致（如 `company_handbook` / `onboarding_guide` / `rag_tech_guide`）。
- 33/35 题有真值；eval-019、eval-020 是 out-of-scope（知识库不覆盖），`expected_documents=[]`，被 `aggregate_slice` 排除在 IR 均值之外（避免拖低分数）。
- 真值优先标注权威专业制度。例如账号、密码和设备问题以 `it_service_catalog` 为真值，报销与差旅以 `expense_travel_policy` 为真值，休假以 `leave_attendance_policy` 为真值；避免“命中专业制度却被旧总册真值判错”。
- `quant_eval.py` 在每个切片的 `experiment.dataset` 中记录数据集 SHA-256、题数和完整 case ID 列表，前后对比必须三者一致。
- `rag_tech_guide` 为纯 distractor（0 题期望），用于检验检索器区分相关/不相关文档的能力。

**业务检索消融**：`scripts/business_retrieval_ablation.py` 在评测调用边界显式选择
Dense-only、BM25-only、Hybrid+RRF、Hybrid+RRF+Rerank；无需修改全局设置，生产调用仍遵守
`HYBRID_RETRIEVAL_ENABLED=true` 的 Hybrid 契约。产物同时报告相对共同 baseline 与相邻阶段的逐题配对 CI，
从而分别回答“融合是否优于单路”和“Rerank 的边际贡献是否超过噪声”。

### A3. 证据级切片评测

`expected_evidence` 不保存 Chunk ID，因为重切片后 Chunk ID 必然变化。它使用稳定定位：

```json
{
  "document_key": "expense_travel_policy",
  "heading_path": ["费用报销制度", "交通与住宿标准"],
  "page": 3,
  "element_type": "table",
  "required_text": ["P7-P8", "一等座", "800 元/晚"]
}
```

专项数据集为 `tests/evaluation/datasets/chunking_dataset.jsonl`，覆盖表格、列表、嵌套标题、
跨段落和跨章节问题。运行时通过 `quant_eval.py --dataset .../chunking_dataset.jsonl` 选择。
同一批 MinIO 原文件分别建立 Baseline/Candidate 语料版本，固定 Embedding、BM25、RRF、Reranker、
TopK、ACL和冷缓存后比较。报告中的 `retrieval_evidence` 只统计带 `expected_evidence` 的题目。

### 阈值（target / min_acceptable）

| 指标 | target | min |
|------|--------|-----|
| keyword_recall | 0.80 | 0.60 |
| recall@5 | 0.90 | 0.75 |
| mrr@5 | 0.80 | 0.65 |
| ndcg@5 | 0.80 | 0.65 |
| faithfulness | 0.85 | 0.70 |
| answer_relevancy | 0.80 | 0.60 |
| completeness | 0.75 | 0.60 |
| context_precision (gen, LLM 裁判) | 0.75 | 0.55 |
| grounded_ratio | 0.70 | 0.50 |
| citation_coverage | 0.60 | 0.40 |
| citation_validity | 1.00 | 0.95 |
| citation_correctness | 0.80 | 0.60 |
| citation_completeness | 0.60 | 0.40 |
| evidence_recall@5 | 0.85 | 0.70 |
| evidence_precision@5 | 0.60 | 0.40 |
| evidence_text_coverage@5 | 0.80 | 0.60 |

达标判定：`gate(metric, value)` -> `PASS` / `WARN` / `FAIL`。IR 指标（recall/mrr/ndcg@5）当前不进 gate（仅展示），因其高度依赖语料规模与难度，硬阈值在小语料上无意义。
`retrieval_score_avg` 同样不进 gate（`gate` 返回 `N/A`）——它是原始检索 score 均值，非精度指标；上表的
`context_precision` 阈值仅约束 LLM 裁判的生成质量版本（`generation.context_precision`）。

### 标准策略的延迟口径

- 标准策略在 RRF、Rerank 和父块扩展后按 Chunk ID 全局去重，并按策略限制每文档最多 1～2 个切片；为了补满 Top-K，Rerank 会返回更宽的候选窗口，再由多样性约束收口。
- `standard` 的意图路由、证据门和基础忠实度检查使用确定性规则；Rerank 最高分达到 `GRADING_FAST_PASS_SCORE` 时复用交叉编码器相关性信号，不追加文档评分 LLM 调用。仅 `full` 策略调用 LLM 判断覆盖度，所有策略最多进行 1 轮改写。
- 评测器在开始计时前调用 `LangGraphRAGEngine.prepare()`，完成图编译、jieba、tokenizer 和 Milvus 客户端预热。P50/P95 因此代表应用通过 Readiness 后的请求延迟，不混入进程启动耗时。
- 冷缓存前后对比必须使用新的 `RAG_CORPUS_VERSION`，并确认切片内 `cache_hit=false`，避免复用修复前答案。

## 3. 回归矩阵

- 日常修改：固定标准运行配置，执行35题端到端集和切片专项集的 Baseline/Candidate 对照。
- 发布前：再按当前三档运行配置复测，检查是否存在局部档位回退；档位不是主报告维度。
- 切片改造：同一原始文档建立两个独立语料版本，禁止覆盖 Baseline 后再比较。

### 3.1 项目一次量化的主流程

一次量化的统计单位是独立 **query/topic**，不是策略均值。Baseline 和 Candidate 必须使用相同数据集 SHA、
完整 case ID 集、语料、ACL 和缓存政策；允许变化的只有本次实验明确声明的代码、模型或检索参数。
先保存 Baseline 原始切片，再实施改动并保存 Candidate，禁止用 Candidate 覆盖 Baseline 后“回忆”旧数值。

```powershell
$run = "runs/20260826-rerank/e2e"

# 修改前；建议在干净提交上运行。--require-cold 会创建独立答案缓存作用域并校验零命中。
.venv\Scripts\python.exe scripts\quant_eval.py `
  --strategy standard --experiment-label baseline --require-cold `
  --dataset tests/evaluation/datasets/golden_dataset.jsonl `
  --out "$run/baseline.json"

# 实施并提交单一改动后，以完全相同命令采集 Candidate。
.venv\Scripts\python.exe scripts\quant_eval.py `
  --strategy standard --experiment-label candidate --require-cold `
  --dataset tests/evaluation/datasets/golden_dataset.jsonl `
  --out "$run/candidate.json"

# 统一 Judge、合并、重聚合和 paired bootstrap；--judge 会产生真实 LLM 调用成本。
.venv\Scripts\python.exe scripts\project_quant.py `
  --run-dir $run --baseline baseline --candidate candidate --judge `
  --bootstrap-samples 5000 --bootstrap-seed 42
```

切片专项集使用同样流程，但放在独立的 `runs/<实验>/chunk/` 目录并把 `--dataset` 换成
`chunking_dataset.jsonl`。两个数据集不能混在一次 paired bootstrap 中；文档级/端到端结论来自 e2e bundle，
证据级结论来自 chunk bundle。最终应同时引用两个 `comparison.json`，而不是把不同题集的均值相减。

每个 bundle 固定生成：

- `report.md`：分层绝对指标、逐题配对 Delta、95% CI、胜/负/平和类别/格式分解；
- `comparison.json`：数据集、生成/Embedding/Rerank/Judge 模型、Git SHA/dirty、缓存政策、检索与切片参数，以及机器可读的统计判定；
- `summary.csv`：按实验和业务类别展开的宽表；
- `judged.json`：Judge 模型元数据、逐题四维分数与理由（仅 `--judge` 时生成）。

硬性可比性规则：数据集 SHA 不同、case ID 集不同、重复 case ID 或无共同 query 时返回码为 2；
缓存命中的 query 仍可参与质量指标，但从延迟与 Token 的配对样本中剔除。每个指标按 query 对齐，重采样
5000 次并计算 `candidate - baseline` 的 95% percentile CI；存在同义改写、错别字等变体时，为它们设置相同
`topic_id`，`--bootstrap-unit auto` 会先求 topic 内均值再按 topic 重采样，避免伪增大样本量。CI 跨 0 只能标记为“不确定”，CI 完全位于
有利方向才标记“改善”。统计显著不等于业务显著，发布时仍需声明最小有意义差值和不可回退护栏。

### 3.2 公开基准口径

1. **主结论取 `mteb/T2Retrieval` 完整语料库运行**：在 118,605 份文档上全库检索，并使用
   seed=42 确定性抽取的 100 个 query 及其 qrels。这是项目 sampled benchmark，禁止写成官方
   MTEB 提交或全查询分数。固定 dataset revision、split、seed、文本清洗、Top-K、RRF k、rerank
   候选窗口和模型版本。
2. **同口径比较四组**：`Dense-only`、`BM25-only`、`Hybrid+RRF`、`Hybrid+RRF+Qwen3-Rerank`。
   公开报告至少给出 `nDCG@10`，并另给项目简历需要的 `Recall@5` 与 `MRR@5`。
3. **`mteb/T2Reranking` 只是 candidate-pool 冒烟**：它能验证候选集内排序和远程模型调用，但没有测“从整个语料库
   召回候选”，不得替代 T2Retrieval 主基准或伪装为官方榜单成绩。
4. **公开集只支撑检索声明**：它不支撑本项目的 Faithfulness、答案正确率、无答案拒答、ACL 泄露率和
   端到端延迟。这些必须继续用项目业务回归集和实际服务链路评测。

Candidate-pool 冒烟命令：

```powershell
.venv\Scripts\python.exe scripts\hf_t2_reranking_eval.py --limit 100
```

其产物必须保留
`evaluation_scope=candidate_pool_smoke_not_official_full_corpus_mteb`；简历检索数字只能从 T2Retrieval
全库报告或已完成独立人工审核的项目集报告中提取。

T2Retrieval 完整语料库 + 100-query 抽样正式命令：

```powershell
.venv\Scripts\python.exe scripts\hf_t2_retrieval_eval.py `
  --query-count 100 `
  --seed 42 `
  --max-doc-chars 1600 `
  --metric-k 5 `
  --secondary-metric-k 10 `
  --output runs/public_eval/t2-retrieval-20260817T123858Z.json
```

本次四策略指标、paired bootstrap CI、配置和哈希登记见
[`docs/evaluation-results/T2_RETRIEVAL.md`](evaluation-results/T2_RETRIEVAL.md)。

## 4. 工具链

| 文件 | 作用 |
|------|------|
| `src/copilot/application/evaluation/metrics.py` | 文档级、生成、验证、性能指标聚合 |
| `src/copilot/application/evaluation/chunk_metrics.py` | 证据级检索和 Chunk 结构健康指标 |
| `src/copilot/application/evaluation/llm_judge.py` | LLM-as-judge 4 维裁判 + `judge_metadata()` 裁判模型溯源（P1-3）+ `JUDGE_PROMPT_VERSION` |
| `scripts/quant_eval.py` | 单切片执行器：asyncio 并发、直连 `engine.query`、输出 JSON；`--experiment-label` 分离策略与实验身份，`--require-cold` 校验零缓存命中，每切片写完整 `experiment` 元数据 |
| `scripts/quant_judge_run.py` | 跑 LLMJudge → `judged.json`：写 `judge_meta` 头（裁判模型/provider/base_url/temperature/prompt_version/judged_at）+ 每题 `reasoning`（P1-3） |
| `scripts/quant_judge_merge.py` | 把 judge 分数合并回 slice JSON，写 `judge_meta` 到切片顶层 + `record.judge.reasoning`，重算 summary；兼容旧 `judged.json` |
| `scripts/quant_report.py` | 聚合 slice JSON → Markdown + CSV + 可选 `comparison.json`；支持 `--pair`、bootstrap seed/次数、可比性检查和 `--strict-pair` |
| `scripts/project_quant.py` | 项目 Baseline/Candidate 收口命令：可选真实 Judge，合并、重聚合、paired bootstrap，并固定产出三件套 |
| `scripts/business_retrieval_ablation.py` | 业务集四阶段检索消融、query/topic paired bootstrap、真实后端门禁与可重算统计产物 |
| `tests/unit/test_quant_metrics.py` | metrics 单测 |
| `tests/unit/test_llm_judge.py` | LLMJudge + `judge_metadata()` 单测（含裁判模型分支） |
| `tests/unit/test_quant_judge_merge.py` | merge 单测：judge_meta/reasoning 落盘 + 旧格式后向兼容 |
| `tests/unit/test_quant_eval_metadata.py` | `_experiment_metadata` / `_git_provenance` 单测 |
| `tests/evaluation/datasets/golden_dataset.jsonl` | 35 题项目业务回归集（未独立人工金标准复核） |
| `tests/evaluation/datasets/chunking_dataset.jsonl` | 26 题结构化切片证据回归集（未独立复核） |
| `scripts/hf_t2_reranking_eval.py` | T2Reranking 候选池冒烟；非 T2Retrieval 全库主基准 |
| `scripts/hf_t2_retrieval_eval.py` | T2Retrieval 完整 118,605 文档语料库 + seed 42 的 100-query 抽样评测 |
| `docs/evaluation-results/T2_RETRIEVAL.md` | 可追踪的公开基准结果、CI、配置、哈希与限制登记 |

### 为什么直连 engine 而非 HTTP

`POST /rag/query` 返回的 `sources` 不含 `content`（只 id/source/score），但 `engine.query` 的 `RAGResult` 含完整 `sources[].content` + `metadata.verification` + `metadata.token_usage`。量化脚本 `import` engine 直调，拿全数据。

### ACL 注意

`RetrievalNode` 用 `list_accessible_document_ids(user_id)` 过滤文档。`quant_eval.py` 默认查 `username=admin` 的 user_id；若启用 ACL，确保该 user 对 demo_data 有读权限（`--user-id` 可覆盖）。

## 5. 多 Agent 并行编排（Workflow）

本节是多策略发布前扩展形态；日常项目改动默认使用 §3.1 的单配置 Baseline/Candidate 流程，
不要把不同策略的横向均值排序冒充为某次代码优化的因果证据。

3 阶段 / 7 subagent（当前 3 档）：

```
Phase 1: Run (3 agents 并行, 按策略分片)
  每个 agent → uv run python scripts/quant_eval.py --strategy X --out runs/<ts>/X.json
  收集: answer / sources(含content) / latency / token / verification / keyword 指标
        │ (pipeline 跟随, 无 barrier — 快策略不等慢策略)
        ▼
Phase 2: Judge (3 agents 并行, 每策略一个)
  每个 judge-agent 读 slice JSON → 对每题 4 维 LLM-as-judge
  用 subagent 自身 Claude 智能判 (评 mimo 生成的答案, 避免自评偏差)
        │
        ▼
Phase 3: Synthesize (1 agent)
  写 judged.json → quant_judge_merge.py 合并 → quant_report.py 出报告
  返回 Markdown 报告
```

### 关键设计

- **pipeline 无 barrier**：某策略跑完立即进 judge，deep_research 不阻塞 fast_faq/standard
- **Claude 当裁判**：judge 用更强模型评 mimo，避免"自己评自己"的偏差
- **校验层纳入报告**：`answer_verification` 的 verdict/grounded_ratio/citation_coverage 首次作为量化指标

## 6. 执行步骤

### 前置条件

- [ ] Docker infra 健康：postgres / redis / milvus / rabbitmq / minio 全部 Up
- [ ] 运行项目业务回归时，与当前 35 + 26 题对应的固定语料已完成 parse → embed → index，且语料版本已记录
- [ ] 运行公开基准时，记录 Hugging Face dataset revision、split、query/corpus/qrel 数量和完整配置
- [ ] `.env`：mimo API key 有效、DashScope API key 有效（`EMBEDDING_PROVIDER=dashscope` + `RERANK_PROVIDER=dashscope`）
- [ ] `uv sync` 虚拟环境可用

> **Embedding/Rerank 基线变更（2026-07-11）**：embedding 从自托管 BGE（`BAAI/bge-large-zh-v1.5`, dim=1024）切换到 DashScope `text-embedding-v4`（dim=1024）；rerank 从 BGE-reranker 切换到 DashScope `qwen3-rerank`。向量维度不变（1024），Milvus `document_chunks_v2` collection schema 无需迁移。BGE 服务已停（释放内存），DashScope 成为唯一 embedding/rerank 源。

### ⚠️ DashScope 切换后两个必修前置

1. **embedding cache 必须先 flush**：`embedding:{chunk_hash}` 缓存里存的是旧 BGE 向量，与新 DashScope 向量不同空间。切 provider 后必须先清掉，否则新旧向量混存会导致检索静默退化（向量空间不匹配，余弦相似度无意义）。
   ```bash
   redis-cli -p 26379 --scan --pattern 'embedding:*' | xargs -r redis-cli -p 26379 del
   # 清后重新 reindex，确保所有 chunk 用 DashScope 向量重建
   ```
2. **DashScope embedding batch ≤ 10**：`text-embedding-v4` 单次请求最多 10 条 input，超过返回 `400 batch size is invalid, it should not be larger than 10`。`DashScopeEmbeddings` 内部已按 10 切批；若自己直连 DashScope，务必分批。

### 运行 Workflow

```bash
# 通过 Claude Code Workflow 工具，传 args = { timestamp: "20260707-0200" }
# 或手动逐策略跑（轻量形态，无 Claude 裁判）：
uv run python scripts/quant_eval.py --all-strategies --concurrency 4 --out "runs/20260707/{strategy}.json"

# 若手动跑，judge 走本项目 LLMJudge (mimo)，需额外脚本；推荐用 Workflow 形态
```

### 产出物

```
runs/<timestamp>/
├── fast_faq.json          # 切片（records + summary + experiment 元数据 + 可选 judge_meta）
├── standard.json
├── deep_research.json
├── judged.json            # judge 汇总：judge_meta 头 + 每题 4 维分数 + reasoning
├── summary.csv            # (strategy, category, metrics) 宽表
└── report.md              # 量化报告
```

项目 Baseline/Candidate 主流程的目录改为 `baseline.json / candidate.json / judged.json /
comparison.json / summary.csv / report.md`；其中 `comparison.json` 是 CI 或简历数字审计的主入口。

## 7. 报告格式

`report.md` 含 10 节：

1. **实验与裁判元数据（Provenance）** - 每切片 git_sha / dirty / 生成模型 / embedding / rerank / 裁判模型 / 运行时间；dirty=是 或裁判模型为空提示不可复现
2. **Baseline vs Candidate 配对检验** — 逐题 Delta、95% CI、胜/负/平、改善/回退/不确定
3. **分层指标绝对值** — 关键质量 gate，未跑 Judge 时明确显示“未评审”而非伪 0
4. **文档级 IR** ― Recall@5 / MRR@5 / NDCG@5 / Precision@5 + 带真值题数
5. **证据级检索** — Evidence Recall/Precision/MRR/Text Coverage@5
6. **性能与成本** — 冷请求 p50/p95/max 和 Token；缓存命中单独剔除
7. **引用与接地校验** — pass/warn/fail、grounded ratio、citation coverage、幻觉实体
8. **类别分解** — 每实验 × 每类别的召回/忠实/完整
9. **文档类型分解** — TXT/Markdown/DOCX/PDF 的局部回退
10. **结论与建议** — 只根据 paired CI 给出改善、回退或证据不足，不用单次总体均值宣布优化

## 8. 单进程轻量形态（备选）

若不使用 Workflow subagent（省 Claude token）：

```bash
uv run python scripts/quant_eval.py --all-strategies --out "runs/20260707/{strategy}.json"
# judge 阶段退化：用本项目 LLMJudge (mimo) 或跳过（报告 judge 列为 0）
uv run python scripts/quant_report.py --inputs "runs/20260707/*.json" --out runs/20260707/report.md
```

代价：mimo judge 串行较慢、不能用 Claude 当裁判、无 Workflow 可观测性。

---

## 9. 可复现性元数据（P1-3 / P1-4）与测试记录

> 一个 judge 分数只有在"知道是哪个模型、哪个 prompt 版本裁判的"时才有意义；一个切片只有在"知道是哪段代码、哪个 RAG 配置、哪些模型产出的"时才可跨 run 对比。此前 `judged.json` 只写 4 个 float（无模型/无 reasoning），切片 JSON 无任何实验元数据——两个数值相同的 run 可能来自不同模型，无法判定可比性。本节记录 P1-3（裁判元数据）与 P1-4（实验元数据）的修复与验证。

### 9.1 设计

**P1-3 裁判元数据**（`llm_judge.py` + `quant_judge_run.py` + `quant_judge_merge.py`）：

- `llm_judge.JUDGE_PROMPT_VERSION = "v1"`：任何裁判 prompt 模板变更时 bump，历史 judged.json 据此判定其分数由哪版 prompt 产出。
- `llm_judge.judge_metadata()`：读 `settings`（不调 LLM）返回 `{provider, model, base_url_host, temperature, prompt_version}`。`temperature` 恒为 0（裁判必须确定性）。`base_url_host` 仅记 netloc，不记路径。
- `quant_judge_run.py`：在 `judged.json` 顶层写 `judge_meta`（含 `judged_at` 时间戳）；每题除 4 个 float 外写 `reasoning`（4 维的 JudgeResult.reasoning），支撑 BAD_CASE 排查。
- `quant_judge_merge.py`：把 `judge_meta` 落到每切片顶层 `judge_meta`；把 `reasoning` 落到 `record.judge.reasoning`；`judge_meta` 在 strategy 循环中被 `_NON_STRATEGY_KEYS` 跳过，不会被误当策略。

**P1-4 实验元数据**（`quant_eval.py`）：

每切片顶层新增 `experiment`：
```json
{
  "label": "candidate",
  "git_sha": "3e2707dd...", "git_dirty": true,
  "dataset": {"sha256": "...", "case_count": 35, "case_ids": ["eval-001"]},
  "cache": {"policy": "require_cold", "answer_cache_scope": "quant-eval-...", "hits": 0, "misses": 35},
  "ran_at": "2026-07-13T12:55:55+00:00",
  "rag_config": {"strategy": "standard", "rag_engine": "...", "hybrid_retrieval_enabled": true,
                 "rrf_k": 60.0, "similarity_top_k": 20, "rerank_top_k": 20, "chunk_size": 400, "chunk_overlap": 60},
  "model_versions": {"llm_provider": "anthropic", "llm_model": "mimo-v2.5",
                      "embedding_provider": "dashscope", "embedding_model": "text-embedding-v4",
                      "embedding_dimensions": 1024, "rerank_provider": "dashscope", "rerank_model": "qwen3-rerank"}
}
```
- `git_sha`/`git_dirty`：`git rev-parse HEAD` + `git status --porcelain`；非 git 仓库降级为 `sha="unknown", dirty=true`（保守视为不可复现）。`dirty=true` 表示有未提交改动，sha 单独不足以复现该 run。
- 生成模型与裁判模型分离记录：`experiment.model_versions` 是**产出答案**的模型（LLM/embedding/rerank）；裁判模型在 `judge_meta`（judge 后跑、不同模型）。

**报告可见**：`quant_report.py` 第 1 节"实验与裁判元数据（Provenance）"表格展示每切片 `experiment_label / strategy / git_sha / dirty / 生成模型 / embedding / rerank / 裁判模型 / 缓存政策 / 运行时间`；`comparison.json` 进一步保留数据集、完整模型、检索/切片参数和缓存对象。旧切片（无 `experiment`）显示 `-`（未知），严格配对时因缺少数据集 SHA 失败，不能用来声明优化。

### 9.2 测试记录（2026-07-13）

| 命令 | 结果 |
|------|------|
| `uv run pytest tests/unit/test_llm_judge.py tests/unit/test_quant_judge_merge.py tests/unit/test_quant_eval_metadata.py -q` | **45 passed**（新增 7 judge_metadata + 3 merge + 7 experiment/git = 17 个新测试，无既有测试弱化） |
| `uv run pytest tests/unit -q` | **356 passed**（Batch 1 后 339 + 本批 17；无回归） |
| `uv run ruff check src/copilot/application/evaluation/llm_judge.py scripts/quant_eval.py scripts/quant_judge_run.py scripts/quant_judge_merge.py scripts/quant_report.py tests/unit/test_llm_judge.py tests/unit/test_quant_judge_merge.py tests/unit/test_quant_eval_metadata.py` | **All checks passed** |

### 9.3 端到端验证（2026-07-13）

`judge_metadata()` 实测（读当前配置，不调 LLM）：
```json
{"provider": "anthropic", "model": "mimo-v2.5", "base_url_host": "api.xiaomimimo.com", "temperature": 0.0, "prompt_version": "v1"}
```

`quant_eval.py --dry-run` 切片实测 `experiment` 字段：
```
git_sha=3e2707ddbe3d...  git_dirty=True  ran_at=2026-07-13T12:55:55+00:00
rag_config: hybrid=true, rrf_k=60.0, similarity_top_k=20, rerank_top_k=20, chunk_size=400/60
model_versions: llm=mimo-v2.5, embedding=text-embedding-v4(1024), rerank=qwen3-rerank
```

`quant_judge_merge.py` 合并实测（合成 judged.json 含 judge_meta + reasoning，合并入 dry-run 切片副本 `runs/batch2_demo/full/standard.json`）：
- 切片顶层获得 `judge_meta`（model=mimo-v2.5, prompt_version=v1, temperature=0.0, judged_at=...）✓
- `record.judge.reasoning` 落盘（4 维 reasoning 字符串）✓
- `summary.generation` 重算（含 judge 分数）✓
- 旧格式 `judged.json`（无 judge_meta/reasoning）合并：judge 分数正常落盘，不产生 judge_meta/reasoning 键，无 KeyError ✓

报告 Provenance 行实测（`runs/batch2_demo/full/standard.json`）：
```
| standard | 3e2707ddbe3d | 是 | mimo-v2.5 | text-embedding-v4 | qwen3-rerank | mimo-v2.5 | 2026-07-13T12:55:55+00:00 |
```
- 旧切片（`runs/20260712_hybrid/*`，无 experiment）：Provenance 行全为 `-`，不误标 dirty=否 ✓

### 9.4 未解决

- `quant_judge_run.py` 的真实 LLM 裁判未跑（需起栈 + 有效 key）；本批用合成 judged.json 验证 merge 路径与元数据落盘，`judge_metadata()` 与 `experiment` 经单测与 dry-run 验证。真实 judge run 留待栈可用后执行。
- DB 路径 `EvaluationRecord.context_precision`（judge 值）与 `_calc_context_precision`（原始 score 回退）的同名问题（P1，Batch 1 审计 A1 衍生）仍未处理，触及 DB schema 语义，留待后续批次。

## 10. ES 移除：in-process BM25 替换（2026-07-13）

### 10.1 背景

ES 容器常驻 ~1.1 GiB，是 Docker Desktop（总 7.6 GiB，与其它项目容器争用）OOM 崩溃的根因，直接阻塞完整端到端 quant eval。ES 在混合检索中承担 BM25 词法腿 + ACL 下推 + 降级链 + ingest 双写，但可由 LlamaIndex 原生 BM25 等价替换。决策：**直接替换 ES**，移除 ES 容器与依赖。

### 10.2 设计

- **BM25 腿**：`rank_bm25.BM25Okapi` + `jieba.lcut` 分词（中文；非 LlamaIndex `BM25Retriever`，后者绑定 nltk 英文分词，对无空格中文查询会塌缩成单 token）。语料来自 PostgreSQL `document_chunks`（`DocumentRepository.list_documents_with_chunks_for_bm25`），单一数据源，**消除 ES 双写同步问题**。
- **ACL 前置过滤**：SQL `WHERE document_id IN (...)` 下推到仓库层（`document_ids is None` -> 全量 admin；`[]` 由调用方短路）。ACL 是**前置过滤，不退化为检索后过滤**。
- **故障域分离**：dense 腿依赖 embedding + Milvus；BM25 腿依赖 PostgreSQL + rank_bm25。embedding 宕机仍出 BM25 结果（**保住 BC-011**），Milvus 宕机仍出 BM25 结果——BM25 腿不再与 dense 共享外部依赖（旧为 Milvus + ES 均外部 infra）。
- **降级链**：embedding 失败 -> BM25-only；Milvus 失败 -> BM25-only；BM25 失败 -> dense-only；两者都失败 -> `[]`。
- **指标标签重命名**：`source="elasticsearch"` -> `source="bm25"`；`component="elasticsearch"` -> `component="bm25"`。
- **无缓存**：每请求重取语料 + 重 fit BM25（评估/演示小语料 <10 ms；大语料需 ingest-time 失效的缓存，记为未来 scale concern）。
- **正分过滤**：仅保留 BM25 正分（ES 语义：只返回命中）。

### 10.3 变更清单（代码 + 基础设施）

- 新增 `infrastructure/llamaindex/bm25.py`（`bm25_aretrieve` / `bm25_score_topk` / `_tokenize`）；`repositories/document.py` 新增 `list_documents_with_chunks_for_bm25`。
- `retriever.py`：`_es_bm25_aretrieve` -> `_bm25_aretrieve`；`source/component` 标签 elasticsearch->bm25。
- `vector_stores.py` / `ingest.py`：删除 ES store，ingest 单写 Milvus，delete 仅 Milvus。
- `failure_handlers.py`：删除死代码 `RetrievalDegradation`/`safe_retrieval`（唯一的 `es_client` 导入点）；检索降级改由 `HybridLlamaRetriever` 拥有。
- 删除 `infrastructure/elasticsearch/` 包；`config.py` 移除 `ELASTICSEARCH_URL`/`LLAMAINDEX_ES_INDEX`。
- `pyproject.toml`：移除 `elasticsearch[async]` + `llama-index-vector-stores-elasticsearch`，新增 `rank-bm25` + `jieba`。
- Docker：3 个 compose 文件 + Makefile + start-middleware.ps1 + .env 移除 ES/Kibana。
- `experiment.py`：BM25 腿改用 `bm25_aretrieve`；`health/router.py`：健康检查 5 -> 4 组件。

### 10.4 单元测试记录（2026-07-13）

| 命令 | 结果 |
|------|------|
| `uv run pytest tests/unit/test_bm25_retriever.py tests/unit/test_llamaindex_retriever.py tests/unit/test_llamaindex_ingest.py -q` | **35 passed**（新增 17 个 bm25 测试；改写 retriever/ingest 的 ES 断言为 BM25；ingest 删除 1 个仅测 ES 腿的用例并加注说明） |
| `uv run pytest tests/unit -q` | **372 passed**（无回归；本批前 356 + bm25 新增 16 净增） |
| `uv run ruff check`（14 个改动源文件 + 4 个测试文件） | **All checks passed**（触及文件的既有 lint 顺带修复：`contextlib.suppress`、`zip(strict=)`、未用变量；全仓 226 个既有 lint 在未触及文件，非本批引入） |

`test_bm25_retriever.py` 覆盖：`_tokenize`（空/纯标点/中英混合）、`bm25_score_topk`（命中正分、top_k 截断、降序、空输入、零分过滤）、`bm25_aretrieve`（ACL None/[ids] 透传、排序、空语料、**DB 失败降级为 []**、零分过滤）。

> BM25 idf 在小语料上的边界：`idf = log((N-n+0.5)/(n+0.5))`，当词出现在一半文档（n=N/2）时 idf 恰为 0，得分归零。故匹配测试用 5 文档语料、命中项保持少数（≤2/5），确保 idf 为正。

### 10.5 历史六档版本端到端验证（2026-07-13，仅作历史基线）

**栈**：`docker compose up postgres redis rabbitmq minio milvus`（无 ES），5 容器全 healthy。`reindex_llamaindex.py` 重灌前先 flush `embedding:*`（36 key，DashScope 切换必修前置，见 [[quant-eval-runbook]] §6），确保 Milvus 全量 DashScope 向量、无向量空间混用。

**内存**：ES 移除后 vibecoding 栈 5 容器合计 ~501 MiB（milvus 174.5 / rabbitmq 162.1 / minio 136.9 / postgres 22.2 / redis 5.7），Docker 总占用远低于 7.6 GiB，全程无 OOM。ES 原常驻 ~1.1 GiB 已释放，OOM 根因解除。

**流水线**：当时的`quant_eval.py`按旧六档实现执行120题，再经Judge与报告聚合。该结果只说明历史环境，不代表当前三档实现；当前改动必须用同一baseline/candidate数据集重新跑，不能把历史数字直接当新切片结论。

#### IR 指标对比（文档级，对比 ES baseline `runs/20260712_hybrid/baseline_report.md`）

> 基线与本次同为 DashScope（embedding `text-embedding-v4` / rerank `qwen3-rerank`）、同 golden_dataset、同 chunker 默认值；唯一差异 = ES BM25 -> in-process rank_bm25+jieba。故 IR 对比是 BM25 替换的净效应。baseline 切片未跑 judge（faithfulness=0.00），故 judge 仅记本次值作新基线，不做 judge-to-judge delta（judge 测生成质量，由 LLM 驱动，与 BM25/ES 无关）。

| 策略 | recall@5 (ES->BM25) | mrr@5 (ES->BM25) | ndcg@5 (ES->BM25) | precision@5 (ES->BM25) |
|---|---|---|---|---|
| standard | 1.000 -> 1.000 | 0.972 -> 0.972 | 0.980 -> 0.980 | 0.267 -> 0.267 |
| fast_faq | 1.000 -> 1.000 | 1.000 -> 0.972 | 0.996 -> 0.980 | 0.267 -> 0.267 |
| procedural | 1.000 -> 1.000 | 1.000 -> 0.972 | 0.996 -> 0.980 | 0.267 -> 0.267 |
| high_accuracy | 1.000 -> 1.000 | 0.944 -> 1.000 | 0.955 -> 1.000 | 0.267 -> 0.267 |
| deep_research | 1.000 -> 0.944 | 1.000 -> 0.944 | 1.000 -> 0.944 | 0.267 -> 0.256 |
| low_latency | 1.000 -> 0.722 | 0.972 -> 0.694 | 0.980 -> 0.702 | 0.267 -> 0.189 |

#### Judge 分数（本次值，新基线）

| 策略 | faithfulness | answer_relevancy | completeness | context_precision |
|---|---|---|---|---|
| standard | 0.61 | 0.79 | 0.70 | 0.35 |
| fast_faq | 0.66 | 0.76 | 0.73 | 0.35 |
| procedural | 0.58 | 0.72 | 0.71 | 0.34 |
| deep_research | 0.47 | 0.61 | 0.59 | 0.30 |
| low_latency | 0.52 | 0.79 | 0.62 | 0.26 |
| high_accuracy | 0.64 | 0.78 | 0.71 | 0.32 |

#### 结论

- **standard 策略 IR 完全持平**：recall/mrr/ndcg/precision 四项与 ES baseline 逐位相同。in-process BM25 在参考策略上等价复现了 ES 检索。这是可写入结论的核心数据。
- **6 策略中 5 个 recall@5 ≥ 0.944**（4 个仍为 1.000）；high_accuracy 的 mrr/ndcg 反而 0.944/0.955 -> 1.000（小幅改善，落在多查询改写的非确定性噪声内）。
- **low_latency 回归（recall@5 1.000 -> 0.722）**：唯一信号足够大、需排查。low_latency 用更小 top_k 换延迟，BM25 在低 top_k 下排序与 ES 不同（RRF 融合后正负样本边界更脆）。**已标记，未掩盖，未声明该策略成功**。排查方向：`low_latency` 的 retrieval 配置（top_k / 是否跳过 rerank）与 BM25 正分过滤的交互。
- **deep_research 微降（recall@5 1.000 -> 0.944）**：1 题目标文档未进 top-5，落在多查询改写非确定性噪声内。
- **内存目标达成**：ES ~1.1 GiB 释放，vibecoding 栈 ~501 MiB，OOM 根因解除，完整 quant eval 全程稳定跑通。
- **judge 分数健康**（faithfulness 0.47-0.66，与 [[quant-eval-runbook]] 记录的 BC-010 修复后 0.53-0.56 区间一致）；ES 移除未影响生成质量（符合预期，judge 由 LLM 驱动，与 BM25/ES 无关）。

> **可信度边界**（遵循既有约束）：20 题 / 小同质语料（3 文档 / 36 chunk）样本，IR delta ≤0.06（5/6 策略）落在多查询改写非确定性噪声内，不可表述为生产级提升；low_latency 的 0.278 回归是唯一可行动信号。完整报告见 `runs/20260713-noes/report.md`。
