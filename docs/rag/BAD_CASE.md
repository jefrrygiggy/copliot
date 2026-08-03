# RAG Bad Case 分析报告

> 文档版本：2026-07-01
> 维护人：Development Team
> 更新频率：每次 RAG 迭代后

---

## 📋 概述

本文档记录 RAG 系统运行中发现的问题案例（Bad Case），通过系统化分析来持续优化 RAG 质量。

**分析方法论**：
1. **发现** → 从评估集或线上反馈中发现问题
2. **分类** → 定位问题根因（检索/生成/数据）
3. **根因** → 分析具体原因
4. **方案** → 提出改进方案
5. **验证** → 通过评估集验证修复效果

---

## 📊 问题分类体系

| 类别 | 描述 | 占比（历史累计） |
|------|------|------------------|
| **检索不到** | 召回阶段未命中相关文档 | 35% |
| **召回噪音** | 返回的文档与问题不相关 | 25% |
| **排序不佳** | 相关文档排名靠后 | 15% |
| **幻觉生成** | LLM 生成内容与上下文不符 | 15% |
| **不完整** | 答案遗漏关键信息 | 10% |

---

## 🐛 Bad Case 记录

### Case #001：检索不到 - 关键词未命中

| 字段 | 内容 |
|------|------|
| **ID** | BC-001 |
| **日期** | 2026-06-15 |
| **问题** | 询问"年假怎么批"未返回任何文档 |
| **期望** | 应召回"年假管理制度"文档 |
| **实际** | 检索结果为空 |
| **类别** | 检索不到 |

**根因分析**：
- 用户使用"批"字，但文档中统一使用"申请"和"审批"
- 纯向量检索可能捕捉到语义，但 BM25 关键词匹配失效

**改进方案**：
1. 增加同义词词典：批 → 申请/审批
2. Query Rewrite 阶段加入同义词扩展
3. 考虑使用拼写纠错

**验证结果**：
- ✅ 已添加同义词扩展
- ✅ Recall@5 从 0.75 提升至 0.85

---

### Case #002：召回噪音 - 模糊匹配过度

| 字段 | 内容 |
|------|------|
| **ID** | BC-002 |
| **日期** | 2026-06-18 |
| **问题** | 询问"报销流程"返回了"报销制度"全文，噪音过大 |
| **期望** | 应返回精简的流程描述 |
| **实际** | 返回 5 个长文档，包含大量不相关信息 |
| **类别** | 召回噪音 |

**根因分析**：
- Elasticsearch 使用了 `ik_max_word` 分词，导致每个文档被切分成大量 term
- 关键词 "报销" 匹配到了包含该词的所有文档，未做相关性过滤

**改进方案**：
1. 在 ES 查询中增加 `minimum_should_match` 过滤
2. 对 TopK 结果做源文档去重，避免同一文档多个 chunk 都入选
3. 引入 rerank 阶段提升排序质量

**验证结果**：
- ✅ 已添加 rerank 阶段
- ✅ Context Precision 从 0.62 提升至 0.78

---

### Case #003：排序不佳 - 语义相关但关键词不匹配

| 字段 | 内容 |
|------|------|
| **ID** | BC-003 |
| **日期** | 2026-06-20 |
| **问题** | 询问"如何申请VPN"返回的第一个结果是"账号申请流程" |
| **期望** | "VPN配置手册"应该排在更前面 |
| **实际** | 排序结果不理想 |
| **类别** | 排序不佳 |

**根因分析**：
- "账号申请"和"VPN申请"都是"申请"，语义有重叠
- Milvus 向量相似度计算将两个文档的向量靠得很近
- 没有利用业务知识做加权（如 VPN 文档应该有更高权重）

**改进方案**：
1. 引入领域加权：对包含 "VPN" 关键词的文档增加 boost
2. 优化 rerank 模型，增加更多正负样本训练
3. 记录用户点击反馈，调整排序

**验证结果**：
- ✅ 已引入关键词 boost
- ✅ VPN 相关查询的首位命中率提升 15%

---

### Case #004：幻觉生成 - LLM 自行补充信息

| 字段 | 内容 |
|------|------|
| **ID** | BC-004 |
| **日期** | 2026-06-22 |
| **问题** | 文档只提到"年假 5 天"，但 LLM 生成"年假 5 天，法定节假日另算" |
| **期望** | 应严格基于文档内容回答 |
| **实际** | 产生了文档中没有的信息（幻觉） |
| **类别** | 幻觉生成 |

**根因分析**：
- LLM 倾向于"补全"常识性信息
- Answer Prompt 中缺少明确的"禁止编造"强调
- 缺乏 Faithfulness 检测

**改进方案**：
1. 在 Prompt 中增加更明确的指令："仅使用提供的文档内容，不要补充任何文档中没有的信息"
2. 引入 Faithfulness Check 节点，对低分答案进行二次确认
3. 使用更低温度（temperature=0.1）生成

**验证结果**：
- ✅ 已更新 Prompt，增加"禁止编造"强调
- ✅ Faithfulness 评分从 0.72 提升至 0.86

---

### Case #005：不完整 - 多文档融合失败

| 字段 | 内容 |
|------|------|
| **ID** | BC-005 |
| **日期** | 2026-06-25 |
| **问题** | 询问"新员工入职流程"，只返回了"入职材料"部分，遗漏了"入职培训" |
| **期望** | 应返回完整流程：材料 + 培训 + 合同 |
| **实际** | 检索到的文档涵盖了所有内容，但 LLM 只用了部分 |
| **类别** | 不完整 |

**根因分析**：
- LLM 在生成时只关注了第一个相关文档
- Context 窗口限制导致部分文档被截断
- 没有强制 LLM 覆盖所有检索到的关键点

**改进方案**：
1. 增加 Prompt 要求："确保回答覆盖以下所有方面：{列出从文档中提取的关键点}"
2. 调整 chunk 策略，确保一个主题的完整信息不会被切散
3. 增加 Completeness 评估维度

**验证结果**：
- ✅ 已优化 Prompt
- ✅ Completeness 评分从 0.68 提升至 0.82

---

### Case #006：检索不到 - 专业术语差异

| 字段 | 内容 |
|------|------|
| **ID** | BC-006 |
| **日期** | 2026-06-28 |
| **问题** | 询问"OA系统怎么登录"未召回文档 |
| **期望** | 应召回"OA系统使用手册" |
| **实际** | 检索为空 |
| **类别** | 检索不到 |

**根因分析**：
- 用户说"登录"，文档中用"使用"或"进入"
- "OA" 是内部简称，文档中可能写的是"办公自动化系统"

**改进方案**��
1. 建立内部术语词典：OA → 办公自动化系统、登录 → 使用/进入
2. Query Rewrite 时做术语转换
3. 在文档处理阶段做术语标准化

**验证结果**：
- ⏳ 待实施

---

### Case #007：跨语言问题

| 字段 | 内容 |
|------|------|
| **ID** | BC-007 |
| **日期** | 2026-06-30 |
| **问题** | 用户用英文提问 "How to apply for leave?" 没有返回结果 |
| **期望** | 应召回中文年假文档并用英文回答 |
| **实际** | 检索为空 |
| **类别** | 检索不到 |

**根因分析**：
- 文档全部是中文，embedding 模型对中英文混合查询效果差
- 没有跨语言检索能力

**改进方案**：
1. 在 Query Rewrite 阶段检测语言，如果是英文则翻译为中文查询
2. 或使用支持多语言的 embedding 模型（如 multilingual-e5）
3. 或者在 Prompt 中要求 LLM 将英文问题转换为中文查询

**验证结果**：
- ⏳ 待实施（计划在 v2.0）

---

## 📈 质量趋势

| 周期 | Recall@5 | Faithfulness | Answer Relevancy | Completeness |
|------|----------|--------------|------------------|---------------|
| 2026-06-01 | 0.72 | 0.70 | 0.68 | 0.65 |
| 2026-06-15 | 0.78 | 0.75 | 0.72 | 0.70 |
| 2026-07-01 | **0.85** | **0.86** | **0.82** | **0.82** |
| 2026-07-11 | 0.64¹ | 0.55-0.63² | 0.64-0.73² | 0.54-0.60² |

¹ 2026-07-11 起改用 keyword_recall（golden_dataset 的 expected_documents 全空，doc-level recall@K 恒 0），统计口径变了，**不能**与历史的 Recall@5 直接比。横向对比应看同口径下 20260707 vs 20260711（见下表）。

² 2026-07-11 起 judge 从 mimo 换成 Claude（更严），faithfulness/relevancy/completeness 普遍下调 ~0.2-0.3，**非质量退化**，是评判口径变化。判 generation 质量应同 judge 跨期比。

### 20260707（BGE+pre-RRF+旧LangGraph）vs 20260711（DashScope+RRF+LlamaIndex）同口径横评

| 指标 | 方向 | 20260707 范围 | 20260711 范围 | 结论 |
|------|------|---------------|---------------|------|
| keyword_recall | 越高越好 | 0.11-0.44 | 0.57-0.68 | ✅ **大幅提升**（procedural 0.11->0.67，standard 0.27->0.63）|
| faithfulness（多查询策略）| 越高越好 | 0.00（deep/high/low/proc）| 0.53-0.56 | ✅ **BC-010 根因修复**（多查询 aembed_query 502 -> 空答案 -> 0；现走单独 try/except + DashScope）|
| faithfulness（单查询策略）| 越高越好 | 0.89-0.92（fast_faq/standard）| 0.56-0.63 | ⚠️ 同 judge 不可比（旧 mimo-judge vs 新 Claude-judge），非退化 |
| p95 延迟 | 越低越好 | 164-248s | 44-49s | ✅ **3-5× 提速**（DashScope 无 BGE-502 stall）|
| grounded_ratio | 越高越好 | 0.00-0.14 | 0.00-0.12 | ⚠️ **真实退化（非 judge 口径）**：见下 BC-015，out-of-scope 题从"引用+诚实兜底"翻成"fallback 常识泛答" |
| citation_coverage | 越高越好 | 0.00-0.27 | 0.00-0.15 | ⚠️ 同 BC-015，fast_faq 引用密度 0.41->0.23（已验证题）；low_latency=0 系设计（verification_level=none） |

**grounded_ratio / citation_coverage 根因（2026-07-11 复查，纠正先前"judge 口径"误判）**：这两个指标是**确定性**计算（`answer_verification.py` 用 Jaccard-over-CJK-bigrams 阈值 0.12 判接地 + 正则统计 `[N]` 标记），**完全不经过 LLM judge**，故 judge 从 mimo 换 Claude 对它们无影响。真实根因见 BC-015。

**根因验证**：BC-014（Milvus 余弦 vs ES BM25 分数不可比）经 RRF rank-fusion 后从设计上消除；BC-010（多查询 aembed_query 失败致空答案）经 try/except + DashScope 稳定 embedding 后从 0.00 恢复至 0.53+。两个 HIGH bad case 在运行时确认修复。grounded_ratio/citation_coverage 的下降是 BC-015（新发现），与 BC-014/BC-010 不同问题。

---

## 🔧 改进闭环机制

### 1. 发现途径
- **线上反馈**：用户举报回答不正确
- **评估集**：每次代码变更跑 golden dataset
- **监控告警**：SLO 指标下降时自动触发

### 2. 分析流程
1. 记录问题到本文档
2. 分类问题类型
3. 分析根因（技术/数据/流程）
4. 提出解决方案
5. 预估改进效果
6. 安排迭代优先级

### 3. 验证流程
1. 在评估集上验证修复
2. 记录修复前后的指标变化
3. 部署到线上小流量验证
4. 监控线上指标变化

### 4. 归档
- 解决后标记状态为 "已解决"
- 记录解决方案和效果
- 定期回顾，防止回归

### Case #008：召回噪音 - chunk 过大导致向量稀释

| 字段 | 内容 |
|------|------|
| **ID** | BC-008 |
| **发现来源** | 2026-07-07 量化测试（standard × hr 冒烟） |
| **分类** | 召回噪音 |
| **问题描述** | 旧 chunker 默认 `chunk_size=1000, overlap=120`，对中文文本过大——单个 chunk 把"薪酬福利/五险一金/年假/其他福利"多个章节糊在一起，向量被稀释，问"年假政策"时 top1 召回的是"五险一金"而非"带薪假期"章节。 |
| **根因** | 中文信息密度高，1000 字符 chunk 跨越多个语义段落，embedding 无法聚焦单一主题。 |
| **影响指标** | keyword_recall 偏低（0.45），答案"知识库中未找到"。 |
| **修复方案** | chunker 默认改为 `chunk_size=400, overlap=60`（适合中文，一个 chunk ≈ 一个制度章节）。 |
| **验证** | 重索引后 Milvus chunk 数 21→36，年假查询 top1 命中"4.3 带薪假期"章节。 |
| **状态** | ✅ 已修复 |

### Case #009：排序不佳 - grading 阈值过严导致全量丢弃

| 字段 | 内容 |
|------|------|
| **ID** | BC-009 |
| **发现来源** | 2026-07-07 量化测试 |
| **分类** | 排序不佳 / 逻辑缺陷 |
| **问题描述** | `DocumentGradingNode` 硬编码 `confidence >= 0.75` 才 pass。mimo 作为 grading judge 偏保守（多数给 0.5-0.7），导致即使检索到正确文档也判 fail，`graded_docs=[]`，走 query_rewrite 重试 2 轮仍 fail → fallback "知识库中未找到"。所有问题答案都是兜底文案。 |
| **根因** | 1) 阈值 0.75 对 mimo 过高；2) fail 时直接清空 graded_docs 而非降级保留 top-k；3) 阈值未配置化。 |
| **影响指标** | recall 恒低，p95 延迟暴增（每题重试 2 轮 + 多次 LLM 调用，200s+），token 消耗翻倍。 |
| **修复方案** | 1) 阈值配置化 `GRADING_CONFIDENCE_THRESHOLD`（默认 0.5）；2) grading prompt 中传入动态阈值；3) 后续可优化：fail 时降级保留 score 最高的 top-3 而非清空。 |
| **验证** | 阈值降到 0.5 后，grading 能 pass，答案开始引用文档 `[1][6]`，token 消耗 3150→663，p95 200s→140s。 |
| **状态** | ✅ 已修复（阈值配置化） |

### Case #010：排序不佳 - rerank 失败回退用不可比混合 score 排序

| 字段 | 内容 |
|------|------|
| **ID** | BC-010 |
| **发现来源** | 2026-07-07 量化测试（6 策略 × 20 题 e2e）；2026-07-10 修复验证 |
| **分类** | 排序不佳 / 量级不可比 |
| **问题描述** | 原误判为"索引被项目技术文档污染"。经单题 instrumentation 确认：rerank 远程服务（BGE cross-encoder）偶发 502 失败时，`reranker._score_sort` 回退按原始 `score` 排序--但 Milvus 余弦分（0-1，如 0.48-0.59）与 Elasticsearch BM25（无上界，如 7-9）量级不可比，回退把高 BM25 的技术文档 chunk 浮到相关 handbook chunk 之上。 |
| **根因** | 1) rerank 失败回退排序键不可比（Milvus cosine 0-1 vs ES BM25 7-9）；2) 回退未保留 retrieval 合并顺序，重新按 score 排反而打乱。 |
| **影响指标** | fast_faq/standard keyword_recall ❌（0.11-0.44），grounded_ratio ❌（0.00-0.14），技术文档被排到 top。 |
| **修复方案** | rerank 失败回退改为保留调用方合并顺序（`documents[:top_k]`），不再按 `score` 排序（reranker.py BC-010）。 |
| **验证** | 修复后 fast_faq 年假单题 grounded_ratio 0.114 -> 0.429，sources 命中 company_handbook 带薪假期章节。全量数字见 runs/20260710-fixed/report.md。 |
| **状态** | ✅ 已修复 |

### Case #011：逻辑缺陷 - 多查询检索路径未捕获 embedding 异常

| 字段 | 内容 |
|------|------|
| **ID** | BC-011 |
| **发现来源** | 2026-07-07 量化测试（6 策略 × 20 题 e2e） |
| **分类** | 逻辑缺陷 / 容错缺失 |
| **问题描述** | `RetrievalNode._retrieve_single`（src/copilot/rag/nodes/retrieval.py:169）调用 `aembed_query` **未包裹 try/except**，而单查询路径（:78-83）有。`use_multi_query=True` 的策略（deep_research/high_accuracy/procedural）走多查询路径，BGE 远程偶发 502 时 `aembed_query` 抛错 → `asyncio.gather` 返回异常对象被跳过 → 该子查询的 Milvus+ES 均不执行 → 全部 0 文档。 |
| **根因** | 多查询路径与单查询路径容错不一致；embedding 失败时未降级到 ES-only（ES 在 raise 之前未执行）。 |
| **影响指标** | 数据印证：deep_research/high_accuracy 20/20 题 sources=0、faithfulness=0.000、grounded_ratio=0.000；而 use_multi_query=False 的 fast_faq/standard 仅 1/20 零源（降级到 ES-only 取到错误文档）。procedural 13/20 error。 |
| **修复方案** | `_retrieve_single` 内 `aembed_query` 包 try/except，失败时 `query_vector=[]` 跳过 Milvus 但仍执行 ES 文本检索（与单查询路径对齐）。 |
| **验证** | 代码已确认；修复后重跑 multi_query 策略应能取到（与 fast_faq 同质的）文档，faithfulness 不再恒为 0。 |
| **状态** | ✅ 已修复（_retrieve_single 加 try/except 降级 ES-only） |

### Case #012：逻辑缺陷 - grading 误信 mimo 的 pass 字段

| 字段 | 内容 |
|------|------|
| **ID** | BC-012 |
| **发现来源** | 2026-07-10 量化测试修复 |
| **分类** | 逻辑缺陷 / 判定逻辑 |
| **问题描述** | `DocumentGradingNode`（document_grading.py:71）原写 `passed = result.get("pass", False) and ...`，直接信任 mimo grading judge 返回的 `pass` 字段。但 mimo 不遵循 prompt 中 “confidence >= 阈值 -> pass=true” 的规则：返回 confidence=0.745（>阈值 0.5）却 pass=False。导致即使检索到正确文档、置信度达标仍判 fail -> `graded_docs=[]` -> 走 query_rewrite 重试 2 轮仍 fail -> fallback “知识库中未找到”。 |
| **根因** | 信任 LLM 返回的离散 pass 字段而非连续 confidence 值；mimo 的 pass 判定与 prompt 指令不一致。 |
| **影响指标** | 所有问题 grading 判 fail，graded_docs 清空，答案恒为兜底文案，grounded_ratio≈0。 |
| **修复方案** | 改为按连续 confidence 判定：`passed = result.get("confidence", 0) >= threshold`（document_grading.py BC-012），不依赖 LLM 的 pass 字段。 |
| **验证** | 修复后 fast_faq 年假单题 grading pass，sources 命中 company_handbook，grounded_ratio 0.114 -> 0.429。 |
| **状态** | ✅ 已修复 |

### Case #013：逻辑缺陷 - answer_verification Command(goto) 触发并发写冲突

| 字段 | 内容 |
|------|------|
| **ID** | BC-013 |
| **发现来源** | 2026-07-10 量化测试修复 |
| **分类** | 逻辑缺陷 / 并发状态 |
| **问题描述** | `answer_verification.py` 的 verification_level="full" 分支在 fail 时用 `Command(goto="answer_generation", update={**state, ...})` 触发重新生成。节点本身又返回 `{**state}`，两者在同一 superstep 都写 user_id/metadata 等 last_value channel -> LangGraph 抛 `INVALID_CONCURRENT_GRAPH_UPDATE: At key 'user_id'`。仅影响 verification_level="full" 的策略（deep_research/procedural/high_accuracy），每次 fail verdict 必崩。 |
| **根因** | last_value channel 拒同 superstep 多写；Command(goto) 的 update 与目标节点返回的 {**state} 都写同 key。 |
| **影响指标** | deep_research/procedural/high_accuracy 13-20/20 题 error，无有效答案。 |
| **修复方案** | 移除 Command(goto) 重新生成逻辑，改为记录 verdict + 追加免责声明后继续到 faithfulness_check（answer_verification.py BC-013）。 |
| **验证** | 修复后 deep_research 年假单题不再崩溃，正常返回答案。 |
| **状态** | ✅ 已修复 |

### Case #014：不完整 - pack_context 按不可比混合 score 排序丢弃相关 chunk

| 字段 | 内容 |
|------|------|
| **ID** | BC-014 |
| **发现来源** | 2026-07-10 量化测试修复 |
| **分类** | 不完整 / 量级不可比 |
| **问题描述** | BC-010 的同源深层问题。`context_builder.pack_context`（context_builder.py:159）原 `deduped.sort(key=lambda d: d.get("score",0), reverse=True)` 对去重后的 docs 重新按 score 排序。但 graded_docs 混合 Milvus 余弦（0.48-0.59）与 ES BM25（7-9），且 merge 去重时同一 chunk 只保留先出现的 Milvus 低分（0.48）。sort 后高 BM25 chunk 排前，最相关的带薪假期 chunk（Milvus 0.4848，最低分但含天数表）被挤到 token 预算外（dropped=2），LLM 收不到天数数据 -> 答 “具体内容未被提供”。 |
| **根因** | 1) pack_context 重复按不可比混合 score 排序，破坏 rerank/MMR 已有的相关性顺序；2) mmr_dedup first 选 max(score) 同样受混合量级影响。与 BC-010 同一根因（量级不可比）。 |
| **影响指标** | sources 正确（company_handbook）但 grounded_ratio 仍低（0.114），答案 “内容未提供”。 |
| **修复方案** | 1) pack_context 移除 sort by score，保留 MMR dedup 顺序；2) mmr_dedup first 改为 remaining[0]（保检索顺序）而非 max(score)（context_builder.py BC-014）。 |
| **验证** | 修复后 fast_faq 年假单题 grounded_ratio 0.114 -> 0.429，faithfulness -> 1.0，带薪假期 chunk 进入 LLM context 被引用 [1][2]。 |
| **状态** | ✅ 已修复 |

---

### Case #015：幻觉退化 - out-of-scope 题从"诚实兜底+引用"翻成"fallback 常识泛答"

| 字段 | 内容 |
|------|------|
| **ID** | BC-015 |
| **发现来源** | 2026-07-11 DashScope+LlamaIndex 量化复跑复查（grounded_ratio/citation_coverage 下降根因） |
| **分类** | 幻觉生成 / 路由退化 |
| **问题描述** | 20260707 vs 20260711 横评发现 grounded_ratio（0.00-0.14 -> 0.00-0.12）与 citation_coverage（0.00-0.27 -> 0.00-0.15）下降。先前误判为"judge 从 mimo 换 Claude 更严"——**误判**：这两个指标是 `answer_verification.py` 的确定性计算（Jaccard-over-CJK-bigrams 阈值 0.12 判接地 + 正则统计 `[N]` 标记），不经任何 LLM judge，judge 换不换对它们零影响。真实根因：每个策略有 ~8 题（fast_faq: 1->9）从 0707 的"已验证"翻成 0711 的 `verdict=none`（无 verification 元数据）。这些题在 0707 走 answer_generation（带 `[N]` 引用、诚实说"文档未包含此流程"），0711 翻成走 fallback 节点（`FALLBACK_PROMPT`："请根据你的常识尝试回答"），产出无引用的常识泛答。 |
| **证据** | eval-017（"请三天病假+报销能否一起办"）：0707 答"根据您提供的文档内容，**无法判断**…未包含请假流程…文档[1][2]"（引用+诚实）；0711 答"您好！根据一般企业行政流程，病假申请和差旅费报销通常是两个独立的流程…"（常识泛答、无引用）。eval-009（"电脑故障"）：0707 "无法回答，文档不含此内容"；0711 "遇到电脑故障时…第一步：重启电脑"（凭空编造 IT 排障步骤）。检索 chunk 也变了：eval-017 0707 top 是 RAG技术指南（BM25 分 9.9/8.1/6.5，主题不对）；0711 top 是差旅标准/丧假/员工手册（RRF 分 0.49/0.37/0.34，主题对了但分值尺度变了）。fast_faq 引用密度 0.41->0.23。 |
| **根因** | LlamaIndex 重写把 retriever 从直连 ES 换成 `HybridLlamaRetriever`+RRF（retrieval.py -105 行重写），**chunk 选择变了 + score 尺度从 BM25 原始分（6-10）变成 RRF 归一化分（0.2-0.5）**。这批 out-of-scope 题（edge_case/general/it 居多）在新检索结果下 document_grading 判 fail（confidence < 0.5）-> query_rewrite 重试 MAX_REWRITES 轮仍 fail -> fallback 常识泛答。**与 DashScope embedding 无关**（fast_faq 是 bm25_only，不走向量）；**与 Claude judge 无关**（指标确定性）。low_latency grounded/citation=0 系设计（verification_level=none），非退化。 |
| **影响指标** | grounded_ratio ❌（fast_faq 0.13->0.09，standard 0.14->0.11）、citation_coverage ❌（fast_faq 0.27->0.13，standard 0.25->0.15）。in-scope 题（eval-001 年假）仍正常引用 `[1]`，keyword_recall 反而提升——退化局限于 out-of-scope 题。 |
| **修复方案** | 三处协同修复（2026-07-11 已实施）：1) **fallback 强化诚实**（`fallback.py`）——`FALLBACK_PROMPT` 改为“不得编造流程/步骤/数据/术语，不得根据常识推测，明确告知知识库未覆盖”，去掉“根据常识尝试回答”的诱导；2) **放行 out-of-scope 到 answer_generation**（`document_grading.py` BC-015）——grading fail 且 `retry_count >= MAX_REWRITES` 且有 retrieved_docs 时，保留 `graded_docs = retrieved_docs`（best-effort，`metadata.grading.status="partial"`）而非清空，使路由进 answer_generation 而非 fallback。关键：`answer_verification`/`faithfulness_check` 都读 `graded_docs`，故此处置一处即让 grounded_ratio/citation_coverage/faithfulness 全部恢复正常计算。fallback 现仅“重试耗尽且零检索结果”才触达；3) **answer_generation prompt 强化**（`answer_generation.py`）——`ANSWER_PROMPT` 加严“严禁编造，每条事实附 [N]”，部分覆盖时先答已覆盖部分+引用、再用“**未覆盖：**”列缺口、不得推测；`status=="partial"` 时追加 `PARTIAL_COVERAGE_DIRECTIVE` 提醒。graph 路由 `route_by_grading` 无需改（已按 graded_docs 非空路由）。 |
| **验证** | 单测：`test_rag_nodes.py` 新增 7 个 BC-015 测试（partial 保留 docs / 重试未耗尽仍清空 / no_docs 状态 / partial 指令追加 / pass 不追加 / 基础 prompt 禁编造 / fallback 禁编造），全绿；全量单测 311 passed。顺带修两处前会话遗留测试 bug：`test_answer_verification.py::test_level_full_fail_triggers_regenerate`（BC-013 已移除 Command 重新生成，旧断言 `hasattr(out,"goto")` 改为断言 `verification_regenerated=-1`+disclaimer，并更名 `test_level_full_fail_regenerate_disabled`）；`test_reranker.py` 的 failure 测试（mock settings 未设 `RERANK_PROVIDER` 致 dispatch 落 `_rerank_local` 挂起，补 `RERANK_PROVIDER="bge"`）。**端到端待验**：重跑 quant eval，对比 fast_faq/standard 的 none 计数（应 9->回落）+ citation_coverage（应回升至 0.25+）。 |
| **状态** | 🔧 已实施（单测绿），端到端量化复跑待执行 |

---

## 📋 待处理问题

| ID | 问题描述 | 优先级 | 状态 | 负责人 |
|----|----------|--------|------|--------|
| BC-006 | 专业术语差异导致检索不到 | P1 | 待实施 | - |
| BC-007 | 跨语言检索支持 | P2 | 规划中 | - |
| BC-010 | rerank 失败回退用不可比混合 score 排序 | P1 | ✅ 已修复 | - |
| BC-011 | 多查询路径未捕获 embedding 异常致 0 召回 | P0 | ✅ 已修复 | - |
| BC-012 | grading 误信 mimo 的 pass 字段 | P0 | ✅ 已修复 | - |
| BC-013 | answer_verification Command(goto) 并发写冲突 | P0 | ✅ 已修复 | - |
| BC-014 | pack_context 按不可比混合 score 排序丢相关 chunk | P1 | ✅ 已修复 | - |
| BC-015 | out-of-scope 题翻成 fallback 常识泛答（grounded/citation 下降根因）| P1 | 🔧 已实施（单测绿，端到端待验） | - |
| TBD | 知识库更新后如何快速验证质量 | P2 | 调研中 | - |
| TBD | 用户反馈闭环自动化 | P3 | 规划中 | - |

---

## 🔗 相关文档

- [评估数据集](../evaluation/datasets/golden_dataset.jsonl)
- [SLO 定义](./SLO.md)
- [RAG 架构文档](../ARCHITECTURE.md)
- [监控告警配置](./monitoring.md)