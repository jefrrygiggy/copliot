# RAG（检索增强生成）技术指南

## 什么是 RAG

RAG（Retrieval-Augmented Generation，检索增强生成）是一种将大语言模型（LLM）与外部知识源结合的技术范式。它通过在推理时动态检索相关文档，弥补 LLM 在知识时效性、领域专业性和事实准确性上的不足。

**核心价值**：
- 减少幻觉：答案有真实文档支撑，非凭空捏造
- 知识可更新：更新向量库即可更新知识，无需重新训练模型
- 来源可追溯：每个回答都可以标注出处
- 成本可控：无需为每个场景微调大模型

## RAG 的架构组成

### 1. 离线阶段（索引构建）

```
原始文档 → 文档清洗 → 文本分块（Chunking） → Embedding 向量化 → 写入向量数据库
```

**关键参数**：
- 分块大小（chunk_size）：通常 510-1000 个 token，视文档结构选择
- 分块重叠（chunk_overlap）：50-200 token，避免段落被截断导致语义丢失
- Embedding 模型选择：中文场景常用 BAAI/bge-large-zh-v1.5（1024 维向量）

### 2. 在线阶段（检索 + 生成）

```
用户提问 → Query 改写 → 混合检索（向量 + 全文） → 去重排序 → 重排 → LLM 生成最终答案
```

## 检索策略对比

| 策略 | 原理 | 优点 | 缺点 | 适用场景 |
|------|------|------|------|----------|
| 纯向量检索 | Embedding 余弦相似度 | 语义理解好 | 数字、专有名词弱 | 开放域问答 |
| BM25 全文检索 | 词频/逆文档频率 | 精确匹配强 | 语义泛化差 | 关键词查询 |
| 混合检索（Hybrid） | 向量 + BM25 的 RRF 融合 | 综合优势 | 系统复杂度高 | 企业复杂场景 |
| 混合检索 + Reranker | 融合后过rerank 精排 | 精度最高 | 增加延迟 | 高精确率场景 |

## 重排序（Reranker）

检索返回 Top50 候选后，使用 Reranker 进行精排，取 Top5-10 送入 LLM。

常用模型：
- BAAI/bge-reranker-large：中英文通用，效果均衡
- BAAI/bge-reranker-v2-m3：多语言，更轻量
- Cohere Rerank：商业 API，精度最高

RRF（Reciprocal Rank Fusion）融合公式：
```
RRF_score(d) = Σ 1 / (rank_i(d) + k)
```
其中 k=60 为经验常数，避免头部排名波动过大。

## 常用向量数据库

| 数据库 | 定位 | 时延 | 适合规模 |
|--------|------|------|----------|
| Milvus | 分布式、高性能 | < 10ms | 亿级向量 |
| Qdrant | Rust 实现，高效 | < 5ms | 亿级 |
| Pinecone | 全托管 SaaS | < 20ms | 百万 - 十亿级 |
| Chroma | 轻量级，易上手 | < 50ms | 十万级之内 |
| MySQL + rank_bm25 | 小中型语料库内进程 BM25 | 取决于语料规模 | 十万级以内更合适 |

## RAG 评估指标

### 检索层指标
- **Recall@K**：前 K 个结果中召回相关文档的比例
- **MRR（平均倒数排名）**：首个相关文档排名的倒数
- **nDCG@K**：排序质量

### 生成层指标
- **Faithfulness（忠实度）**：答案与原文的一致性
- **Answer Relevancy（答案相关性）**：答案是否切中问题
- **Context Precision（上下文精度）**：送入 LLM 的内容中有多少是真正有用的
- **Completeness（完整性）**：答案是否覆盖所有必要信息

## 常见问题与失败模式

### 1. 检索失败
- 原因：分块过小导致上下文缺失；Embedding 模型领域不匹配
- 方案：增大 chunk_overlap；领域 Embedding 微调；Multi-Query 扩展

### 2. 生成幻觉
- 原因：LLM 在文档中找不到答案时自行编造
- 方案：强化 System Prompt（"请仅基于提供文档回答"）+ Reranker 精排 + 答案验证层

### 3. 跨文档推理困难
- 原因：问题需要综合多个文档的信息，但每次只检索到单文档片段
- 方案：引入 Multi-hop RAG、Graph RAG 等高级策略

### 4. 时效性差
- 原因：数据库停留在旧版本
- 方案：通过 Outbox + CDC 机制实现实时增量索引

## 本公司 RAG 架构实践

公司内部 RAG 系统采用以下技术栈：

```
FastAPI 服务
    ↓
LangGraph 状态机
    ├── 意图分析：分类为 chat / knowledge / action_required
    ├── Multi-Query 扩展：LLM 生成 3-5 个查询变体
    ├── 混合检索：Milvus 向量 + MySQL 语料上的进程内 BM25 并行
    ├── RRF 融合 + BGE Reranker 精排
    ├── ContextBuilder（MMR 去重 + Token 预算填充）
    ├── 可配置 LLM 生成最终答案
    └── Faithfulness 检查（Faithfulness Check Node）

异步索引链路：
文档上传 → MinIO + MySQL Outbox → RabbitMQ → 解析（Python）→ Embedding（BGE）→ Milvus
```

**技术亮点**：
- 双路容错：Milvus 与 BM25 单路故障时保留另一条检索结果，双路失败则安全兜底
- 查询缓存：Redis key 同时包含租户、ACL 指纹、语料版本、策略和问题，避免越权复用
- 审计日志：所有工具调用和问答全链路可追溯
- 知识缺口自动发现：无答案问题自动标记待补充
