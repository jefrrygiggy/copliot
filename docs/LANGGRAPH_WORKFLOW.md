# LANGGRAPH_WORKFLOW.md

# Agentic RAG Workflow Design

## Overview

本系统采用 Agentic RAG 架构。

目标：

不仅执行简单的：

Query → Retrieve → Generate

而是通过多阶段决策提高：

* Recall
* Faithfulness
* Answer Quality

核心流程：

START

↓

Intent Analysis

↓

Hybrid Retrieval

↓

Document Grading

↓

Query Rewrite

↓

Answer Generation

↓

Rule Verification

↓

Faithfulness Check

↓

END / Safe Fallback

知识问答主链按职责计为 8 个阶段：意图识别、混合检索、证据门、
一次有界查询改写、答案生成、规则验证、忠实度检查、安全兜底。
Chat、Clarification 与 Action Executor 是意图分流支路。复杂问题的拆解
由外层 Multi-Agent Supervisor 负责，Research 内不再重复做查询理解和多查询扩展。
外层能力路由区分 `rag_fast / ops / analyst / multi_agent`：单一操作和统计任务
直接预置对应专家计划，复杂请求才交给 Supervisor 拆解。Supervisor 使用
LangGraph `Send` 并行派发同一 `parallel_group` 中依赖已满足的步骤，专家输出
通过 reducer 按 `step_index` 合并。

---

# Workflow Graph

```mermaid
graph TD

START --> IntentAnalysis

IntentAnalysis -->|chat| ChatNode

IntentAnalysis -->|knowledge| RetrievalNode

IntentAnalysis -->|ambiguous| ClarificationNode

RetrievalNode --> DocumentGrading

DocumentGrading -->|pass| GenerateAnswer

DocumentGrading -->|retry| QueryRewrite

DocumentGrading -->|empty after max 1 rewrite| SafeFallback

QueryRewrite --> RetrievalNode

GenerateAnswer --> RuleVerification

RuleVerification --> FaithfulnessCheck

FaithfulnessCheck --> END

SafeFallback --> END
```

图在进程启动时优先连接 Redis `AsyncRedisSaver`，checkpoint `thread_id`
绑定 `tenant_id:user_id:session_id`，从而支持安全域内断点恢复；Redis 不可用
时降级为 `InMemorySaver`。

进入图前，规则路由器按 intent、复杂度、关键词和 latency budget 在
`fast_faq / standard / procedural / deep_research / low_latency /
high_accuracy` 六档策略中选择，全程不调用 LLM。六档均执行 Dense + BM25
单查询混合检索，差异体现在 top-k、缓存、上下文预算、来源多样性和验证深度。

---

# State Definition

Graph State

```python
class AgentState(TypedDict):

    user_id: str

    session_id: str

    question: str

    rewritten_question: str

    intent: str

    retrieved_docs: list

    graded_docs: list

    answer: str

    faithfulness_score: float

    retry_count: int

    metadata: dict
```

---

# State Fields

## user_id

当前用户ID

用于：

* RBAC权限过滤
* 审计日志

---

## session_id

会话ID

用于：

* 会话记忆
* LangGraph Checkpoint

---

## question

原始用户问题

例如：

报销怎么申请

---

## rewritten_question

改写后的问题

例如：

员工差旅报销申请流程及审批节点

---

## intent

问题类型

枚举：

* chat
* knowledge
* ambiguous

---

## retrieved_docs

检索结果

结构：

```python
[
  {
      "id": "...",
      "score": 0.91,
      "content": "...",
      "source": "employee_handbook.pdf"
  }
]
```

---

## graded_docs

通过质量评估后的文档

用于生成最终答案。

---

## retry_count

重试次数

默认：

0

最大：

1

---

# Node Design

## IntentAnalysisNode

职责：

判断问题类型。

输出：

chat

knowledge

ambiguous

---

示例：

你好

↓

chat

---

报销制度是什么

↓

knowledge

---

怎么办

↓

ambiguous

---

# ChatNode

处理闲聊问题。

流程：

Question

↓

LLM

↓

Answer

不进入RAG流程。

---

# ClarificationNode

处理模糊问题。

示例：

用户：

报销怎么办

返回：

请问您想了解：

1. 差旅报销
2. 采购报销
3. 招待费报销

---

# RetrievalNode

执行Hybrid Search。

流程：

Question

↓

Milvus dense

+

MySQL chunks → in-process BM25

↓

RRF fusion + chunk-id deduplicate + rerank + per-document cap

↓

Top20

输出：

retrieved_docs

---

# Retrieval ACL Pre-filter

检索前执行权限过滤。

过滤条件：

tenant_id

department_id

role

document_acl

禁止返回无权限内容。

父块扩展完成后、上下文送入 LLM 前，再执行一次 fail-closed Context Guard。
因此权限模型是“存储层预过滤 + 最终上下文边界”，不再在 Rerank 后做重复过滤。

---

# DocumentGradingNode

目标：

判断检索结果是否足够回答问题。`basic/none` 策略复用 Reranker 分数，
不增加 LLM；仅 `full` 策略调用 LLM 判断覆盖度。

输入：

retrieved_docs

输出：

pass

或

retry

---

评估维度：

* Relevance
* Coverage
* Confidence

---

判定条件：

score >= 0.75

PASS

否则：

RETRY

---

# QueryRewriteNode

改写问题。

目标：

提高召回率。

示例：

原问题：

怎么报销

改写：

员工差旅报销申请流程和审批要求

---

最大重试：1 次

超过后：

进入降级策略

---

# FallbackNode

触发条件：

连续检索失败。

策略：

返回确定性的“知识库未覆盖”拒答，不允许脱离文档调用 LLM 猜测。

同时：

记录Knowledge Gap。

---

记录：

question

reason

timestamp

---

# GenerateAnswerNode

输入：

question

graded_docs

生成：

结构化答案

---

Prompt要求：

引用来源

标记不确定内容

禁止编造

---

输出：

answer

---

# FaithfulnessCheckNode

目标：

检测答案是否忠于检索内容。

输入：

answer

graded_docs

输出：

faithfulness_score

---

阈值：

0.8

---

若低于：

0.8

记录：

knowledge_gap

hallucination_event

---

# Memory Design

## Short-Term Memory

Redis

缓存：

* 最近消息
* 当前上下文

---

## Long-Term Memory

MySQL

存储：

* 会话摘要
* 历史会话

---

## Summary Compression

超过：

20轮对话

触发：

Conversation Summary

保留：

关键事实

删除：

低价值历史消息

---

# Checkpoint Design

LangGraph Checkpointer

实现：

RedisSaver

---

保存：

AgentState

Node Status

Retry Count

---

支持：

异常恢复

流程恢复

断点续跑

---

# Knowledge Gap Integration

以下情况自动创建Gap：

1. 检索为空

2. 检索质量过低

3. Faithfulness低于0.8

4. 用户点踩

记录：

question

user_id

gap_type

frequency

---

# Metrics

Prometheus Metrics

## Retrieval Latency

检索耗时

---

## Generation Latency

生成耗时

---

## Cache Hit Rate

缓存命中率

---

## Faithfulness Score

平均真实性得分

---

## Gap Count

知识缺口数量

---

## Rewrite Rate

Query Rewrite触发率

---

# Future Extensions

未来可扩展：

## SQL Agent

查询业务数据库

---

## Workflow Agent

查询审批流程

---

## Ticket Agent

创建工单

---

## MCP Tool Agent

调用外部MCP能力

无需修改现有Graph结构。
