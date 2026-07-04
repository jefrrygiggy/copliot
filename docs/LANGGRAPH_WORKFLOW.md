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

Faithfulness Check

↓

END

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

QueryRewrite --> RetrievalNode

GenerateAnswer --> FaithfulnessCheck

FaithfulnessCheck --> END
```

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

2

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

Milvus

*

Elasticsearch

↓

Merge

↓

Top20

输出：

retrieved_docs

---

# RBAC Filter

检索前执行权限过滤。

过滤条件：

tenant_id

department_id

role

document_acl

禁止返回无权限内容。

---

# DocumentGradingNode

目标：

判断检索结果是否足够回答问题。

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

最大重试：

2次

超过后：

进入降级策略

---

# FallbackNode

触发条件：

连续检索失败。

策略：

直接调用LLM回答。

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

PostgreSQL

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
