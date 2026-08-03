# 1～3 小时：LangGraph 可信问答、确定性路由与 SSE

## 本阶段目标

完成本阶段后，应能：

- 画出知识问答 9 节点主链路和关键条件分支；
- 解释为什么使用 LangGraph，而不是一条普通 Chain；
- 说清 Redis Checkpoint 保存什么、何时能恢复；
- 准确描述六档策略及零 LLM 路由边界；
- 解释最多两次改写、规则验证、忠实度检查和安全兜底；
- 解释 Token 级 SSE 与客户端断连取消。

## 1. “9 节点”与完整图的关系

简历按可信知识问答功能统计 9 个节点：

1. `intent_analysis`：意图识别；
2. `query_understanding`：查询理解；
3. `retrieval`：混合检索；
4. `document_grading`：文档评分；
5. `query_rewrite`：查询改写；
6. `answer_generation`：答案生成；
7. `answer_verification`：规则验证；
8. `faithfulness_check`：忠实度检查；
9. `fallback`：安全兜底。

当前完整图还注册了：

- `chat`：普通闲聊；
- `clarification`：问题含糊时请求澄清；
- `action_executor`：需要工具操作时执行或进入审批。

因此严谨说法是：

> 简历中的 9 节点是知识问答可信主链路；完整 StateGraph 一共有 12 个注册节点，其中 3 个是非知识问答分支。

## 2. 图的条件流转

```text
START
  ↓
intent_analysis
  ├─ chat ─────────────────────────────→ END
  ├─ ambiguous → clarification ────────→ END
  ├─ action_required → action_executor → END
  └─ knowledge
        ↓
query_understanding
        ↓
retrieval
        ↓
document_grading
  ├─ 有合格文档 → answer_generation
  │                   ↓
  │             answer_verification
  │                   ↓
  │             faithfulness_check → END
  │
  ├─ 无合格文档且重试 < 2
  │       ↓
  │  query_rewrite ─────────→ retrieval
  │
  └─ 无结果且不能继续 → fallback → END
```

评分节点还有一个重要细节：两轮改写耗尽后，如果仍有部分相关文档，会保留最佳结果并标记 `partial`，让生成节点明确回答“已覆盖部分”和“未覆盖部分”；只有完全没有结果时才进入 `fallback`。

## 3. 状态中保存什么

`AgentState` 主要包含：

| 状态 | 用途 |
|---|---|
| `user_id`, `session_id` | 身份、会话和 Checkpoint 线程标识 |
| `question` | 原始问题 |
| `rewritten_question` | 当前检索问题 |
| `intent` | chat、knowledge、ambiguous、action_required |
| `retrieved_docs` | 混合召回和重排后的文档 |
| `graded_docs` | 评分通过或最终保留的文档 |
| `answer` | 当前答案 |
| `faithfulness_score` | 忠实度结果 |
| `retry_count` | 查询改写次数 |
| `accessible_document_ids` | 本次请求的 ACL 可见集合快照 |
| `metadata` | 策略、引用、校验、追踪、安全等扩展信息 |

节点应该返回状态补丁。状态让分支、重试、恢复和审计都围绕同一份数据进行，而不是靠函数间隐式参数传递。

## 4. 为什么使用 LangGraph

普通线性 Chain 难以清晰表达：

- 意图分流；
- 文档评分后的 pass/retry/fail；
- 有上限的查询改写循环；
- 节点级状态保存；
- 中断后继续；
- 工具执行和人工审批等扩展分支。

标准回答：

> LangGraph 把流程建模为状态、节点和条件边，适合有循环、有分支、有恢复要求的问答工作流。节点职责可单测，状态可以持久化，执行轨迹也更容易追踪。普通 Chain 更适合固定的线性调用。

## 5. Checkpoint 与断点恢复

项目启动时尝试初始化 `AsyncRedisSaver`：

```text
Redis 可用 → 使用 Redis Checkpointer，支持跨请求和进程重启后的状态恢复
Redis 不可用 → 降级 InMemorySaver，当前进程仍可运行，但不具备跨进程持久恢复
```

Checkpoint 保存的是图执行状态，例如当前问题、已检索文档、重试次数、答案和 metadata，而不仅是聊天历史。

面试时要主动说明两个边界：

1. 必须使用稳定的 `thread_id/session_id` 才能找到同一执行线程；
2. Checkpoint 使状态可恢复，不代表所有外部副作用自动 Exactly-once。工具调用、消息发布等仍需自己的幂等设计。

## 6. 六档确定性策略

六档策略全部保留 Hybrid Search 和 Rerank，差异主要是候选规模、多查询、缓存、验证级别和上下文预算。

| 策略 | 典型问题 | 召回/Rerank | Multi-query | 验证 | 上下文 | 缓存 |
|---|---|---:|---|---|---:|---|
| `fast_faq` | 简单 FAQ | 8 / 5 | 否 | basic | 1500 | 是 |
| `standard` | 默认知识问题 | 20 / 8 | 否 | basic | 3000 | 是 |
| `procedural` | 如何、步骤、流程 | 25 / 10 | 是 | full | 4000 | 是 |
| `deep_research` | 对比、分析、复杂问题 | 40 / 15 | 是 | full | 6000 | 否 |
| `low_latency` | 明确低延迟预算 | 8 / 5 | 否 | none | 2000 | 是 |
| `high_accuracy` | 复杂且不限延迟 | 40 / 15 | 是 | full | 6000 | 否 |

路由优先级：

```text
显式 strategy 参数
→ latency_budget=low
→ chat/ambiguous 快路径
→ 规则复杂度 simple/moderate/complex
→ FAQ、流程、对比、定义关键词
→ 默认 standard
```

复杂度使用问题长度、分句数量和“分析、对比、为什么、风险”等标记判断。

### “零 LLM 开销”的准确解释

> 仅策略选择阶段不调用 LLM，因此不会增加模型 Token 和网络延迟，且结果确定、可复现、可单测。策略选定后的 Multi-query、查询改写、生成和 full 忠实度检查仍可能调用 LLM。

不要说“整个 9 节点链路零 LLM”。

## 7. 为什么最多改写两次

第一次召回不足可能由口语表达、关键词不足、简称或指代造成。查询改写会保留原意并补充企业术语，例如：

```text
“怎么报销”
→ “员工差旅报销申请流程、审批要求和材料清单”
```

但改写次数不能无限增加：

- 每次会增加 LLM 和检索延迟；
- 改写次数越多，语义漂移概率越高；
- 边际收益快速下降；
- 用户需要可预测的响应时间。

因此最多两轮，并通过策略验证级别和延迟预算控制是否允许进入改写。

## 8. 三层可信治理

### 8.1 生成前

- 文档评分过滤不相关上下文；
- 上下文构建进行去重、来源多样性和 Token 预算控制；
- Prompt 强制只基于文档、事实后附引用；
- 部分覆盖必须明确列出未覆盖内容。

### 8.2 生成后规则验证

`answer_verification` 使用确定性规则计算：

- grounded ratio；
- citation coverage；
- 未接地句子；
- 可疑幻觉实体；
- pass/warn/fail verdict。

`none` 跳过；`basic` 和 `full` 记录不同强度的诊断信息。当前实现中 full 失败后的自动重新生成已关闭，避免 LangGraph 并发状态写冲突；验证结果用于诊断、评测和知识缺口信号。

### 8.3 忠实度检查

- 非 full 策略复用确定性 grounding 结果，避免额外 LLM；
- full 策略调用温度为 0 的 LLM，对答案与文档的一致性评分；
- 低于 0.8 时写入 hallucination 类型的 knowledge gap 信号。

## 9. 安全兜底

可信兜底的核心回答是：

> 知识库当前未覆盖这个问题，我不能基于常识推测或编造答案。请补充相关权威文档，或提供更具体的公司制度、政策或流程范围后重试。

需要区分两种情况：

- 图内“检索无依据”：进入可信 `fallback`，明确拒绝猜测；
- 整个 RAG 引擎发生基础设施异常：Chat Service 当前会发送 `rag_degraded` 事件，并把通用回复显式标注为“未经知识库验证”。

第二种不是可信知识答案，只是产品可用性降级。面试时可提出后续收紧方案：对制度、财务、安全等高风险问题禁止通用 LLM 降级，只返回服务不可用。

## 10. Token 级 SSE 与断连取消

流式链路：

```text
模型流式回调/astream
→ RAG Engine 产生 token 事件
→ ChatService 转换为结构化事件
→ FastAPI StreamingResponse
→ 浏览器逐 token 展示
```

客户端断开后：

1. Router 使用 `request.is_disconnected()` 检测断连；
2. `finally` 中调用 ChatService 异步生成器的 `aclose()`；
3. ChatService 再关闭直接持有的 Engine 生成器；
4. `CancelledError` 不被吞掉，沿调用链传播；
5. 避免用户关闭页面后，后台仍继续消耗模型资源。

为什么必须持有最底层生成器：

> 仅关闭外层包装生成器，不一定能关闭正停在 `yield` 的模型流。项目保留 Engine Iterator 的直接引用，在 finally 中显式 `aclose()`，把取消信号传到底层。

## 11. 源码入口

- 图定义：[graph.py](../../src/copilot/rag/graph.py)
- 状态：[state.py](../../src/copilot/rag/state.py)
- 策略路由：[orchestrator.py](../../src/copilot/rag/orchestrator.py)
- 查询改写：[query_rewrite.py](../../src/copilot/rag/nodes/query_rewrite.py)
- 答案生成：[answer_generation.py](../../src/copilot/rag/nodes/answer_generation.py)
- 规则验证：[answer_verification.py](../../src/copilot/rag/nodes/answer_verification.py)
- 忠实度检查：[faithfulness_check.py](../../src/copilot/rag/nodes/faithfulness_check.py)
- SSE接口：[router.py](../../src/copilot/interfaces/chat/router.py)
- 流式应用服务：[service.py](../../src/copilot/application/chat/service.py)

## 12. 本阶段自测

不看文档，分别用 60～90 秒回答：

1. 为什么是 9 节点，但代码里能看到 12 个节点？
2. LangGraph 相比普通 Chain 的价值是什么？
3. Redis 挂了后是否还能问答，是否还能跨进程恢复？
4. 零 LLM 路由到底哪些地方不用 LLM？
5. 六档策略之间改变了哪些参数？
6. 为什么最多改写两次？
7. 规则验证与忠实度检查有什么区别？
8. 浏览器断开后，如何停止底层模型生成？

验收标准：不会把 Checkpoint 说成消息队列，不会把规则路由说成全链路零 LLM，不会声称验证失败一定自动重新生成。

