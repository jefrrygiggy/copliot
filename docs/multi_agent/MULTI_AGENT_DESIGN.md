# Multi-Agent 能力边界与执行链路

> 状态：已实现。本文档描述当前代码，而不是早期设计草案。

## 1. 设计目标

系统采用“能力路由 + Supervisor 规划 + 专家节点”的结构。简单请求不为了展示
Multi-Agent 而增加额外调用；复杂请求才由 Supervisor 拆解为带依赖的计划。

四个节点代表四种互斥能力：

| 能力 | 负责 | 不负责 |
|---|---|---|
| Research | 只读检索、证据归纳、带引用回答 | 文档/权限修改、质量统计 |
| Knowledge Ops | 用户明确要求的知识库管理操作 | 自由问答、RAG 评测、知识缺口统计 |
| Quality / Governance | RAG 评测、知识缺口统计与治理建议 | 文档/权限修改 |
| Reviewer | 复核已有 Research 结论与证据 | 检索新事实、调用业务工具 |

能力目录定义在 `src/copilot/multi_agent/capabilities.py`。Supervisor 的提示词、
计划白名单和 Ops 工具白名单均从代码边界出发，而不是只依赖自然语言约束。

## 2. 请求路由

```text
用户请求
  ├─ 单一知识问答 ───────────────→ RAG 快路径
  ├─ 单一管理操作 ───────────────→ Ops 单步计划
  ├─ 单一评测/知识缺口分析 ──────→ Quality 单步计划
  └─ 多阶段或多能力任务 ─────────→ Supervisor 规划
```

路由模型不可用时，`router.py` 使用确定性关键词规则降级。旧版路由值
`analyst` 会被规范化为 `quality`。

## 3. Supervisor 规划

Supervisor 最多生成 5 个步骤，每个步骤包含：

- `agent`：要使用的能力；
- `task`：该能力需要完成的具体任务；
- `depends_on`：必须先完成的步骤；
- `parallel_groups`：依赖满足后可以并行发送的步骤组。

解析器会执行以下代码级校验：

1. 未知能力降级为 Research；
2. 旧名称 `analyst` 迁移为 `quality`；
3. 删除前向依赖和非法依赖，避免循环；
4. Reviewer 自动补齐对前序 Research 步骤的依赖；
5. `Send` 只派发依赖已经满足的步骤。

## 4. Reviewer 的触发策略

Reviewer **由 Supervisor 的 LLM 选择**，不是每个回答都强制执行。适用场景：

- 跨多份文档形成结论；
- 涉及金额、制度、合规等高风险内容；
- 不同检索结果可能冲突；
- 用户明确要求复核或验证。

简单 FAQ 不调用 Reviewer。代码负责保证它只能读取已有 Research 输出，并且在
Research 完成后运行。Reviewer 复用 Research 已产生的 verification 与
faithfulness 诊断；旧 checkpoint 没有诊断时才补做检查。多条 Research 输出取
最低忠实度，并保留被复核的步骤编号。

## 5. 各能力的执行契约

### Research

Research 复用完整 LangGraph RAG 子图，并使用
`{session_id}:research:{step_index}` 隔离 checkpoint。子图入口强制使用
`knowledge` 意图，不能误入 Action Executor。输出包括：

- `answer`；
- `sources`；
- `citations`；
- `claims`（句子级结论及引用编号）；
- `faithfulness_score`；
- `verification`。

### Knowledge Ops

Ops 只向模型暴露以下工具：

- `list_documents`；
- `get_document_detail`；
- `upload_document`；
- `update_document_acl`；
- `resolve_knowledge_gap`。

即使模型返回了 `run_evaluation` 或 `list_knowledge_gaps`，代码也会以
`capability_boundary_violation` 拒绝执行。高风险工具先触发 LangGraph
`interrupt()`，审批通过后仍由 `ToolExecutor` 做权限校验和审计。输出记录工具名、
风险级别、参数哈希和执行状态，不回显敏感参数。

### Quality / Governance

Quality 直接复用 `EvaluationService` 和 `KnowledgeGapService`，只执行评测与统计，
不注册任何写工具。旧类 `AnalystAgent` 和旧图节点 `analyst` 暂时保留，用于恢复
升级前的 Redis checkpoint；新请求统一使用 `quality`。

### Reviewer

Reviewer 不拥有工具注册表，也不进行新一轮检索。它只检查计划依赖指向的
Research 输出，返回 `pass / warn / fail`、最低忠实度和验证明细，供 Supervisor
综合最终回答。

## 6. 并行、恢复与人工审批

无依赖步骤通过 LangGraph `Send` 并发执行。`agent_outputs` 与 `handoff_count` 使用
reducer 合并分支结果，每个输出携带原始 `step_index`，因此不会因完成顺序不同而
错配。图使用 Redis Checkpointer；不可用时降级为进程内 Checkpointer。

Ops 的高风险操作通过 `interrupt()` 暂停，审批接口恢复同一个 `thread_id`。
工具权限、租户范围和审计仍由 `ToolExecutor` 再次校验，不能依赖模型判断授权。

## 7. 关键实现文件

- `src/copilot/multi_agent/capabilities.py`
- `src/copilot/multi_agent/router.py`
- `src/copilot/multi_agent/supervisor.py`
- `src/copilot/multi_agent/orchestrator.py`
- `src/copilot/multi_agent/experts/research.py`
- `src/copilot/multi_agent/experts/ops.py`
- `src/copilot/multi_agent/experts/quality.py`
- `src/copilot/multi_agent/experts/reviewer.py`

对应运行时契约测试位于 `tests/unit/test_multi_agent_runtime.py`。
