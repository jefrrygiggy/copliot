# 04 · Supervisor 多智能体编排（简历亮点 3）

> **简历原文**：构建 Supervisor Multi-Agent 编排体系：根据任务类型自动分流至知识问答、运维操作、质量分析或多 Agent 协作流程，支持任务拆解、依赖控制、并行执行及高风险操作人工审批；模型不可用时可自动切换至规则兜底。
>
> **核对结论**：✅ 逐点均有代码实现与 22 个单元测试支撑。

代码位置：`src/copilot/multi_agent/`（supervisor.py / capabilities.py / engine.py / orchestrator.py / router.py / state.py + experts/）；设计说明 `docs/multi_agent/MULTI_AGENT_DESIGN.md`。

## 1. 能力目录（代码级，非 prompt 级）

`capabilities.py` 用冻结 dataclass 把 Agent 能力写成代码目录（:44-83），设计注释明确："让 planner 分配能力而非开放人设，目录在代码里才能校验计划与工具访问"。4 个能力：

| Agent | 职责 | 工具白名单 |
|---|---|---|
| `research` | 知识问答，检索文档作为证据并保留引用 | `ask_knowledge / search_documents / get_document_detail`（只读） |
| `ops` | 文档对象操作（查看详情/上传/改 ACL/列表/处理缺口） | `list_documents / get_document_detail / upload_document / update_document_acl / resolve_knowledge_gap` |
| `quality` | 运行 RAG 评测 + 知识缺口统计分析（只读） | 直调 EvaluationService / KnowledgeGapService |
| `reviewer` | 复杂/高风险问答的证据一致性复核（不检索新事实） | 复用被复核 research 步骤的分数 |

测试 `test_capability_catalog_separates_ops_from_quality_tools` 明确断言 ops 白名单**不含**评测/缺口浏览工具——职责边界写在代码里。

## 2. 任务分流（两层路由）

**入口路由 `ComplexityRouter`（multi_agent/router.py）**：LLM 单词分类（temperature=0）：

```
判断用户请求应该进入哪条执行路径。只返回一个词：
rag_fast / ops / quality / multi_agent。
- rag_fast：单一知识问答、闲聊或澄清
- ops：单一知识库操作（列文档、查详情、上传、修改权限、解决知识缺口）
- quality：单一评测、指标统计或知识缺口分析
- multi_agent：需要多个角色、多步骤协作，或操作后还要验证/分析结果
```

- `rag_fast` **直通** `LangGraphRAGEngine`（`engine.py:230-242`），简单问题不付多智能体开销；
- LLM 不可用/返回非法 → **关键词规则降级表**（router.py:24-66），优先级：多步骤词（"并检查/然后/再验证/对比…"）→ 质量词（"运行评测/统计知识缺口…"）→ 运维词（"上传文档/修改权限…"）→ 默认 rag_fast。

**规划器内二次校正 `requires_ops_agent()`**：三条正则做**代码级 ops 归属判定**（与 prompt 无关），文档对象操作步骤即使被 LLM 规划给 research 也会被强制重写为 ops；同时"以检索动词开头/含疑问标记"的任务不被劫持（边界词距受限，防"顺带提到文档"误判）。

## 3. 任务拆解与依赖控制（Plan 数据结构）

```python
class PlanStep(TypedDict):
    agent: str                 # research | ops | quality | reviewer
    task: str                  # 自然语言子任务
    depends_on: list[int]      # 依赖的前序步骤下标（空=立即可执行）

class Plan(TypedDict):
    steps: list[PlanStep]
    parallel_groups: list[list[int]]   # 可并行分组
    needs_human_approval: bool
```

PLAN_PROMPT 规则：步骤 1-5 步能少则少；标注依赖与并行组；含 ops HIGH 风险操作置 needs_human_approval；reviewer 必须依赖其复核的 research 步骤；简单 FAQ 不加 reviewer。

**`_parse_plan` 的五道代码级硬校验**（supervisor.py:187-286，LLM 输出不可信的防线）：

1. 截断到 5 步；
2. 非法 agent 名归一/回退 research；
3. `requires_ops_agent` 正则强制文档操作 → ops；
4. **依赖净化**：只保留"依赖下标 < 自身下标"的前向依赖（删除环/前向依赖），reviewer 依赖自动并入所有更早 research 步骤；
5. **reviewer 保证**：用户明确要求"复核/核查/验证结论"而计划没有 → 自动追加 reviewer 步；计划含 quality 步但无 reviewer → 自动补"复核评测结论"步；
6. 并行组按新下标重建，未分组的自成单元素组。

## 4. 并行执行（LangGraph Send fan-out）

执行图（orchestrator.py:22-50）：单 `StateGraph`，supervisor 为 hub，4 专家节点全部静态指回 supervisor；**实际控制流由 `Command(goto=...)` / `Send` 动态驱动**。

Supervisor 是单节点三阶段状态机（supervisor.py:70-94）：

1. **防环**：`handoff_count ≥ MAX_HANDOFFS(6)` → 终止文案"任务过于复杂"；
2. **plan 为空** → LLM 规划（失败降级单步 research 计划，且保留 reviewer 保证）；
3. **全部完成** → 综合合成；否则 → **`_dispatch`**：挑出"所有依赖已完成的未执行步骤"组成就绪组，若属同一 `parallel_groups` 组则整组 `Command(goto=[Send(research, …), Send(quality, …)])` **真并行** fan-out。

- 并行结果合并靠 state reducer：`agent_outputs: Annotated[list, operator.add]`、`handoff_count: Annotated[int, operator.add]` —— 并行分支各返回单元素增量，reducer 合并互不覆盖；
- 专家执行完 `Command(goto="supervisor")` 回 hub，循环派发下一就绪组；
- 测试 `test_supervisor_parallel_group_runs_concurrently` 实测 max_active==2 的真并行；
- 依赖无法满足 → 安全终止文案，不悬挂。

## 5. 高风险操作人工审批（Human-in-the-Loop）

- **风险分级**在工具定义里：9 个内建工具中唯一 `RiskLevel.HIGH` 是 `update_document_acl`（修改文档权限）；upload/resolve_gap 为 MEDIUM，其余 LOW（`agent/tools/base.py:12-15`）。审批与否以**工具声明的风险**为准，不信任路由器猜测（engine.py:153-154 注释）。
- **interrupt() 暂停**（experts/ops.py:102-125）：命中 HIGH 时 `interrupt({tool_name, parameters, param_hash, risk_level, step, question})`，多智能体图以 thread_id=session_id 暂停；拒绝则输出结构化结果"高风险操作已被审批人拒绝，未执行任何变更"（executor 根本不会被调用——有测试断言）。
- **审批单工作流**（application/agent/）：DB 持久化 5 态状态机 `pending → approved/rejected → completed/failed`；**请求人不能自审**（职责分离）、拒绝必须给理由、`param_hash = sha256(json(parameters, sort_keys))[:16]` 决策时校验防 payload 篡改、**deny-by-default**、同 session+请求人幂等。
- **API**：`GET /api/v1/agent-approvals`（admin 列表）、`GET /{id}`、`POST /{id}/decision`（admin 审批/拒绝）→ 校验完整性 → 记审计日志 → `Command(resume={"approved": ...})` **恢复暂停的图续跑** → 结果自动回写聊天消息并关闭审批单。
- SSE 侧：暂停时发 `approval_required` 事件（携带 approval_id/status），前端可引导用户等待审批。

## 6. 与 RAG 引擎 / 运维 / 质量分析的集成

- **默认引擎**：`RAG_ENGINE="multi_agent"`（config.py:99），`MultiAgentEngine` 实现 RAGEngine 协议，是 `/chat` 的默认入口；
- **research 专家**：懒加载 `LangGraphRAGEngine`，以**隔离 checkpoint 会话**（`{session}:research:{step}`）+ `forced_intent="knowledge"` 执行（绝不进操作执行器——有专项测试），透传 faithfulness/verification/citations，并派生可审计的 claims 列表（按句提取 `[N]` 引用下标）；
- **ops 专家**：LLM 从白名单选工具+参数 → 越界输出拒绝（`capability_boundary_violation`）→ HIGH 审批 → `ToolExecutor` 以消息内 `security_context` 快照真实执行（身份缺失 == 拒绝，never auto-approved）；
- **quality 专家**：LLM 分类任务（evaluation / gap_stats / both）后直调 `EvaluationService.run_evaluation` / `KnowledgeGapService.get_statistics`（租户隔离，只读）；
- **证据契约回传**：多智能体最终结果的 `sources`（去重截 8 条）与 `faithfulness_score`（各分支最小值）从 research/reviewer 聚合——"fast path 的证据契约在 multi-agent 路径同样成立"（engine.py:188-215）。

## 7. 规则兜底清单（模型不可用时）

| # | 环节 | 兜底行为 |
|---|---|---|
| 1 | 入口路由 | 关键词规则表分流（multi-step > quality > ops > rag_fast） |
| 2 | 任务规划 | 降级单步 research 计划（保留 reviewer 保证，测试覆盖 "not json" 输入） |
| 3 | ops 工具解析 | JSON 解析失败 → 输出"无法确定执行哪个工具"，**不执行任何工具** |
| 4 | quality 任务分类 | 关键词判 evaluation/gap_stats/both |
| 5 | 结果综合 | 综合 LLM 异常 → 直接按步骤序拼接各 agent summary |
| 6 | checkpoint | Redis 不可用 → 进程内存 Saver |
| 7 | 引擎级 | RAG 整体失败 → 直连 LLM 降级回复 + `rag_degraded` 事件显式标记 |

## 8. SSE 进度事件

`step`（路由/专家运行）、`token`（**仅** final_synthesis 标签的综合调用被流式转发——tag 过滤回调 + asyncio.Queue，脱敏后下发）、`replace`（流式与最终答案不一致时整段替换）、`approval_required`、`done`（trace_id/faithfulness/sources）、`rag_degraded`。

## 9. 测试覆盖（tests/unit/test_multi_agent_runtime.py，22 用例）

亮点用例：并行组真并发（max_active==2）、Send 包派发结构、research 强制知识意图无法进入操作执行器、reviewer 复用 research 分数不重复校验、ops 白名单越界拒绝、审批拒绝时 executor 未被调用、`requires_ops_agent` 正则 5 正 5 反参数化、"查看详情"被误规划为 research 时自动改写 ops、"请检索并复核结论"自动追加 reviewer、降级计划仍保留 reviewer、analyst→quality 别名兼容、单操作不进 fast_rag、路由规则降级。

另有 `tests/unit/test_agent_approval_workflow.py` 覆盖：审批单幂等、职责分离（自审禁止 + 拒绝需理由）、决策单次有效并可完成闭环。

---

*代码出处：`src/copilot/multi_agent/*`、`src/copilot/agent/tools/*`、`src/copilot/application/agent/{approval_service,workflow_service}.py`、`src/copilot/interfaces/agent_approvals/router.py`、`tests/unit/test_multi_agent_runtime.py`。*
