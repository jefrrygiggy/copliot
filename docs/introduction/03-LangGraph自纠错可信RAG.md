# 03 · LangGraph 自纠错可信 RAG（简历亮点 2）

> **简历原文**：基于 LangGraph 构建自纠错可信 RAG：串联意图识别、文档检索与评分、问题改写、答案生成、事实校验和安全兜底；完成 300 条答案缓存未命中的端到端测试，无超时及生成错误，答案忠实度达 94.4%、正确性达 87.0%，知识库外问题正确拒答率达 93.3%。
>
> **核对结论**：✅ 图结构、六个环节、300 条冷缓存端到端与三个数字全部有代码与实测报告支撑。"自纠错"的准确语义是**检索级有界重试 + 生成后检测与治理闭环**（详见 §6 边界说明）。

---

## 1. 图拓扑（`src/copilot/rag/graph.py`）

11 个节点，`StateGraph(AgentState)`，入口 `intent_analysis`：

```
START → intent_analysis ──route_by_intent──┬→ chat（闲聊）
                                           ├→ clarification（模糊追问）
                                           ├→ action_executor（操作类）
                                           └→ retrieval（知识问答，默认）
retrieval → document_grading ──route_by_grading──┬→ answer_generation   (有合格证据)
       ▲                                         ├→ query_rewrite      (retry_count < MAX_REWRITES)
       └─────────────────────────────────────────┘                      ↓
                                                  fallback ←（重试耗尽且零文档）retrieval
answer_generation → answer_verification → faithfulness_check → END
```

- **`MAX_REWRITES = 1`**（`rag/nodes/query_rewrite.py:24`）：最多改写 1 次，整个知识链路最多检索 2 次。⚠️ 旧文档 `docs/INTERVIEW_PREP.md` 写"最多两轮改写"已过期，以代码为准。
- 状态 `AgentState`（`rag/state.py`）：`question / rewritten_question / intent / retrieved_docs / graded_docs / answer / faithfulness_score / retry_count / accessible_document_ids（ACL 快照）/ metadata`。
- Checkpointer：默认 `InMemorySaver`，启动时升级 `AsyncRedisSaver`（thread = `tenant:user:session`），支撑 HITL 暂停/恢复。

## 2. 六个环节逐一看

### 2.1 意图识别（零 LLM 规则分类，`nodes/intent_analysis.py`）

`classify_intent_by_rule()`（:146-185）按优先级：模糊标记 → 闲聊问候（精确/包含词表）→ 无疑问词的 26 个动作动词（"重置/上传/修改…"）→ 裸指示词/短疑问且无领域名词 → ambiguous → 默认 knowledge。内置约 50 个企业领域名词表（报销/请假/年假/密码/审批…）。**不花一次 LLM 调用**，支持 `forced_intent` 强制覆盖（多智能体 research 分支用它锁定知识意图）。

### 2.2 检索与评分（证据门）

- 检索节点先做提示注入检测（命中→空结果 + `security_flag="injection_detected"`），再解析 ACL（**失败即 fail-closed**，:132-148），调用混合检索（见 02 文档）。
- `DocumentGradingNode`（`nodes/document_grading.py`）双模式：
  - **确定性证据门**（默认）：复用重排最高分，`≥ GRADING_FAST_PASS_SCORE(0.3)` 直接放行，**不调 LLM**（:73-82）；
  - **LLM 评分**（deep_research 的 full 级）：`GRADING_CONFIDENCE_THRESHOLD = 0.5`（config.py:224；0.75 会导致几乎全部问题判证据不足，docstring 有记录），LLM 失败降级回确定性门。

### 2.3 问题改写（有界重试，`nodes/query_rewrite.py`）

Prompt（temperature=0.3）："你是查询改写专家…示例：'怎么报销' → '员工差旅报销申请流程和审批要求'…只返回改写后的问题"。LLM 失败回退原问题；`retry_count ≥ 1` 后不再改写。

### 2.4 答案生成（强制引用 + Final ACL Guard，`nodes/answer_generation.py`）

ANSWER_PROMPT 核心约束（:25-37，逐字要点）：

> 1. 只根据提供的文档内容回答，严禁编造（流程、步骤、数据、规定、术语均不得推测）
> 2. 每个事实性陈述后用 [1] [2] 编号标记引用来源
> 3. 若文档仅部分覆盖：先答已覆盖部分（附引用），再用"**未覆盖：**"列出未提及内容
> 4. 若文档完全不覆盖：直接答"知识库未覆盖该问题"

temperature=0.2。生成前执行 **Final ACL Context Guard**（`_final_acl_filter`，:59-110）：对每篇被引文档用检索节点传入的 ACL 快照逐条重授权，快照缺失/计算异常一律 fail-closed 返回空（日志 "Context Guard dropped %d unauthorized cited docs before LLM"）。生成后：`mask_sensitive` 敏感信息打码（手机号/身份证/银行卡/邮箱）→（可选开关）跨文档冲突检测。

### 2.5 事实校验（规则层 + LLM 层双保险）

- **规则验证** `answer_verification` 节点 + `rag/answer_verification.py`：句子级 grounding（CJK bigram + Latin 词的 Jaccard 覆盖率）、幻觉实体扫描（数字/日期/大写名）、claim 级引用诊断（`[N]` 可解析且被指来源支持）。判定阈值：`grounded_ratio ≥ 0.6` 且无幻觉且无引用警告 → pass；`< 0.3` 或幻觉实体 ≥3 → fail；否则 warn。**纯诊断层，不改写答案**。
- **忠实度检查** `faithfulness_check` 节点：`FAITHFULNESS_THRESHOLD = 0.8`；basic 级用确定性 grounded_ratio 当分数，full 级 LLM 打分（0-1 rubric：1.0 完全基于文档 → 0.0-0.4 严重编造），检查失败默认 0.5。低于 0.8 记 `knowledge_gap(gap_type="hallucination")` → 进入治理闭环（见 06 文档）。

### 2.6 安全兜底（零 LLM，`nodes/fallback.py`）

硬编码拒答："知识库当前未覆盖这个问题，我不能基于常识推测或编造答案。请补充相关权威文档…"，同时登记 `knowledge_gap(gap_type="no_result")`。

## 3. 完整安全兜底矩阵

| 场景 | 行为 | 证据 |
|---|---|---|
| 重试耗尽且零文档 | fallback 节点拒答 + 缺口登记 | fallback.py:7-30 |
| 文档部分覆盖 | Prompt 层"**未覆盖：**"清单，禁止推测 | answer_generation.py:30-31,43-49 |
| ACL 解析失败 / 生成前复核失败 | **fail-closed**：空结果 / 丢弃全部证据 | retrieval.py:132-148; answer_generation.py:84-104 |
| 提示注入 | 检索/生成双检测，拒绝请求 | retrieval.py:99-108; security.py:10-45 |
| 敏感信息 | 输出打码（含流式 20 字符尾部缓冲防绕过） | answer_generation.py:184; langgraph_engine.py:147-166 |
| LLM 生成异常 | 固定文案 + `generation_error` 元数据（评测门禁可识别，不伪装成功） | answer_generation.py:171-181 |
| 闲聊分支模型不可用 | 固定问候语兜底 | chat.py:27-28 |
| 超时 | 整链 60s、流式每事件 30s、rerank 5s、embedding 30s | chat/service.py:388,561; config.py:214 |
| RAG 整体失败（聊天路径） | **降级而非静默**：直连通用 LLM，回答前缀"⚠️ 知识库检索失败，以下为通用回复（未经知识库验证）" + `rag_degraded` SSE 事件 | chat/service.py:616-655 |

## 4. 答案缓存（多租户 ACL 隔离键）

`rag/cache.py`：`rag:cache:v3:{tenant_id}:{acl_fingerprint}:{corpus_version}:{strategy}:{sha256(q)[:16]}`，TTL 1h。

- **ACL 指纹在键内 = 授权决策参与缓存隔离**：不同用户/权限必然 miss，ACL 变更自动失效，缓存命中永远不会绕过一次新鲜授权（`SecurityContext.acl_fingerprint()`，domain/auth/value_objects.py:105-124）；
- `corpus_version`（租户级语料版本）使重索引后旧答案自动失效；
- 仅 fast_faq/standard 策略启用，deep_research 直连；命中/未命中计数可观测。

## 5. SSE 流式接口

`POST /chat/stream`（interfaces/chat/router.py:207-242）→ `ChatService.stream_chat`：

- token 级事件只转发答案类节点（`_ANSWER_NODES = {answer_generation, chat, clarification, fallback}`），带 **20 字符掩码尾部缓冲**防敏感信息经流式边界泄漏；
- 事件类型：`token / replace（验证层归一化后整段替换）/ citations / done / approval_required / rag_degraded / message_saved`；
- 每块检查 `request.is_disconnected()`，断开即 `aclose()` 停止模型生成；assistant 消息最终落库并回执 `message_saved`。

## 6. "自纠错"的准确边界（面试必问点）

| 环节 | 有自动纠正 | 说明 |
|---|---|---|
| 检索证据不足 | ✅ | 1 次有界问题改写 → 重新检索；仍不足且零文档 → 拒答兜底 |
| 评分 LLM 失败 | ✅ | 降级确定性证据门，链路不断 |
| 答案验证 fail / 忠实度 <0.8 | ⚠️ 仅检测+登记 | 不自动重生成答案（历史上 `Command(goto=answer_generation)` 重生成回路因 LangGraph 并发更新冲突 BC-013 已移除）；低忠实度登记幻觉缺口，由治理闭环跟进 |

对外准确表述："**检索级自纠错（有界改写重试）+ 生成后多级事实校验 + 校验结果驱动知识治理闭环**"，避免说"答案级自动重写"。

## 7. 端到端实测（简历数字出处）

**`runs/resume_quant/20260829-e1e7/rag_e2e/report.md`（E2）**：

- 数据集：`tests/evaluation/datasets/rag_topics_100.jsonl` —— **100 个独立业务 Topic × 3 种问法变体（原问/转述/错别字）= 300 条**，分层：普通单文档 40 / 多文档 20 / 表格清单 15 / 模糊 10 / **超纲 10** / 文档冲突 5；标签经独立复核。
- 执行条件：`quant_eval.py --require-cold`（每 run 独立 corpus_version 作用域，**答案缓存 0 命中**，命中即门禁失败）+ `--require-rerank-backend dashscope`。
- 结果：**300/300 完成，0 超时、0 生成错误、0 空答案**；忠实度 **0.944**（门禁 ≥0.85 ✅）、答案正确性 **0.87**（门禁 ≥0.80 ✅）、正确拒答率 **93.3%（28/30）**（门禁 ≥90% ✅）。
- 裁判：DashScope **qwen-max**，temperature=0，prompt v5，与生成模型不同厂商（mimo-v2.5 生成），覆盖率 300×5 维 = 100%。
- 报告同时诚实记录未达标项：Citation Validity 0.853 ❌、Citation Correctness 0.801 ❌、6 条模糊问题未走澄清 ❌ —— 对外不得宣称引用指标达标（见 08 文档）。

## 8. LLM 接线现状（重要口径）

`infrastructure/langchain/llm.py` 按 `LLM_PROVIDER` 分支：`anthropic` 协议（当前生产，实测生成模型 **mimo-v2.5**）或 `openai` 分支（`OPENAI_MODEL` 默认值 "gpt-4o" **未启用**）。评测裁判为 qwen-max。简历如写 GPT-4o 需修正口径（详见 08 文档核对表）。

---

*代码出处：`src/copilot/rag/{graph.py,state.py,cache.py,answer_verification.py,conflict_detection.py}`、`rag/nodes/*`、`rag/engines/langgraph_engine.py`、`application/chat/service.py`、`application/evaluation/{llm_judge.py,metrics.py}`、`runs/resume_quant/20260829-e1e7/*`。*
