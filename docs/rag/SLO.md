# SLO 定义文档

> 文档版本：2026-07-01
> 维护人：DevOps & SRE Team
> 审核周期：每季度

---

## 📋 概述

本文档定义了 Enterprise Knowledge Copilot 系统的服务等级目标（SLO），用于衡量系统可靠性、性能和 RAG 质量。

**SLO vs SLA**：
- **SLO**（Service Level Objective）：我们承诺自己达到的目标
- **SLA**（Service Level Agreement）：我们对用户承诺的合约（通常比 SLO 宽松）

---

## 🎯 核心 SLO 指标

### 1. 可用性 SLO

| 指标 | SLO 目标 | SLA 合约 | 测量方式 | 告警阈值 |
|------|----------|----------|----------|----------|
| **API 可用性** | ≥ 99.9% | ≥ 99.5% | `1 - (5xx 错误数 / 总请求数)` | < 99.5% |
| **健康检查** | 100% | 100% | `/health` 端点响应 | 无响应 |
| **核心功能可用性** | ≥ 99.9% | ≥ 99.0% | Auth + Chat + RAG 接口可用 | < 99.5% |

**计算周期**：滚动 30 天

**测量方法**：
```python
# Prometheus query
sum(rate(http_requests_total{status=~"2.."}[5m])) / sum(rate(http_requests_total[5m]))
```

---

### 2. 延迟 SLO

| 指标 | SLO 目标 | SLA 合约 | 测量窗口 | 告警阈值 |
|------|----------|----------|----------|----------|
| **普通 API P95** | < 300ms | < 500ms | 5 分钟 | > 400ms |
| **文档列表 P95** | < 500ms | < 800ms | 5 分钟 | > 600ms |
| **RAG 首 Token** | < 3s | < 5s | 5 分钟 | > 4s |
| **RAG 完整回答 P95** | < 10s | < 15s | 5 分钟 | > 12s |
| **检索阶段 P95** | < 1s | < 2s | 5 分钟 | > 1.5s |
| **Rerank 阶段 P95** | < 2s | < 3s | 5 分钟 | > 2.5s |
| **LLM 生成阶段 P95** | < 8s | < 12s | 5 分钟 | > 10s |
| **文档索引耗时** | < 30s | < 60s | 每文档 | > 45s |

**计算周期**：滚动 7 天

**测量方法**：
```python
# Prometheus histogram quantile
histogram_quantile(0.95, rate(rag_latency_seconds_bucket[5m]))
```

---

### 3. RAG 质量 SLO

| 指标 | SLO 目标 | SLA 合约 | 测量频率 | 告警阈值 |
|------|----------|----------|----------|----------|
| **Recall@5** | ≥ 0.85 | ≥ 0.75 | 每次评估 | < 0.80 |
| **MRR** | ≥ 0.75 | ≥ 0.65 | 每次评估 | < 0.70 |
| **Faithfulness** | ≥ 0.85 | ≥ 0.75 | 每次评估 | < 0.80 |
| **Answer Relevancy** | ≥ 0.85 | ≥ 0.75 | 每次评估 | < 0.80 |
| **Completeness** | ≥ 0.80 | ≥ 0.70 | 每次评估 | < 0.75 |
| **Context Precision** | ≥ 0.80 | ≥ 0.70 | 每次评估 | < 0.75 |

**测量频率**：
- 自动评估：每次代码合并到 master
- 手动评估：每周一
- 线上监控：每日汇总

**测量方法**：
```python
# 评估流程
1. 加载 golden_dataset.jsonl (20 条)
2. 对每条问题调用 RAG Engine
3. 计算 Recall@K, MRR
4. 调用 LLM-as-Judge 计算 4 维度评分
5. 记录到 evaluation_records 表
6. 生成 dashboard 趋势图
```

---

### 4. 数据处理 SLO

| 指标 | SLO 目标 | SLA 合约 | 测量方式 | 告警阈值 |
|------|----------|----------|----------|----------|
| **文档索引成功率** | ≥ 99% | ≥ 95% | `成功数 / 总数` | < 98% |
| **文档索引平均耗时** | < 30s | < 60s | 每文档 | > 45s |
| **RabbitMQ 消费延迟** | < 5s | < 10s | 队首等待时间 | > 8s |
| **Embedding 缓存命中率** | > 70% | > 50% | `缓存命中 / 总请求` | < 60% |

---

### 5. 安全与合规 SLO

| 指标 | SLO 目标 | SLA 合约 | 测量方式 | 告警阈值 |
|------|----------|----------|----------|----------|
| **未授权访问** | 0 次 | 0 次 | ACL 违规事件 | ≥ 1 次 |
| **JWT 伪造攻击** | 0 次 | 0 次 | 认证失败事件 | ≥ 1 次 |
| **Prompt Injection** | 0 次成功 | 0 次 | 恶意查询拦截 | N/A |

---

## 📊 测量与监控

### Prometheus 指标

| 指标名 | 类型 | 描述 |
|--------|------|------|
| `http_requests_total` | Counter | HTTP 请求总数 |
| `http_request_duration_seconds` | Histogram | HTTP 延迟分布 |
| `rag_latency_seconds` | Histogram | RAG 各阶段延迟 |
| `rag_queries_total` | Counter | RAG 查询计数 |
| `retrieval_hits_total` | Histogram | 检索命中数 |
| `evaluation_runs_total` | Counter | 评估运行计数 |
| `active_chat_sessions` | Gauge | 活跃会话数 |
| `document_ingestion_total` | Counter | 文档索引计数 |

### Grafana Dashboard

建议创建以下 Dashboard：

1. **API Overview**：请求量、错误率、延迟分布
2. **RAG Performance**：各阶段延迟、检索命中率、来源归因
3. **RAG Quality**：Recall、MRR、Faithfulness 趋势图
4. **System Health**：CPU、内存、连接池、队列长度

---

## 🚨 告警规则

### PagerDuty 告警配置

| 告警名称 | 条件 | 严重程度 | 响应时间 |
|----------|------|----------|----------|
| **API可用性低于SLO** | 可用性 < 99.5% | P1 | 15 分钟 |
| **RAG延迟超标** | P95 > 12s | P2 | 30 分钟 |
| **RAG质量下降** | Recall < 0.80 | P2 | 1 小时 |
| **文档索引失败率上升** | 失败率 > 2% | P2 | 1 小时 |
| **RabbitMQ 队列堆积** | 队列长度 > 100 | P3 | 2 小时 |
| **LLM API 错误** | 错误率 > 5% | P2 | 30 分钟 |

### 告警升级规则

```
P1 (Critical)
  ↓ 15 分钟未响应
P2 (High)
  ↓ 30 分钟未响应
P3 (Medium)
  ↓ 持续未响应
  → 升级到 on-call 主管
```

---

## 🔄 持续改进流程

### 1. SLO 回顾会议

- **频率**：每月一次
- **参与者**：DevOps + SRE + PM + Tech Lead
- **议程**：
  - 回顾过去 30 天的 SLO 达成情况
  - 分析未达标项的根本原因
  - 制定改进计划
  - 更新 SLO 目标（如有必要）

### 2. SLO 调整流程

```
SLO 调整提议
      ↓
技术评审（Tech Review）
      ↓
PM 确认业务影响
      ↓
更新本文档
      ↓
更新告警规则
      ↓
通知相关团队
```

### 3. 预算错误预算（Error Budget）

| SLO 类型 | 错误预算 | 消耗策略 |
|----------|----------|----------|
| 可用性 99.9% | 43.8 分钟/月 | 允许累计，超过后启动应急流程 |
| RAG 延迟 P95 | 10% 超出目标 | 连续 3 天超标启动 review |
| RAG 质量 | 5% 下降 | 立即启动质量优化专项 |

---

## 📋 附录

### A. 术语表

| 术语 | 定义 |
|------|------|
| SLO | Service Level Objective，服务等级目标 |
| SLA | Service Level Agreement，服务等级协议 |
| Error Budget | 错误预算，允许的故障配额 |
| MTTR | Mean Time To Recovery，平均恢复时间 |
| MTBF | Mean Time Between Failures，平均故障间隔 |

### B. 相关文档

- [Bad Case 分析](./BAD_CASE.md)
- [RAG 质量评估文档](../evaluation/README.md)
- [Prometheus 监控配置](./monitoring.md)
- [CI/CD 流水线](../../.github/workflows/ci-cd.yml)

### C. 联系方式

| 角色 | 联系方式 |
|------|----------|
| On-Call SRE | #sre-oncall (Slack) |
| 基础设施问题 | #infra (Slack) |
| RAG 质量问题 | #rag-quality (Slack) |
| 紧急热线 | +86-xxx-xxxx |

---

## 🔀 版本历史

| 版本 | 日期 | 修改人 | 修改内容 |
|------|------|--------|----------|
| 1.0 | 2026-07-01 | DevOps Team | 初始版本 |