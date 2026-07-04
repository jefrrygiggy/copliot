# Prometheus 告警规则

> 文档版本：2026-07-01
> 维护人：DevOps Team

---

## 📋 告警规则概览

| 严重级别 | 颜色 | 描述 | 响应时间 |
|----------|------|------|----------|
| **P1 Critical** | 🔴 | 服务不可用或核心功能受损 | 15 分钟 |
| **P2 High** | 🟠 | SLO 降级但服务可用 | 30 分钟 |
| **P3 Medium** | 🟡 | 潜在问题，需要关注 | 2 小时 |
| **P4 Low** | 🔵 | 信息性告警 | 24 小时 |

---

## 🚨 API 可用性告警

### API 可用性低于 SLO

```yaml
- alert: APIAvailabilityBelowSLO
  expr: |
    (
      sum(rate(http_requests_total{status=~"5.."}[5m])) 
      / 
      sum(rate(http_requests_total[5m]))
    ) > 0.005
  for: 5m
  labels:
    severity: critical
    team: platform
  annotations:
    summary: "API 可用性低于 99.5%"
    description: |
      当前可用性: {{ $value | printf "%.2f" }}%
      5xx 错误数: {{ $value | printf "%.0f" }}
      过去 5 分钟的错误率超过 0.5%
```

### 核心 API 不可用

```yaml
- alert: CoreAPIsUnavailable
  expr: |
    sum(rate(http_requests_total{status="503"}[5m})) > 0
  for: 2m
  labels:
    severity: critical
    team: platform
  annotations:
    summary: "核心 API 返回 503"
    description: "API 返回服务不可用状态"
```

---

## 🚨 延迟告警

### RAG P95 延迟超标

```yaml
- alert: RAGP95LatencyAboveSLO
  expr: |
    histogram_quantile(0.95, rate(rag_latency_seconds_bucket[5m])) > 12
  for: 5m
  labels:
    severity: high
    team: rag
  annotations:
    summary: "RAG P95 延迟超过 12 秒"
    description: |
      当前 P95 延迟: {{ $value | printf "%.1f" }}s
      SLO 目标: 10s
      超过 SLO: {{ $value | printf "%.1f" }}s
```

### LLM 生成阶段延迟过高

```yaml
- alert: LLMGenerationLatencyHigh
  expr: |
    histogram_quantile(0.95, rate(llm_generation_latency_seconds_bucket[5m])) > 10
  for: 5m
  labels:
    severity: high
    team: rag
  annotations:
    summary: "LLM 生成延迟 P95 超过 10 秒"
    description: "LLM API 响应时间过长"
```

### 检索阶段延迟过高

```yaml
- alert: RetrievalLatencyHigh
  expr: |
    histogram_quantile(0.95, rate(retrieval_latency_seconds_bucket[5m])) > 1.5
  for: 5m
  labels:
    severity: medium
    team: rag
  annotations:
    summary: "检索阶段 P95 延迟超过 1.5 秒"
    description: "向量检索或 ES 检索延迟过高"
```

---

## 🚨 RAG 质量告警

### Recall@K 低于阈值

```yaml
- alert: RAGRecallBelowThreshold
  expr: |
    avg(evaluation_recall_at_k) < 0.80
  for: 1h
  labels:
    severity: high
    team: rag
  annotations:
    summary: "RAG Recall@5 低于 0.80"
    description: |
      当前 Recall: {{ $value | printf "%.2f" }}
      SLO 目标: 0.85
      需要立即排查检索质量
```

### Faithfulness 低于阈值

```yaml
- alert: RAGFaithfulnessBelowThreshold
  expr: |
    avg(evaluation_faithfulness) < 0.80
  for: 1h
  labels:
    severity: high
    team: rag
  annotations:
    summary: "RAG Faithfulness 低于 0.80"
    description: |
      当前 Faithfulness: {{ $value | printf "%.2f" }}
      SLO 目标: 0.85
      LLM 可能产生幻觉
```

---

## 🚨 基础设施告警

### PostgreSQL 连接池耗尽

```yaml
- alert: PostgreSQLConnectionPoolExhausted
  expr: |
    pg_stat_activity_count > 80
  for: 2m
  labels:
    severity: high
    team: platform
  annotations:
    summary: "PostgreSQL 连接池接近耗尽"
    description: |
      当前活跃连接: {{ $value }}
      最大连接数: 100
```

### Redis 内存使用过高

```yaml
- alert: RedisMemoryHigh
  expr: |
    redis_memory_used_bytes / redis_memory_max_bytes > 0.85
  for: 5m
  labels:
    severity: medium
    team: platform
  annotations:
    summary: "Redis 内存使用超过 85%"
    description: |
      当前使用: {{ $value | humanize1024 }}
      最大内存: {{ $value | humanize1024 }}
```

### RabbitMQ 队列堆积

```yaml
- alert: RabbitMQQueueBacklog
  expr: |
    rabbitmq_queue_messages > 100
  for: 5m
  labels:
    severity: medium
    team: platform
  annotations:
    summary: "RabbitMQ 队列消息堆积"
    description: |
      队列: {{ $labels.queue }}
      待处理消息: {{ $value }}
```

### Milvus 服务不可用

```yaml
- alert: MilvusServiceDown
  expr: |
    up{job="milvus"} == 0
  for: 1m
  labels:
    severity: critical
    team: rag
  annotations:
    summary: "Milvus 服务��可用"
    description: "向量数据库服务停止响应"
```

### Elasticsearch 服务不可用

```yaml
- alert: ElasticsearchServiceDown
  expr: |
    up{job="elasticsearch"} == 0
  for: 1m
  labels:
    severity: critical
    team: rag
  annotations:
    summary: "Elasticsearch 服务不可用"
    description: "全文搜索引擎服务停止响应"
```

---

## 🚨 文档处理告警

### 文档索引失败率上升

```yaml
- alert: DocumentIndexFailureRateHigh
  expr: |
    sum(rate(document_ingestion_total{status="failed"}[5m])) 
    / 
    sum(rate(document_ingestion_total[5m])) > 0.02
  for: 5m
  labels:
    severity: high
    team: rag
  annotations:
    summary: "文档索引失败率超过 2%"
    description: |
      当前失败率: {{ $value | printf "%.1f" }}%
      需要检查解析/向量化/索引链路
```

### 文档索引耗时过长

```yaml
- alert: DocumentIndexLatencyHigh
  expr: |
    histogram_quantile(0.95, rate(document_index_latency_seconds_bucket[5m])) > 45
  for: 10m
  labels:
    severity: medium
    team: rag
  annotations:
    summary: "文档索引 P95 耗时超过 45 秒"
    description: |
      当前 P95 耗时: {{ $value | printf "%.1f" }}s
      SLO 目标: 30s
```

---

## 🚨 LLM API 告警

### LLM API 错误率过高

```yaml
- alert: LLMAPIErrorRateHigh
  expr: |
    sum(rate(llm_api_errors_total[5m])) 
    / 
    sum(rate(llm_api_requests_total[5m])) > 0.05
  for: 3m
  labels:
    severity: high
    team: rag
  annotations:
    summary: "LLM API 错误率超过 5%"
    description: |
      当前错误率: {{ $value | printf "%.1f" }}%
      需要检查 API 配额和网络状况
```

### LLM API 配额告警

```yaml
- alert: LLMAPIQuotaLow
  expr: |
    llm_api_quota_remaining / llm_api_quota_total < 0.1
  for: 1h
  labels:
    severity: medium
    team: rag
  annotations:
    summary: "LLM API 配额剩余不足 10%"
    description: |
      剩余配额: {{ $value | printf "%.0f" }}%
      需要联系 API 供应商增加配额
```

---

## 🚨 安全告警

### 未授权访问尝试

```yaml
- alert: UnauthorizedAccessAttempt
  expr: |
    rate(auth_failure_total[5m]) > 10
  for: 2m
  labels:
    severity: high
    team: security
  annotations:
    summary: "检测到大量未授权访问尝试"
    description: |
      过去 5 分钟认证失败次数: {{ $value | printf "%.0f" }}
      可能存在暴力破解攻击
```

### ACL 违规

```yaml
- alert: ACLViolationDetected
  expr: |
    rate(acl_violation_total[5m]) > 0
  for: 1m
  labels:
    severity: critical
    team: security
  annotations:
    summary: "检测到 ACL 权限违规"
    description: |
      用户: {{ $labels.user_id }}
      资源: {{ $labels.resource_id }}
      违规类型: {{ $labels.violation_type }}
```

---

## 📋 告警静默规则

| 场景 | 静默时长 | 审批人 |
|------|----------|--------|
| 计划内维护 | 提前 24 小时通知 | Tech Lead |
| 已知 Bug 修复中 | 最多 24 小时 | Team Lead |
| 外部依赖故障 | 至多 2 小时 | SRE |

---

## 🔗 相关文档

- [SLO 定义](./SLO.md)
- [Bad Case 分析](./BAD_CASE.md)
- [降级策略](./FALLBACK.md)
- [CI/CD 流水线](../../.github/workflows/ci-cd.yml)