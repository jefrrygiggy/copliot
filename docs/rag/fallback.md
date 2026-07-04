# 降级策略与故障转移

> 文档版本：2026-07-01
> 维护人：DevOps & SRE Team

---

## 📋 概述

本文档定义了 Enterprise Knowledge Copilot 系统的降级策略和故障转移方案，确保在组件故障时系统仍能提供基本服务。

---

## 🔄 降级策略矩阵

| 组件 | 故障场景 | 降级策略 | 用户可感知影响 |
|------|----------|----------|----------------|
| **Milvus** | 服务不可用 | 只用 ES 检索 | 可能漏掉语义相关结果 |
| **Elasticsearch** | 服务不可用 | 只用 Milvus 检索 | 关键词匹配结果减少 |
| **LLM API** | 超时/错误 | 返回 fallback 回答 | 回答可能较简短 |
| **Redis** | 连接失败 | 禁用缓存，直接查库 | 响应延迟增加 |
| **RabbitMQ** | 队列阻塞 | 切换为同步处理 | 文档上传变慢 |
| **MinIO** | 文件不可用 | 返回错误 | 无法查看文档 |

---

## 🛡️ 各组件降级方案

### 1. Milvus 故障降级

```python
# 伪代码：RetrievalNode 降级逻辑
async def retrieve_with_fallback(question, user_id):
    try:
        # 尝试混合检索
        vector_results = await milvus_client.search(...)
        text_results = await es_client.search(...)
        return merge_and_rerank(vector_results, text_results)
    except MilvusException:
        # 只用 Elasticsearch
        logger.warning("Milvus unavailable, using ES only")
        text_results = await es_client.search(...)
        return rerank_only(text_results)
    except Exception as e:
        # 最差情况：返回空结果，让 LLM 用知识回答
        logger.error(f"Retrieval failed: {e}")
        return []
```

**降级后的影响**：
- 语义相似匹配失效，只能依赖关键词匹配
- 可能召回更多噪音，需要依赖 rerank 过滤

---

### 2. Elasticsearch 故障降级

```python
# 伪代码：ES 故障降级
async def retrieve_with_fallback(question, user_id):
    try:
        # 尝试混合检索
        vector_results = await milvus_client.search(...)
        text_results = await es_client.search(...)
        return merge_and_rerank(vector_results, text_results)
    except ElasticsearchException:
        # 只用 Milvus
        logger.warning("ES unavailable, using Milvus only")
        vector_results = await milvus_client.search(...)
        return vector_results
    except Exception as e:
        logger.error(f"Retrieval failed: {e}")
        return []
```

**降级后的影响**：
- 关键词精确匹配失效
- 依赖向量模型的语义理解能力

---

### 3. LLM API 故障降级

```python
# 伪代码：LLM 故障降级
async def generate_with_fallback(question, contexts):
    # 第一选择：调用 LLM
    try:
        response = await llm.ainvoke(prompt)
        return response.content
    except Exception as e:
        logger.warning(f"LLM call failed: {e}")

    # 第二选择：使用规则模板
    try:
        return generate_template_response(question, contexts)
    except Exception as e:
        logger.error(f"Template generation failed: {e}")

    # 第三选择：返回"无法回答"
    return "抱歉，当前服务繁忙，请稍后再试。"
```

**模板回答示例**：

| 场景 | Fallback 回答 |
|------|---------------|
| 知识问答 | "抱歉，暂时无法生成详细回答。您可以尝试：1) 稍后再试 2) 联系 IT 支持" |
| 文档摘要 | "当前服务繁忙，无法生成摘要。请稍后再试。" |
| 多轮对话 | "抱歉，遇到了技术问题。请重新发起对话。" |

---

### 4. Redis 缓存降级

```python
# 伪代码：Redis 降级
async def get_cached_value(key):
    try:
        return await redis_client.get(key)
    except RedisException:
        # 直接查数据库
        logger.warning("Redis unavailable, fetching from DB")
        return None

async def cache_embedding(chunk_hash, embedding):
    try:
        await redis_client.setex(f"embedding:{chunk_hash}", 86400, embedding)
    except RedisException:
        # 跳过缓存，继续处理
        logger.warning("Redis unavailable, skipping cache")
```

**降级后的影响**：
- 每次请求都需要重新计算 embedding
- 延迟可能增加 500ms-1s

---

### 5. RabbitMQ 异步处理降级

```python
# 伪代码：RabbitMQ 降级
async def index_document(file_path):
    if settings.ENABLE_RABBITMQ_CONSUMERS:
        # 异步处理
        await rabbitmq_publisher.publish("document.parse", {
            "document_id": doc_id,
            "file_path": file_path
        })
    else:
        # 同步处理（直接调用消费者逻辑）
        logger.warning("Using synchronous document processing")
        await process_document_sync(file_path)
```

**降级后的影响**：
- 文档上传后立即同步处理
- 上传接口响应时间变长
- 用户需要等待整个处理流程完��

---

### 6. 整体服务降级

```python
# 伪代码：健康检查降级
async def health_check():
    checks = {
        "database": await check_db(),
        "redis": await check_redis(),
        "milvus": await check_milvus(),
        "elasticsearch": await check_es(),
        "llm": await check_llm(),
    }

    healthy = sum(1 for v in checks.values() if v)
    total = len(checks)

    if healthy == total:
        return {"status": "ok", "components": checks}
    elif healthy >= total * 0.7:
        return {"status": "degraded", "components": checks}
    else:
        return {"status": "down", "components": checks}
```

---

## 🔄 故障转移流程

### 1. 自动故障检测

```yaml
# Prometheus 告警触发自动降级
- alert: MilvusServiceDown
  expr: up{job="milvus"} == 0
  for: 1m
  actions:
    - type: execute
      command: kubectl annotate deployment copilot milvus.disabled=true
```

### 2. 手动故障转移

```bash
# 切换到备用 LLM
export LLM_PROVIDER=openai  # 主
# 或
export LLM_PROVIDER=anthropic  # 备

# 切换 RAG 引擎
export RAG_ENGINE=llamaindex  # 主
# 或
export RAG_ENGINE=langgraph  # 备
```

### 3. 恢复流程

```bash
# 1. 检查故障组件恢复状态
curl http://milvus:9091/health

# 2. 逐步恢复流量
kubectl scale deployment copilot --replicas=3

# 3. 验证服务正常
curl http://localhost:8001/health

# 4. 关闭降级模式
export RAG_ENGINE=llamaindex  # 恢复正常引擎
```

---

## 🧪 故障演练

### 演练计划

| 演练场景 | 频率 | 负责团队 |
|----------|------|----------|
| Milvus 服务重启 | 每月 | SRE |
| LLM API 不可用 | 每季度 | SRE |
| 数据库连接池耗尽 | 每季度 | SRE |
| 完整 Region 故障 | 每半年 | Infra |

### 演练步骤

```bash
# 1. 通知相关团队
# 2. 记录当前系统状态
# 3. 注入故障
kubectl exec -it milvus-0 -- kill 1

# 4. 观察系统行为
# 5. 验证降级策略生效
curl http://localhost:8001/api/v1/rag/query -d '{"question":"test"}'

# 6. 恢复故障
kubectl delete pod milvus-0

# 7. 验证恢复
# 8. 记录复盘报告
```

---

## 📋 故障响应checklist

```
□ 1. 确认告警真实性（排除测试/误报）
□ 2. 评估影响范围（哪些用户/功能受影响）
□ 3. 启动降级策略
□ 4. 通知相关团队（Slack/电话）
□ 5. 成立故障响应群
□ 6. 实施修复
□ 7. 验证恢复
□ 8. 发送故障通知
□ 9. 完成复盘报告
```

---

## 🔗 相关文档

- [SLO 定义](./SLO.md)
- [告警规则](./monitoring.md)
- [Bad Case 分析](./BAD_CASE.md)
- [CI/CD 流水线](../../.github/workflows/ci-cd.yml)