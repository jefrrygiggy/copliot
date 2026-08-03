# 新员工入职指南（技术团队）

## Day 1：入职日

### 上午（9:00-12:00）
1. **前台领取物品**：工卡、笔记本电脑（MacBook Pro 16" M3 Pro）、显示器（Dell 27" 4K）、键鼠套装
2. **IT 部门初始化**：IT 同事会帮你完成以下设置：
   - 公司 VPN 安装与配置（使用 Cisco AnyConnect）
   - 飞书、GitLab、Jira 账号开通
   - 双因素认证（2FA）：使用 Authenticator App
   - 代码仓库 SSH Key 配置
   - 开发环境初始化脚本 `make dev-setup`
3. **HR 入职培训**（10:30-12:00）：
   - 公司历史与文化介绍
   - 薪酬福利说明
   - 阅读并签署保密协议

### 下午（13:30-18:00）
1. **团队融入**：直属 Leader（Onboarding Buddy）带你：
   - 与 1-2 名组内成员 1:1 介绍
   - 加入团队飞书群和技术 Wiki 空间
2. **开发环境搭建**（核心任务，预计 3-4 小时）：
   ```bash
   # 1. 克隆主仓库
   git clone git@code.starryai.com:copilot/backend.git
   cd backend
   
   # 2. 执行开发环境初始化（自动安装 uv、Python 依赖、pre-commit hooks）
   make dev-setup
   
   # 3. 配置 .env（从 IT 获取数据库连接串和 API Key）
   cp .env.example .env
   vi .env
   
   # 4. 启动本地开发依赖（Docker Compose）
   docker compose -f infra/dev/docker-compose.yml up -d
   
   # 5. 运行冒烟测试
   uv run pytest tests/ -q --tb=line | tail -5
   ```
3. **阅读技术文档**（如下午时间充裕，提前看一下）：
   - docs/ARCHITECTURE.md（系统架构总览）
   - docs/DATABASE.md（数据库设计）
   - docs/rag/ 目录（RAG 技术方案）

## Week 1：熟悉业务

### 第 1 天下午 + 第 2 天
- 通读 RAG 技术指南（docs/rag/）
- 跑一遍 LangGraph 的示例：修改 `examples/query.py` 测试 "RAG 是什么" → 观察完整执行链路
- 阅读 engine service 的代码，理解 query → retrieval → generation 的完整流程

### 第 3-4 天
- 完成第一个"Good First Issue"任务（复杂度 ≤ 1 天）
  - 建议从文档修复、测试补充、日志优化开始
- 与至少 3 个关键同事进行 1:1：
  - 中台架构师（张晓峰 CTO）
  - 你的直属 Leader
  - 同组的资深工程师

### 第 5 天
- 参加每周五下午 4 点的技术周会
- 做一次 5 分钟的分享（介绍自己 + 本周学到的东西）
- Leader 做 Week 1 回顾

## Month 1：开始产出

### 关键里程碑
- [ ] 完成至少 2 个 code review（review 别人的 MR）
- [ ] 合并第一个 MR（功能或修复）
- [ ] 独立完成 1 个 API Endpoint 开发
- [ ] 在团队飞书 Wiki 写一篇技术文档

### 推荐学习路径

**第 1 周**：基础栈
- FastAPI + Pydantic v2：重点看 `src/copilot/interfaces/` 的 router 实现
- SQLAlchemy 2.0 Async：重点看 `src/copilot/infrastructure/database/`
- LangChain + LangGraph：重点看 `src/copilot/rag/graph.py` 的节点与路由

**第 2 周**：核心模块
- RAG 检索链：`intent_analysis → retrieval → grading → generation`
- 权限体系：ACL 模型 + JWT + RBAC
- 异步消息队列：RabbitMQ 的 parse → embed → index 消费链

**第 3 周**：深入理解
- Embedding 与向量检索：Milvus 集合结构 + BGE 模型
- 指数级扩展：降级策略 + 缓存层 + 监控
- 可观测性：Prometheus 指标 + LangSmith 链路追踪

**第 4 周**：最佳实践
- 代码审查标准（必过 checklist）
- 故障处理手册（RTO/RPO/SLA）
- 安全合规清单

## 工具使用指南

### 飞书核心功能
- **日程**：周一 9:30 自动拉周会；内部会议先查日程后预约
- **审批**：报销、请假、出差全部在飞书审批中心
- **文档**：技术方案、产品文档全部使用飞书文档协作
- **机器人**：`/rag-question` 直接在飞书里查询知识库

### GitLab 使用规范
- 仓库地址：code.starryai.com
- MR 命名：`feat(doc): add onboarding guide`
- 至少 2 个 Approve（核心模块需架构师 Approve）
- CI 全绿后才能合并

### Jira 工作流
- 需求 → 进行中 → Code Review → QA → 已完成
- 每张卡片需挂 Sprint 和 Story Point
- 每日更新进度备注

## 常用 Telegram（飞书）群

- `#general` 全体员工
- `#engineering` 技术团队（发布通知、讨论）
- `#incident-response` 故障响应（P0/1/2 呼叫）
- `#random` 闲聊、宠物、表情包
- `#knowledge-base` 知识库问答机器人调试

## 求助与反馈

- **技术问题**：先查 docs/CODEBASE.md → `#engineering` 提问
- **行政问题**：联系 HRBP 钱雨晴（qianyuqing@starryai.com）  
- **IT 支持**：it-support@starryai.com，办公时间 9:00-18:00  
- **匿名反馈**：HR 飞书匿名反馈机器人

---

> 欢迎加入星汉科技！这是你的新起点，愿我们共同打造最优秀的企业 AI 产品。

— CTO 张晓峰
