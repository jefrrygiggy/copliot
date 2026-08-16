# 演示知识库目录

这套数据模拟一家名为“星汉科技”的中型科技企业。目标不是堆几篇 FAQ，
而是在一次演示中同时证明：公共知识问答、部门/角色 ACL、精确数字检索、
跨文档综合、知识治理闭环和 RAG 质量评测。

## 数据规模

- 32 篇异构知识文档：Markdown 13 篇、TXT 6 篇、DOCX 6 篇、PDF 7 篇；同时覆盖公共、部门和角色级 ACL。
- 全部文档经统一的结构化解析与 Heading-aware parent-child 切片后写入 MySQL/Milvus。
- 35 条稳定 ID 的 golden dataset，覆盖简单、组合、流程和权限问题。
- 4 个演示账号，分别代表管理员、研发、知识运营和财务。
- 6 条知识缺口样例，既包含已被新文档解决的问题，也包含待运营处理的问题。

## 文档清单

| 文件 | 主题 | ACL | 最适合演示的问题 |
|---|---|---|---|
| `company_handbook.txt` | 工时、试用期、福利、通用纪律 | 公共 | 核心工作时间和每周工时 |
| `expense_travel_policy.md` | 差旅标准、票据、报销时限 | 公共 | P7 在上海住宿上限、多久到账 |
| `leave_attendance_policy.md` | 年假、病假、加班和调休 | 公共 | 调休有效期、病假材料 |
| `it_service_catalog.md` | 服务台、账号、设备和故障等级 | 公共 | 设备丢失后如何处置 |
| `information_security_policy.md` | 数据分级、共享和删除 SLA | 公共 | 客户数据删除各阶段时限 |
| `procurement_vendor_policy.md` | 采购、比价、供应商和紧急流程 | 公共 | 5 万元以上需要几家报价 |
| `remote_work_meeting_policy.md` | 远程办公、补贴和会议录制 | 公共 | 每月远程天数和补贴 |
| `customer_support_sla.md` | S1-S4 响应、升级和复盘 | 公共 | S1 响应、更新和恢复目标 |
| `onboarding_guide.md` | 研发入职、环境搭建和冒烟测试 | 研发部门 | 新人第一天下午执行哪些命令 |
| `rag_tech_guide.md` | Hybrid Search、RRF 和 BGE | ENGINEER | 两路召回、融合和精排模型 |
| `incident_response.md` | P0-P3 事故响应和 RTO | ENGINEER | P0 响应、建群和 RTO |
| `engineering_release_policy.md` | 发布窗口、灰度和回滚阈值 | ENGINEER | 发布窗口和 5/25/50/100 灰度 |
| `finance_budget_2026.md` | 云预算和采购审批 | 财务部门 | Q3 预算总额及三个分项 |
| `knowledge_governance_playbook.md` | 入库、评测和内容待办 | KNOWLEDGE_MANAGER | 内容待办的完整处理步骤 |

### 异构评测扩展集

| 格式 | 文件 | 主题 | ACL |
|---|---|---|---|
| TXT | `office_access_safety.txt` | 门禁、访客与异常处置 | 公共 |
| TXT | `payroll_benefits_faq.txt` | 发薪与补充医疗 | 公共 |
| TXT | `data_backup_contacts.txt` | 备份联系人与升级规则 | ENGINEER |
| TXT | `cafeteria_shuttle_guide.txt` | 园区餐厅与班车 | 公共 |
| TXT | `legal_contract_intake.txt` | 合同初审材料与 SLA | 公共 |
| DOCX | `project_delivery_playbook.docx` | 项目里程碑与状态分级 | 公共 |
| DOCX | `performance_review_policy.docx` | 绩效校准与申诉 | 公共 |
| DOCX | `crm_sales_process.docx` | 商机与折扣审批 | 公共 |
| DOCX | `asset_inventory_policy.docx` | IT 资产盘点与报废 | 研发部门 |
| DOCX | `training_certification_guide.docx` | 培训与认证 | 公共 |
| DOCX | `business_continuity_plan.docx` | 业务连续性与恢复目标 | 公共 |
| PDF | `cloud_resource_quota.pdf` | 云资源配额与扩容 | ENGINEER |
| PDF | `database_backup_standard.pdf` | 数据库备份与恢复 | ENGINEER |
| PDF | `privacy_request_sop.pdf` | 个人信息权利请求 | 公共 |
| PDF | `vendor_security_assessment.pdf` | 供应商安全准入 | 公共 |
| PDF | `api_gateway_operations.pdf` | API 网关限流与熔断 | ENGINEER |
| PDF | `quality_release_checklist.pdf` | 软件质量发布门禁 | ENGINEER |
| PDF | `customer_onboarding_sop.pdf` | 企业客户开通交付 | 公共 |

## 角色可见性

| 账号 | 可见文档 | 产品入口 | 不应拥有的能力 |
|---|---:|---|---|
| `admin_demo` | 14 | 全部入口、权限管理 | 无 |
| `engineer_demo` | 12 | 普通问答、RAG 实验室、MCP、Trace、系统状态 | 财务和知识运营私有文档 |
| `knowledge_demo` | 9 | 普通问答、文档、内容待办、质量评测 | RAG 实验室、MCP、财务/研发私有文档 |
| `finance_demo` | 9 | 普通问答、被授权文档 | 开发者工具、研发/知识运营私有文档 |

这里刻意区分了两个权限：`chat:use` 是业务问答能力，`rag:query` 是 RAG
实验室的调试能力。财务和知识运营可以使用底层 RAG 得到答案，但不会因此看到
策略切换、Trace 或 MCP 工具。

默认密码均为 `Demo@2026!`，仅用于本机演示。

## 维护规则

新增或修改演示文档时，按以下顺序保持数据同步：

1. 修改本目录下的源文档。
2. 在 `scripts/seed_demo.py` 的 `DOCUMENTS` 中声明标题、文件名和 ACL。
3. 在 `tests/evaluation/datasets/golden_dataset.jsonl` 增加或更新问答。
4. 运行 `uv run python scripts/seed_demo.py --dry-run` 检查 manifest。
5. 运行完整 seed 后执行 `scripts/demo_smoke.py` 和相关 RAG matrix case。

种子脚本使用稳定 UUID，重复执行会更新同一批数据。它不会删除与 manifest
无关的用户数据；`--prune-legacy-demo` 也只处理早期同文件名、同内容的演示副本。
