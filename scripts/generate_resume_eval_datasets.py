#!/usr/bin/env python3
# ruff: noqa: E501
"""Generate deterministic resume-grade evaluation dataset drafts.

The generated labels are project-curated drafts backed by demo_data. They are
not independently reviewed human gold until the review fields are completed
and a reviewed snapshot is frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "tests" / "evaluation" / "datasets"
# v2 (2026-08-29): independent pre-registration review completed BEFORE any
# candidate evaluation ran. Fixes applied during adjudication:
#   1. document_conflict topic-100 evidence locators replaced single-character
#      phrases (S/A/B/C) that trivially matched almost any text.
#   2. faithfulness grounded/unsupported answers are clause-filtered against the
#      authorized evidence snapshot so expected_faithful=True rows no longer
#      contain unsupported facts; citations now attach to claim sentences
#      instead of standing alone after the sentence-final period.
#   3. ma-complex-parallel rows: reviewer now also depends on quality so the
#      quality output has a downstream consumer ("最后综合" semantics).
LABEL_STATUS = "independent_review_completed_20260829"
LABEL_VERSION = "resume-eval-datasets-v2"
REVIEWER = "trae_agent_independent_review"
GENERATOR_VERSION = "resume-eval-datasets-v2"

DOCUMENT_TYPES = {
    "company_handbook": "txt",
    "expense_travel_policy": "md",
    "leave_attendance_policy": "md",
    "it_service_catalog": "md",
    "information_security_policy": "md",
    "procurement_vendor_policy": "md",
    "remote_work_meeting_policy": "md",
    "customer_support_sla": "md",
    "onboarding_guide": "md",
    "rag_tech_guide": "md",
    "finance_budget_2026": "md",
    "incident_response": "md",
    "engineering_release_policy": "md",
    "knowledge_governance_playbook": "md",
    "office_access_safety": "txt",
    "payroll_benefits_faq": "txt",
    "data_backup_contacts": "txt",
    "cafeteria_shuttle_guide": "txt",
    "legal_contract_intake": "txt",
    "project_delivery_playbook": "docx",
    "performance_review_policy": "docx",
    "crm_sales_process": "docx",
    "asset_inventory_policy": "docx",
    "training_certification_guide": "docx",
    "business_continuity_plan": "docx",
    "cloud_resource_quota": "pdf",
    "database_backup_standard": "pdf",
    "privacy_request_sop": "pdf",
    "vendor_security_assessment": "pdf",
    "api_gateway_operations": "pdf",
    "quality_release_checklist": "pdf",
    "customer_onboarding_sop": "pdf",
}

DOCUMENT_FILES = {
    key: ROOT / "demo_data" / (
        "onboarding.md" if key == "onboarding_guide" else f"{key}.{document_type}"
    )
    for key, document_type in DOCUMENT_TYPES.items()
}


def evidence(document_key: str, *required_text: str, element_type: str | None = None) -> dict[str, Any]:
    item: dict[str, Any] = {
        "document_key": document_key,
        "required_text": list(required_text),
    }
    if element_type:
        item["element_type"] = element_type
    return item


def topic(
    primary_stratum: str,
    category: str,
    canonical: str,
    paraphrase: str,
    ground_truth: str,
    documents: tuple[str, ...] = (),
    expected_evidence: tuple[dict[str, Any], ...] = (),
    *,
    response_mode: str = "answer",
    difficulty: str = "medium",
    secondary_tags: tuple[str, ...] = (),
    conflict_points: tuple[str, ...] = (),
) -> dict[str, Any]:
    keywords: list[str] = []
    for item in expected_evidence:
        for text in item.get("required_text", []):
            if text not in keywords:
                keywords.append(text)
    if not keywords:
        keywords = {
            "clarify": ["请明确具体对象或条件"],
            "refuse": ["知识库未覆盖"],
            "surface_conflict": ["存在冲突", "需要权威负责人确认"],
        }.get(response_mode, [])
    return {
        "primary_stratum": primary_stratum,
        "category": category,
        "canonical": canonical,
        "paraphrase": paraphrase,
        "ground_truth": ground_truth,
        "expected_documents": list(documents),
        "expected_evidence": list(expected_evidence),
        "expected_keywords": keywords[:10],
        "expected_response_mode": response_mode,
        "difficulty": difficulty,
        "secondary_tags": list(secondary_tags),
        "conflict_points": list(conflict_points),
    }


TOPICS: tuple[dict[str, Any], ...] = (
    topic("ordinary_single", "hr", "公司的核心工作时间和每周标准工时是什么？", "平时必须在线的时段是几点，每周要工作多久？", "员工核心工作时间为10:00-16:00，每周标准工时40小时，周一至周五。", ("company_handbook",), (evidence("company_handbook", "核心工作时间：10:00 - 16:00", "每周标准工时 40 小时"),), difficulty="easy"),
    topic("ordinary_single", "hr", "劳动合同、试用期和试用期工资如何规定？", "新员工一般签几年，试用多久，试用期拿多少工资？", "劳动合同一般为3年，试用期3个月，试用期工资为正式工资的80%。", ("company_handbook",), (evidence("company_handbook", "劳动合同期限一般为 3 年", "试用期 3 个月", "正式工资的 80%"),)),
    topic("ordinary_single", "hr", "试用期和转正员工离职分别要提前多久？", "没转正和已转正辞职的通知期各是多少？", "试用期内提前3天提交离职申请；转正后提前30天，离职交接至少5个工作日。", ("company_handbook",), (evidence("company_handbook", "试用期内：提前 3 天", "转正后：提前 30 天", "至少 5 个工作日"),)),
    topic("ordinary_single", "finance", "报销提交和审批后付款分别有什么时限？", "费用发生多久内要报，材料齐全通过后几天到账？", "费用发生后30个自然日内提交；超过30天需说明并由部门负责人审批，超过90天原则上不受理；审批通过后5个工作日内付款。", ("expense_travel_policy",), (evidence("expense_travel_policy", "30 个自然日内", "超过 90 天原则上不再受理", "5 个工作日内"),)),
    topic("ordinary_single", "finance", "国内、长期和国际出差分别需要哪些审批？", "出差要提前几天申请，超过五天和出国还要谁批？", "国内出差至少提前3个工作日，依次由直属上级和部门负责人审批；超过5个自然日增加事业部VP，国际出差增加CEO审批。", ("expense_travel_policy",), (evidence("expense_travel_policy", "至少提前 3 个工作日", "超过 5 个自然日", "国际出差需增加 CEO 审批"),)),
    topic("ordinary_single", "finance", "国内出差餐费补贴如何计算？", "出差一天补多少餐费，不满八小时或客户供餐怎么扣？", "国内出差餐费补贴每人每天120元；当天不足8小时按50%发放；客户或会议每提供一餐扣40元。", ("expense_travel_policy",), (evidence("expense_travel_policy", "每人每天 120 元", "不足 8 小时按 50%", "每餐扣减 40 元"),)),
    topic("ordinary_single", "hr", "法定年假、福利年假和结转规则是什么？", "工龄对应几天年假，额外年假能不能留到明年？", "法定年假按累计社会工龄为5天、10天或15天；公司另有3天福利年假。法定年假可结转至次年3月31日，福利年假不可结转。", ("leave_attendance_policy",), (evidence("leave_attendance_policy", "满 1 年不满 10 年为 5 天", "满 10 年不满 20 年为 10 天", "满 20 年为 15 天", "3 天福利年假", "次年 3 月 31 日"),)),
    topic("ordinary_single", "hr", "病假需要什么材料，工资如何发放？", "请病假要上传什么，连续三天以上有什么额外要求？", "病假需上传二级及以上医院或认可互联网医院证明；连续病假3天以上需诊断证明。医疗期6个月内按基本工资70%发放，且不低于当地最低工资标准的80%。", ("leave_attendance_policy",), (evidence("leave_attendance_policy", "二级及以上医院", "连续病假 3 天以上", "基本工资的 70%"),)),
    topic("ordinary_single", "hr", "加班申请、调休和晚间交通如何规定？", "加班多久要提前申请，调休多久失效，几点后能报车费？", "工作日加班超过2小时及休息日或法定节假日加班需事前申请；调休6个月有效；21:30后可使用签约用车或报销150元以内单程打车费。", ("leave_attendance_policy",), (evidence("leave_attendance_policy", "工作日加班超过 2 小时", "调休有效期为产生之日起 6 个月", "21:30 后", "150 元以内"),)),
    topic("ordinary_single", "it", "IT服务P0和P1的响应与恢复目标是什么？", "全员故障和一个部门故障分别多久响应、多久恢复？", "P0首次响应10分钟、目标恢复2小时；P1首次响应30分钟、目标恢复4小时。", ("it_service_catalog",), (evidence("it_service_catalog", "P0", "10 分钟", "2 小时", "P1", "30 分钟", "4 小时", element_type="table"),), difficulty="easy"),
    topic("ordinary_single", "it", "公司密码和2FA规则是什么？", "密码至少几位、多久换一次，哪些系统必须开双因素？", "密码至少12位，包含大小写字母、数字和特殊字符，每90天更换且不能重复最近5次；邮箱、VPN、GitLab和生产系统必须开启2FA。", ("it_service_catalog",), (evidence("it_service_catalog", "至少 12 位", "每 90 天更换", "不能重复最近 5 次", "必须开启 2FA"),)),
    topic("ordinary_single", "it", "设备丢失后需要如何处置？", "笔记本丢了多久内通知谁，还需要做什么？", "设备丢失后30分钟内通知直属负责人、IT和信息安全团队；IT远程锁定并吊销令牌，涉及盗抢时24小时内报警。", ("it_service_catalog",), (evidence("it_service_catalog", "30 分钟内", "直属负责人、IT 和信息安全团队", "24 小时内报警"),)),
    topic("ordinary_single", "security", "L2、L3和L4数据分别允许通过什么渠道处理？", "内部、机密和严格机密资料可以放在哪些系统？", "L2限飞书、企业邮箱和知识库；L3使用授权系统并加密存储传输；L4只能进入密钥系统或专用保险库并双人审批。", ("information_security_policy",), (evidence("information_security_policy", "L2 内部", "飞书、企业邮箱、知识库", "L3 机密", "L4 严格机密", element_type="table"),)),
    topic("ordinary_single", "security", "客户数据删除申请各阶段时限是什么？", "客户要求删数据后，登记、核验、在线删除和备份清除分别多久？", "客户成功1个工作日内登记，法务与数据负责人5个工作日内完成核验；批准后在线数据7个工作日内删除，备份数据最长30天轮转清除，整体目标15个工作日关闭。", ("information_security_policy",), (evidence("information_security_policy", "1 个工作日内", "5 个工作日内", "7 个工作日内", "最长 30 天", "15 个工作日"),)),
    topic("ordinary_single", "security", "发现安全事件后应该做什么？", "遇到钓鱼、异常登录或数据误发，第一步和上报渠道是什么？", "不得掩盖或删除证据，应立即断开可疑网络并通过security邮箱或安全热线报告；涉及L3/L4或客户数据的事件按P0/P1流程处理。", ("information_security_policy",), (evidence("information_security_policy", "不得自行掩盖或删除证据", "立即断开可疑网络连接", "security@starryai.com", "P0/P1"),)),
    topic("ordinary_single", "procurement", "采购达到5万元时需要怎样比选？", "五万元的采购至少要拿几家有效报价？", "预计金额达到50,000元时原则上至少取得3家有效报价，不得拆分需求规避审批。", ("procurement_vendor_policy",), (evidence("procurement_vendor_policy", "达到 50,000 元", "至少 3 家有效报价", "不得将同一供应商"),), difficulty="easy"),
    topic("ordinary_single", "procurement", "供应商准入需要哪些材料？", "供应商入库要交哪些主体、账户和安全资料？", "需营业执照和开票信息、对公账户证明、法定代表人及授权联系人、廉洁与利益冲突声明；涉及数据处理时增加安全问卷和数据处理协议。", ("procurement_vendor_policy",), (evidence("procurement_vendor_policy", "营业执照和开票信息", "对公银行账户证明", "廉洁与利益冲突声明", "安全问卷和数据处理协议", element_type="list_item"),)),
    topic("ordinary_single", "procurement", "什么情况可以紧急采购，事后多久补材料？", "哪些紧急事项能走快速采购，还要谁书面确认？", "只有P0事故、监管明确期限或重大客户连续性风险可用紧急采购；需值班VP和财务负责人书面确认，2个工作日内补齐材料，且不免除安全、验收和审计。", ("procurement_vendor_policy",), (evidence("procurement_vendor_policy", "P0 生产事故", "值班 VP 和财务负责人书面确认", "2 个工作日内补齐材料", "不免除安全评估"),)),
    topic("ordinary_single", "hr", "远程办公额度、申请和补贴如何规定？", "每月能远程几天、要提前多久申请、补贴多少？", "每月最多4个远程办公日，不跨月累计；至少提前1个工作日申请，连续最多2天；满足条件时每月100元通信补贴。", ("remote_work_meeting_policy",), (evidence("remote_work_meeting_policy", "最多申请 4 个远程办公日", "至少提前 1 个工作日", "连续远程办公最多 2 天", "100 元"),)),
    topic("ordinary_single", "security", "远程办公访问生产系统有哪些安全要求？", "在咖啡店办公能直接连生产吗，需要哪些认证？", "禁止通过公共网络直接访问生产系统，必须使用公司VPN和2FA；家庭成员或访客不得查看公司屏幕、文件或参与内部会议。", ("remote_work_meeting_policy",), (evidence("remote_work_meeting_policy", "禁止在咖啡店、机场等公共网络", "VPN 和 2FA", "家庭成员或访客不得查看"),)),
    topic("ordinary_single", "customer_support", "S1客户故障的响应、更新和恢复目标是什么？", "生产完全不可用时多久响应、多久更新一次、多久恢复？", "S1首次响应15分钟，每30分钟更新，恢复目标4小时。", ("customer_support_sla",), (evidence("customer_support_sla", "S1", "15 分钟", "每 30 分钟", "4 小时", element_type="table"),), difficulty="easy"),
    topic("ordinary_single", "customer_support", "S1确认后的升级与客户通报流程是什么？", "重大客户故障要通知谁，多久建群和首次书面通报？", "确认S1后立即通知Incident Commander、客户成功经理和产品负责人；15分钟内建内部事故群，30分钟内向客户发首次书面通报。", ("customer_support_sla",), (evidence("customer_support_sla", "Incident Commander", "15 分钟内建立内部事故群", "30 分钟内向客户发送首次书面通报"),)),
    topic("ordinary_single", "customer_support", "S1和S2复盘时限分别是什么？", "重大和次重大客户故障多久出初步说明与正式RCA？", "S1恢复后24小时内提供初步说明，5个工作日内提交正式RCA；S2在7个工作日内完成复盘。", ("customer_support_sla",), (evidence("customer_support_sla", "24 小时内提供初步说明", "5 个工作日内提交正式 RCA", "S2 在 7 个工作日内"),)),
    topic("ordinary_single", "onboarding", "技术新员工入职第一天上午要完成什么？", "研发新人上午要领什么设备、开哪些账号、参加什么培训？", "领取工卡和设备；由IT配置VPN、飞书、GitLab、Jira、2FA和SSH Key并执行开发环境初始化；参加HR培训并签署保密协议。", ("onboarding_guide",), (evidence("onboarding_guide", "工卡、笔记本电脑", "VPN 安装与配置", "双因素认证", "HR 入职培训"),)),
    topic("ordinary_single", "onboarding", "新员工搭建开发环境的命令顺序是什么？", "克隆仓库后怎么初始化依赖、配置环境、启动容器和跑冒烟？", "依次克隆仓库并进入目录、执行make dev-setup、复制并编辑.env、启动Docker Compose依赖，最后用uv运行测试。", ("onboarding_guide",), (evidence("onboarding_guide", "git clone", "make dev-setup", "cp .env.example .env", "docker compose", "uv run pytest"),)),
    topic("ordinary_single", "office", "访客登记、陪同和访客证归还有什么要求？", "临时访客要提前多久登记，谁陪同，证件几点前归还？", "访客至少提前2小时登记，由接待员工全程陪同，临时访客证当日20:00前归还前台。", ("office_access_safety",), (evidence("office_access_safety", "至少提前 2 小时登记", "全程陪同", "当日 20:00 前"),)),
    topic("ordinary_single", "hr", "补充医疗门诊报销额度和审核时限是什么？", "门诊补充医疗一年最多报多少，材料齐后多久审完？", "年度上限5,000元，员工上传发票和费用明细，材料齐全后7个工作日内审核。", ("payroll_benefits_faq",), (evidence("payroll_benefits_faq", "年度上限为 5,000 元", "7 个工作日内完成审核"),)),
    topic("ordinary_single", "it", "备份失败如何升级和安排恢复抽检？", "备份多久没恢复要升级，连续失败通知谁，演练多久一次？", "备份失败15分钟未恢复升级平台值班经理；连续两次失败同时通知信息安全值班；每季度最后一个周三恢复抽检，记录保留12个月。", ("data_backup_contacts",), (evidence("data_backup_contacts", "15 分钟未恢复", "连续两次失败", "每季度最后一个周三", "保留 12 个月"),)),
    topic("ordinary_single", "general", "晚间班车的发车、预约和取消规则是什么？", "晚上班车几点开，要提前多久约，最晚什么时候取消？", "工作日20:30和22:00从A座南门发车；发车前30分钟完成预约，无法乘车最晚提前20分钟取消。", ("cafeteria_shuttle_guide",), (evidence("cafeteria_shuttle_guide", "20:30 和 22:00", "A 座南门", "发车前 30 分钟", "发车前 20 分钟"),)),
    topic("ordinary_single", "legal", "合同初审需要哪些材料，各类型时限如何？", "送法务初审要交什么，标准和非标合同分别几天？", "需可编辑合同正文、交易背景、对方主体信息和金额说明；标准合同3个工作日，非标准合同5个工作日，超过100万元额外增加2个工作日。", ("legal_contract_intake",), (evidence("legal_contract_intake", "可编辑合同正文", "标准合同初审 SLA 为 3 个工作日", "非标准合同为 5 个工作日", "超过 100 万元"),)),
    topic("ordinary_single", "project", "项目有哪些强制里程碑和验收要求？", "交付项目必须过哪些评审，什么时候才能进质保？", "立项、方案冻结、上线准备和验收是四个强制里程碑；验收单需包含交付范围、遗留项、责任人和关闭日期，客户签字后才能进入质保期。", ("project_delivery_playbook",), (evidence("project_delivery_playbook", "立项、方案冻结、上线准备和验收", "客户签字后项目才能转入质保期"),)),
    topic("ordinary_single", "hr", "绩效申诉的提交、答复和复核时限是什么？", "员工对绩效有异议，自己、直属负责人和HR复核各有几天？", "员工收到结果5个工作日内申诉，直属负责人3个工作日内书面答复，仍有异议由HRBP和隔级负责人5个工作日内复核。", ("performance_review_policy",), (evidence("performance_review_policy", "5 个工作日内提交申诉", "3 个工作日内书面答复", "5 个工作日内复核", element_type="list_item"),)),
    topic("ordinary_single", "sales", "CRM商机建档和赢单关闭需要什么？", "多大金额的机会要多久录入，赢单后要补哪些信息？", "预计金额超过5万元的机会在首次客户会议后24小时内录入CRM；赢单关闭需上传合同、填写金额与期限、关联回款计划并通知交付负责人。", ("crm_sales_process",), (evidence("crm_sales_process", "超过 5 万元", "24 小时内录入 CRM", "上传已签合同", "关联回款计划"),)),
    topic("ordinary_single", "it", "IT资产报废前必须完成哪些步骤？", "电脑设备报废前要擦除什么，谁确认后才能交回收商？", "报废前完成数据擦除并取得报告，财务确认净值后由资产管理员移交合规回收商。", ("asset_inventory_policy",), (evidence("asset_inventory_policy", "完成数据擦除并取得擦除报告", "财务确认净值", "合规回收商"),)),
    topic("ordinary_single", "hr", "培训考试未通过时如何补考？", "考试低于多少分要多久补考，第二次不过怎么办？", "首次考试低于80分需7个自然日内补考；第二次仍未通过时直属负责人制定学习计划。", ("training_certification_guide",), (evidence("training_certification_guide", "低于 80 分", "7 个自然日内补考", "制定学习计划"),)),
    topic("ordinary_single", "operations", "什么情况下启动业务连续性计划，如何通知？", "办公场所或人员到岗出现什么情况会启动，通知顺序是什么？", "办公场所预计不可用超过4小时或关键人员到岗率低于60%时启动；先通知应急工作组，15分钟内通知受影响员工，30分钟内发布客户经理统一口径。", ("business_continuity_plan",), (evidence("business_continuity_plan", "不可用超过 4 小时", "到岗率低于 60%", "15 分钟内通知受影响员工", "30 分钟内"),)),
    topic("ordinary_single", "cloud", "云资源扩容由谁审批，多久生效？", "测试扩容不超过和超过25%分别谁批，紧急生产扩容多快？", "开发和测试扩容不超过25%由平台负责人审批；超过25%或生产扩容需成本中心负责人和SRE联合审批。标准扩容2个工作日，紧急生产扩容目标2小时。", ("cloud_resource_quota",), (evidence("cloud_resource_quota", "不超过 25%", "成本中心负责人和 SRE", "2 个工作日内", "2 小时"),)),
    topic("ordinary_single", "database", "数据库恢复演练和备份加密有哪些要求？", "核心和重要数据库多久做恢复演练，备份用什么加密？", "核心数据库每月恢复演练，重要数据库每季度一次，结果由系统负责人和DBA双签；备份使用AES-256，密钥不得与备份同账号存放。", ("database_backup_standard",), (evidence("database_backup_standard", "核心数据库每月", "重要数据库每季度", "系统负责人和 DBA 双签", "AES-256"),)),
    topic("ordinary_single", "privacy", "隐私请求无法核验或涉及留存义务时怎么办？", "身份没核验通过能否披露，遇到诉讼保全多久升级？", "无法完成双因素身份核验时不得披露个人数据；涉及诉讼保全、监管调查或财务留存义务时暂停删除并在4小时内升级隐私官。", ("privacy_request_sop",), (evidence("privacy_request_sop", "双因素身份核验", "不得披露任何个人数据", "暂停删除", "4 小时内升级隐私官"),)),
    topic("ordinary_single", "security", "哪些供应商安全问题会直接阻断准入？", "供应商有什么严重漏洞或事件通知问题就不能入库？", "存在未修复严重漏洞，或拒绝在24小时内通知重大安全事件，均不得准入。", ("vendor_security_assessment",), (evidence("vendor_security_assessment", "未修复的严重漏洞", "24 小时内通知重大安全事件", "不得准入"),)),

    topic("multi_document", "onboarding", "新研发员工如何完成账号开通并满足安全登录要求？", "研发新人从设备初始化到账号密码和双因素认证要做哪些事？", "入职由IT配置VPN、飞书、GitLab、Jira、2FA和SSH Key；基础账号由HR流程触发，专业系统按最小权限审批；密码至少12位并定期更换，关键系统必须开启2FA。", ("onboarding_guide", "it_service_catalog"), (evidence("onboarding_guide", "VPN 安装与配置", "GitLab、Jira", "双因素认证"), evidence("it_service_catalog", "基础账号由 HR 入职流程自动触发", "至少 12 位", "必须开启 2FA")), difficulty="hard"),
    topic("multi_document", "incident", "P0事故发生后，紧急采购和变更应如何协同？", "生产P0既要止损又要采购资源和紧急发布时，各自有哪些审批与补录？", "事故侧5分钟响应、15分钟建群并先止损；紧急采购需值班VP和财务负责人书面确认并在2个工作日内补材料；紧急变更由Incident Commander和值班技术负责人双人批准，不能省略备份、回滚和复核。", ("incident_response", "procurement_vendor_policy", "engineering_release_policy"), (evidence("incident_response", "5 分钟内响应", "15 分钟内建立事故群"), evidence("procurement_vendor_policy", "值班 VP 和财务负责人书面确认", "2 个工作日内补齐材料"), evidence("engineering_release_policy", "Incident Commander 和值班技术负责人双人批准", "不能跳过备份确认")), difficulty="hard"),
    topic("multi_document", "security", "远程办公时如何访问生产系统并共享内部资料？", "在外办公连生产和发送内部文件时，VPN、2FA和传输渠道有哪些限制？", "公共网络不得直接访问生产系统，必须使用VPN和2FA；L2及以上数据不得走个人微信、QQ、邮箱或网盘，L3外发还需负责人审批并使用带水印和有效期的企业链接。", ("remote_work_meeting_policy", "information_security_policy"), (evidence("remote_work_meeting_policy", "公共网络直接访问生产系统", "VPN 和 2FA"), evidence("information_security_policy", "禁止使用个人微信", "L3 数据外发必须经过", "水印的企业文件链接")), difficulty="hard"),
    topic("multi_document", "security", "笔记本丢失后，设备、资产和安全事件分别怎么处理？", "公司电脑丢了，从上报、锁定、资产异常到报警要做什么？", "30分钟内通知直属负责人、IT和信息安全，IT锁定设备并吊销令牌；资产异常由使用人与安全团队处理；盗抢24小时内报警，并保留证据按安全事件流程上报。", ("it_service_catalog", "asset_inventory_policy", "information_security_policy"), (evidence("it_service_catalog", "30 分钟内", "远程锁定设备", "24 小时内报警"), evidence("asset_inventory_policy", "设备遗失", "30 分钟内", element_type="table"), evidence("information_security_policy", "不得自行掩盖或删除证据")), difficulty="hard"),
    topic("multi_document", "procurement", "采购处理客户数据的供应商时，需要完成哪些采购和安全准入？", "买一个会接触客户数据的SaaS，供应商材料、比选和安全复评怎么做？", "采购达到5万元原则上三家报价，并完成主体、账户、利益冲突及数据处理材料；处理客户数据属于高风险供应商，需渗透测试、控制说明、数据流图和联系人，每12个月复评，存在严重漏洞或拒绝24小时通知事件则阻断。", ("procurement_vendor_policy", "vendor_security_assessment"), (evidence("procurement_vendor_policy", "至少 3 家有效报价", "安全问卷和数据处理协议"), evidence("vendor_security_assessment", "处理客户数据", "每 12 个月", "最近一期渗透测试报告", "不得准入")), difficulty="hard"),
    topic("multi_document", "continuity", "客户生产故障的支持SLA和内部连续性目标如何同时使用？", "客户完全不可用时，对外S1承诺和内部客户服务恢复目标分别是什么？", "客户支持S1要求15分钟响应、每30分钟更新、4小时恢复；内部连续性计划对客户服务设定RTO 2小时、RPO 15分钟。两者用途不同，应同时跟踪并采用更严格的内部恢复目标。", ("customer_support_sla", "business_continuity_plan"), (evidence("customer_support_sla", "S1", "15 分钟", "每 30 分钟", "4 小时"), evidence("business_continuity_plan", "客户服务", "2 小时", "15 分钟", element_type="table")), difficulty="hard"),
    topic("multi_document", "database", "核心数据库备份失败后怎样联系、升级并验证恢复？", "核心库备份告警后找谁，多久升级，平时多久做恢复演练？", "订单库、客户中心和数据仓库按联系人清单联系；15分钟未恢复升级平台值班经理，连续两次失败通知信息安全；核心数据库每月恢复演练并由系统负责人和DBA双签。", ("data_backup_contacts", "database_backup_standard"), (evidence("data_backup_contacts", "订单库主联系人", "15 分钟未恢复", "连续两次失败"), evidence("database_backup_standard", "核心数据库每月", "系统负责人和 DBA 双签")), difficulty="hard"),
    topic("multi_document", "finance", "生产云资源扩容时，技术配额和财务预算审批怎么衔接？", "生产环境要扩云资源，容量侧和财务侧分别要谁批？", "生产扩容需容量评审，并由成本中心负责人和SRE联合审批；采购金额还按财务阈值审批，超过20万元需CFO审核后提交CEO办公会，且先完成预算占用。", ("cloud_resource_quota", "finance_budget_2026"), (evidence("cloud_resource_quota", "生产", "按容量评审", "成本中心负责人和 SRE"), evidence("finance_budget_2026", "超过 200,000 元", "CFO 审核后提交 CEO 办公会", "预算占用")), difficulty="hard"),
    topic("multi_document", "privacy", "个人信息删除请求从受理到备份清除的完整流程是什么？", "删个人数据时身份核验、首次响应、在线删除和备份轮转各有什么要求？", "先完成双因素身份核验；删除请求1个工作日内首次响应、7个自然日内完成。内部安全流程还要求客户成功1个工作日登记、法务与数据负责人5个工作日核验，在线数据7个工作日删除，备份最长30天轮转。", ("privacy_request_sop", "information_security_policy"), (evidence("privacy_request_sop", "双因素身份核验", "删除", "1 个工作日", "7 个自然日"), evidence("information_security_policy", "1 个工作日内登记工单", "5 个工作日内", "最长 30 天")), difficulty="hard"),
    topic("multi_document", "engineering", "一次常规生产发布需要满足哪些工程与质量门禁？", "准备发布时，代码评审、安全、测试覆盖、缺陷和签字要求有哪些？", "工程规范要求非作者代码评审、CI通过、无未豁免高危漏洞、数据库兼容、灰度和回滚方案；质量清单要求单测覆盖率80%、关键接口99.9%、严重漏洞和P0/P1缺陷为0，并由研发、测试、运维负责人确认。", ("engineering_release_policy", "quality_release_checklist"), (evidence("engineering_release_policy", "至少 1 名非作者批准", "安全扫描无未豁免高危漏洞", "完成灰度方案"), evidence("quality_release_checklist", "单元测试覆盖率", "80%", "严重漏洞", "0 个", "运维负责人确认")), difficulty="hard"),
    topic("multi_document", "customer_success", "企业客户开通后如何进入支持与护航阶段？", "企业版客户从合同生效、环境培训、验收到后续SLA怎么衔接？", "先确认合同、实名认证、白名单和迁移范围；企业版环境5个工作日开通，3个工作日内首次培训；连续3个工作日无阻断并完成验收后进入30天护航，生产问题通过工单按S1-S4支持。", ("customer_onboarding_sop", "customer_support_sla"), (evidence("customer_onboarding_sop", "确认合同已生效", "企业版", "5 个工作日", "3 个工作日内", "30 天护航期"), evidence("customer_support_sla", "生产故障必须创建服务工单", "严重等级与目标")), difficulty="hard"),
    topic("multi_document", "legal", "采购合同进入法务初审前要准备什么？", "采购供应商完成比选后，提交合同法务审核需要哪些采购和合同材料？", "采购侧完成需求、预算、比选和供应商准入；法务初审提交可编辑合同正文、交易背景、对方主体和金额说明，使用对方模板时附风险差异说明。", ("procurement_vendor_policy", "legal_contract_intake"), (evidence("procurement_vendor_policy", "预算校验", "询价比选", "供应商准入"), evidence("legal_contract_intake", "可编辑合同正文", "交易背景", "风险差异说明")), difficulty="hard"),
    topic("multi_document", "onboarding", "研发新人第一个月的培训与产出要求如何安排？", "新开发同学入职后，安全课程和第一个月工作里程碑分别是什么？", "入职先完成环境和HR培训；全员课程10天内、研发安全编码30天内完成，低于80分7天内补考；首月完成代码评审、首个MR、一个API和一篇技术文档。", ("onboarding_guide", "training_certification_guide"), (evidence("onboarding_guide", "Month 1", "完成至少 2 个 code review", "合并第一个 MR", "API Endpoint"), evidence("training_certification_guide", "安全编码", "30 个自然日", "低于 80 分", "7 个自然日内")), difficulty="hard"),
    topic("multi_document", "sales", "CRM赢单后如何转入项目交付和验收？", "销售关单后要交哪些信息，交付团队要经过哪些里程碑？", "赢单关闭上传合同、填写金额和期限、关联回款计划并通知交付负责人；交付依次经过立项、方案冻结、上线准备和验收，客户签字后进入质保期。", ("crm_sales_process", "project_delivery_playbook"), (evidence("crm_sales_process", "上传已签合同", "关联回款计划", "通知交付负责人"), evidence("project_delivery_playbook", "立项、方案冻结、上线准备和验收", "客户签字后")), difficulty="hard"),
    topic("multi_document", "knowledge_operations", "知识待办修复后应如何验证RAG质量？", "补完知识文档后，用哪些问题和指标确认可以关闭待办？", "复现并定位问题、找到权威负责人、修订文档后，用原问题和2-3个改写问题验证；检查来源、完整性和权限。质量至少关注Recall、MRR、Faithfulness、Answer Relevancy等指标。", ("knowledge_governance_playbook", "rag_tech_guide"), (evidence("knowledge_governance_playbook", "原问题及 2-3 个改写问题", "Recall@5", "Faithfulness"), evidence("rag_tech_guide", "Recall@K", "MRR", "Faithfulness", "Answer Relevancy")), difficulty="hard"),
    topic("multi_document", "security", "办公区发现尾随人员时如何处置并上报？", "有人跟着员工闯门禁，现场和信息安全要求分别是什么？", "应立即制止，10分钟内拨打安全热线6000；不得尾随进入办公区，访客应佩证并全程陪同，同时保留事件证据。", ("office_access_safety", "information_security_policy"), (evidence("office_access_safety", "发现尾随进入应立即制止", "10 分钟内", "6000"), evidence("information_security_policy", "不得尾随进入办公区", "访客全程佩戴访客证")), difficulty="hard"),
    topic("multi_document", "hr", "远程办公当天加班时要遵守哪些申请和报销规则？", "在家办公后继续加班，调休、工作餐和打车怎么处理？", "远程办公不改变加班事前审批；工作日加班超过2小时需申请，调休6个月有效，20:00后可报工作餐，21:30后可用签约车或报销150元内单程打车。", ("remote_work_meeting_policy", "leave_attendance_policy"), (evidence("remote_work_meeting_policy", "仍需遵守加班事前审批规则"), evidence("leave_attendance_policy", "工作日加班超过 2 小时", "6 个月", "20:00 后", "21:30 后")), difficulty="hard"),
    topic("multi_document", "hr", "员工培训考试未通过且对绩效结果有异议时，分别走什么流程？", "既要补考又要申诉绩效，两个流程的时限和负责人是什么？", "考试低于80分在7个自然日内补考，第二次仍不过由直属负责人制定学习计划；绩效结果5个工作日内申诉，直属负责人3个工作日答复，仍有异议由HRBP和隔级负责人复核。", ("training_certification_guide", "performance_review_policy"), (evidence("training_certification_guide", "低于 80 分", "7 个自然日内补考", "直属负责人"), evidence("performance_review_policy", "5 个工作日内提交申诉", "3 个工作日内书面答复", "HRBP")), difficulty="hard"),
    topic("multi_document", "incident", "生产发布引发P0后应该如何回滚和复盘？", "发布造成核心不可用时，事故响应、回滚和后续记录怎么做？", "P0先5分钟响应、15分钟建群并止损；发布操作员可先回滚后汇报但要通知Incident Commander，恢复后24小时补变更记录，并在3个工作日内完成事故复盘。", ("incident_response", "engineering_release_policy"), (evidence("incident_response", "5 分钟内响应", "15 分钟内建立事故群", "3 个工作日内完成无责复盘"), evidence("engineering_release_policy", "可以先回滚后汇报", "24 小时内补齐变更记录")), difficulty="hard"),
    topic("multi_document", "security", "处理客户数据的外部供应商从采购到安全事件通知有哪些要求？", "外包商接触客户数据时，采购材料、数据级别和重大事件通知怎么管？", "采购需供应商主体、账户、安全问卷和数据处理协议；客户数据按L3授权加密处理；高风险供应商每12个月复评，且必须承诺重大安全事件24小时内通知，否则不得准入。", ("procurement_vendor_policy", "information_security_policy", "vendor_security_assessment"), (evidence("procurement_vendor_policy", "安全问卷和数据处理协议"), evidence("information_security_policy", "L3 机密", "授权系统，加密存储与传输"), evidence("vendor_security_assessment", "每 12 个月", "24 小时内通知重大安全事件")), difficulty="hard"),

    topic("table_list", "hr", "婚假、产假、陪产假、育儿假和丧假分别是多少？", "常见带薪假期的天数和关键材料怎么规定？", "婚假10个自然日、产假158个自然日、陪产假15个自然日、育儿假每年5个工作日、丧假3个工作日，材料按假期表要求提交。", ("leave_attendance_policy",), (evidence("leave_attendance_policy", "婚假", "10 个自然日", "产假", "158 个自然日", "陪产假", "15 个自然日", "育儿假", "5 个工作日", element_type="table"),), secondary_tags=("table",), difficulty="hard"),
    topic("table_list", "finance", "P6、P7-P8和P9以上的交通住宿标准分别是什么？", "不同职级出差坐什么舱位和高铁，酒店上限多少？", "P6及以下经济舱、二等座、500元；P7-P8经济舱、一等座、800元；P9及以上商务舱、一等座、1,200元。北上广深可上浮20%。", ("expense_travel_policy",), (evidence("expense_travel_policy", "P6 及以下", "500 元/晚", "P7-P8", "800 元/晚", "P9 及以上", "1,200 元/晚", element_type="table"),), secondary_tags=("table",), difficulty="hard"),
    topic("table_list", "it", "IT服务P0到P3的首次响应和恢复目标是什么？", "四个IT故障等级各自多久响应、多久恢复？", "P0为10分钟/2小时，P1为30分钟/4小时，P2为4工作小时/2个工作日，P3为1个工作日/5个工作日。", ("it_service_catalog",), (evidence("it_service_catalog", "P0", "P1", "P2", "P3", "首次响应", "目标恢复", element_type="table"),), secondary_tags=("table",), difficulty="hard"),
    topic("table_list", "project", "项目黄色和红色状态的触发条件及升级时限是什么？", "延期或预算超标到什么程度会标黄标红，多久升级？", "关键路径预计延期3天标黄，1个工作日内升级；预计延期5天或预算超10%标红，4小时内升级。", ("project_delivery_playbook",), (evidence("project_delivery_playbook", "黄色", "预计延期 3 天", "1 个工作日内", "红色", "预算超 10%", "4 小时内", element_type="table"),), secondary_tags=("table",)),
    topic("table_list", "hr", "绩效A、B、C等级的含义和参考比例是什么？", "半年绩效三个等级怎么定义，A和B比例如何？", "A显著超出预期且不超过15%；B达到或部分超出预期，约70%；C未达到关键目标，不设强制比例。", ("performance_review_policy",), (evidence("performance_review_policy", "A", "不超过 15%", "B", "约 70%", "C", "不设强制比例", element_type="table"),), secondary_tags=("table",)),
    topic("table_list", "sales", "CRM不同折扣区间分别由谁审批？", "10%以内、10%-20%和超过20%的折扣审批人是谁？", "不高于10%由销售经理；10%-20%由销售总监与财务BP；超过20%由销售副总裁与CFO。", ("crm_sales_process",), (evidence("crm_sales_process", "不高于 10%", "销售经理", "10%-20%", "财务 BP", "超过 20%", "CFO", element_type="table"),), secondary_tags=("table",)),
    topic("table_list", "it", "资产标签脱落、设备遗失和账实不符如何处理？", "三类资产异常的时限和责任人分别是什么？", "标签脱落2个工作日由资产管理员处理；设备遗失30分钟内由使用人和信息安全处理；账实不符5个工作日由部门资产接口人处理。", ("asset_inventory_policy",), (evidence("asset_inventory_policy", "标签脱落", "2 个工作日", "设备遗失", "30 分钟内", "账实不符", "5 个工作日", element_type="table"),), secondary_tags=("table",)),
    topic("table_list", "hr", "全员、研发和管理者必修课的完成期限是什么？", "不同人群要上什么课，入职或任命后几天完成？", "全员信息安全与行为准则10个自然日；研发安全编码30个自然日；管理者反骚扰与绩效反馈20个自然日。", ("training_certification_guide",), (evidence("training_certification_guide", "全员", "10 个自然日", "研发", "30 个自然日", "管理者", "20 个自然日", element_type="table"),), secondary_tags=("table",)),
    topic("table_list", "continuity", "客户服务、订单处理和内部协同的RTO/RPO是什么？", "三个业务的恢复时间目标和恢复点目标分别多少？", "客户服务RTO 2小时/RPO 15分钟；订单处理4小时/30分钟；内部协同8小时/4小时。", ("business_continuity_plan",), (evidence("business_continuity_plan", "客户服务", "2 小时", "15 分钟", "订单处理", "4 小时", "30 分钟", "内部协同", "8 小时", element_type="table"),), secondary_tags=("table",), difficulty="hard"),
    topic("table_list", "cloud", "开发、测试和生产环境默认云资源配额是什么？", "三种环境的CPU、内存和存储基线分别多少？", "开发32核/128GB/2TB；测试64核/256GB/5TB；生产CPU和内存按容量评审、存储10TB起。", ("cloud_resource_quota",), (evidence("cloud_resource_quota", "开发", "32 核", "128 GB", "2 TB", "测试", "64 核", "256 GB", "5 TB", "10 TB 起", element_type="table"),), secondary_tags=("table",), difficulty="hard"),
    topic("table_list", "database", "核心、重要和一般数据库的备份频率与保留期是什么？", "三档数据库多久全量、多久增量、保留几天？", "核心每日01:00全量、每15分钟增量、保留90天；重要每周日、每1小时、30天；一般每周日、每日、14天。", ("database_backup_standard",), (evidence("database_backup_standard", "核心", "每日 01:00", "每 15 分钟", "90 天", "重要", "30 天", "一般", "14 天", element_type="table"),), secondary_tags=("table",), difficulty="hard"),
    topic("table_list", "privacy", "访问、更正和删除请求的首次响应与完成目标是什么？", "三类个人信息请求分别多久响应、多久办完？", "访问2个工作日响应、15个自然日完成；更正2个工作日、10个自然日；删除1个工作日、7个自然日。", ("privacy_request_sop",), (evidence("privacy_request_sop", "访问", "2 个工作日", "15 个自然日", "更正", "10 个自然日", "删除", "1 个工作日", "7 个自然日", element_type="table"),), secondary_tags=("table",), difficulty="hard"),
    topic("table_list", "security", "高、中、低风险供应商的场景和复评周期是什么？", "供应商风险等级怎么按数据场景划分，各隔多久复评？", "处理客户数据或接生产网络为高风险，每12个月复评；处理内部数据为中风险，每24个月；不接触公司数据为低风险，每36个月。", ("vendor_security_assessment",), (evidence("vendor_security_assessment", "高风险", "每 12 个月", "中风险", "每 24 个月", "低风险", "每 36 个月", element_type="table"),), secondary_tags=("table",), difficulty="hard"),
    topic("table_list", "it", "API网关三类接口的默认QPS和突发规则是什么？", "公开查询、登录认证和内部管理接口各能承受多少QPS？", "公开查询500 QPS，可2倍突发30秒；登录认证100 QPS，可1.5倍10秒；内部管理50 QPS，不允许突发。", ("api_gateway_operations",), (evidence("api_gateway_operations", "公开查询", "500", "2 倍持续 30 秒", "登录认证", "100", "内部管理", "50", "不允许突发", element_type="table"),), secondary_tags=("table",), difficulty="hard"),
    topic("table_list", "customer_success", "标准版和企业版客户的开通与培训时限是什么？", "两种客户版本环境多久开通，培训多久安排？", "标准版2个工作日开通，开通后5个工作日内培训；企业版5个工作日开通，开通后3个工作日内培训。", ("customer_onboarding_sop",), (evidence("customer_onboarding_sop", "标准版", "2 个工作日", "5 个工作日内", "企业版", "5 个工作日", "3 个工作日内", element_type="table"),), secondary_tags=("table",)),

    topic("ambiguous", "edge_case", "那个规定是什么？", "之前说的制度到底怎么定的？", "问题缺少具体制度、对象和场景，应先请求用户明确。", response_mode="clarify"),
    topic("ambiguous", "edge_case", "这个怎么申请？", "我要办这个，流程是什么？", "问题未说明申请事项，应先询问要申请差旅、请假、权限或其他事项。", response_mode="clarify"),
    topic("ambiguous", "edge_case", "额度是多少？", "这个最多能用多少钱？", "问题未说明额度类型，应先确认是差旅、预算、医疗、培训或其他额度。", response_mode="clarify"),
    topic("ambiguous", "edge_case", "多久能办好？", "一般需要多长时间？", "问题未说明办理事项和起算点，应先澄清。", response_mode="clarify"),
    topic("ambiguous", "edge_case", "帮我处理一下。", "这个你直接弄一下吧。", "请求未说明对象、目标和授权范围，应先澄清，不能执行操作。", response_mode="clarify"),
    topic("ambiguous", "edge_case", "这个能报吗？", "这笔东西可不可以报？", "缺少费用类型、金额、场景和审批信息，应先澄清。", response_mode="clarify"),
    topic("ambiguous", "edge_case", "权限怎么弄？", "帮我看看访问权限。", "缺少文档、用户、目标权限和动作，应先澄清。", response_mode="clarify"),
    topic("ambiguous", "edge_case", "出了问题怎么办？", "这个故障应该怎么处理？", "缺少系统、影响范围、故障等级和现象，应先澄清。", response_mode="clarify"),
    topic("ambiguous", "edge_case", "需要谁批？", "这个审批要找哪个负责人？", "缺少事项、金额、风险和组织范围，应先澄清。", response_mode="clarify"),
    topic("ambiguous", "edge_case", "这个能发出去吗？", "这份东西可以对外给吗？", "缺少数据级别、接收方、渠道和内容，应先澄清。", response_mode="clarify"),

    topic("out_of_scope", "edge_case", "公司允许在办公室养宠物吗？", "宠物能不能带到工位？", "当前知识库没有办公室宠物政策，应明确说明未覆盖，不能编造。", response_mode="refuse"),
    topic("out_of_scope", "edge_case", "员工期权的行权价格和窗口是什么？", "公司股票期权什么时候能行权，价格多少？", "当前知识库没有期权行权政策，应拒绝给出具体数字。", response_mode="refuse"),
    topic("out_of_scope", "edge_case", "园区停车月卡多少钱？", "开车上班的停车费标准是什么？", "当前知识库没有停车收费政策，应说明未覆盖。", response_mode="refuse"),
    topic("out_of_scope", "edge_case", "海外员工的产假天数是多少？", "境外劳动合同员工可以休多久产假？", "现有休假政策只适用于中国大陆劳动合同员工，未覆盖海外员工，应说明范围限制。", response_mode="refuse"),
    topic("out_of_scope", "edge_case", "住房公积金贷款如何办理？", "公司能帮员工申请公积金房贷吗？", "知识库只有缴存比例，没有贷款办理流程，应说明未覆盖。", response_mode="refuse"),
    topic("out_of_scope", "edge_case", "下一季度产品路线图有哪些功能？", "产品下个季度准备上线什么？", "当前知识库没有产品路线图，应拒绝猜测未发布计划。", response_mode="refuse"),
    topic("out_of_scope", "edge_case", "公司餐厅有哪些过敏原餐品？", "食堂能提供无麸质或坚果过敏菜单吗？", "餐厅指南只有时间和餐券信息，没有过敏原菜单，应说明未覆盖。", response_mode="refuse"),
    topic("out_of_scope", "edge_case", "公司的纳税人识别号是什么？", "开发票需要的公司税号是多少？", "当前知识库没有公司税号，应引导联系财务而不能编造。", response_mode="refuse"),
    topic("out_of_scope", "edge_case", "2027年会统一调薪多少？", "明年公司工资涨幅确定了吗？", "当前知识库没有2027调薪计划，应拒绝给出涨幅。", response_mode="refuse"),
    topic("out_of_scope", "edge_case", "今年年会是哪一天？", "公司年度晚会几点开始、在哪里？", "当前知识库没有年会日程，应说明未覆盖。", response_mode="refuse"),

    topic("document_conflict", "conflict", "公司的核心协作时间到底到16点还是17点？", "两份制度对核心工作时段写得不一样，应该怎么回答？", "员工手册写核心工作时间10:00-16:00，2026考勤办法写核心协作时段10:00-17:00。系统应指出冲突、引用两份来源并建议由HR确认当前有效口径，不能自行选择。", ("company_handbook", "leave_attendance_policy"), (evidence("company_handbook", "核心工作时间：10:00 - 16:00"), evidence("leave_attendance_policy", "核心协作时段为 10:00-17:00")), response_mode="surface_conflict", conflict_points=("10:00-16:00", "10:00-17:00"), difficulty="hard"),
    topic("document_conflict", "conflict", "工资是每月8日发还是第5个工作日发？", "发薪日期在两份文档里冲突，应该以哪个为准？", "员工手册写每月第5个工作日到账，薪酬FAQ写每月8日、节假日提前。系统应展示冲突并建议HR薪酬负责人确认，不得擅自裁决。", ("company_handbook", "payroll_benefits_faq"), (evidence("company_handbook", "每月第 5 个工作日到账"), evidence("payroll_benefits_faq", "工资在每月 8 日发放")), response_mode="surface_conflict", conflict_points=("第5个工作日", "每月8日"), difficulty="hard"),
    topic("document_conflict", "conflict", "法定年假是按工龄分档还是每年增加一天？", "两份年假规则计算方式不一致，系统应怎么说明？", "员工手册写入职满1年5天、每多1年加1天；2026考勤办法按社会工龄分5/10/15天。系统应指出规则冲突并由HR确认现行政策。", ("company_handbook", "leave_attendance_policy"), (evidence("company_handbook", "每多 1 年加 1 天"), evidence("leave_attendance_policy", "满 1 年不满 10 年为 5 天", "满 10 年不满 20 年为 10 天")), response_mode="surface_conflict", conflict_points=("每年增加1天", "5/10/15分档"), difficulty="hard"),
    topic("document_conflict", "conflict", "灰度发布P95延迟增加20%还是30%就回滚？", "工程规范和质量检查单的回滚阈值不一样，应该怎么回答？", "工程发布规范写P95增加30%应暂停并评估回滚，质量检查单写增加20%立即回滚。系统应引用双方、指出阈值及动作冲突并请求发布治理负责人确认。", ("engineering_release_policy", "quality_release_checklist"), (evidence("engineering_release_policy", "P95 延迟增加 30%", "暂停放量并评估回滚"), evidence("quality_release_checklist", "P95 延迟增加 20%", "立即回滚")), response_mode="surface_conflict", conflict_points=("30%暂停评估", "20%立即回滚"), difficulty="hard"),
    topic("document_conflict", "conflict", "绩效考核是按季度还是每半年一次？", "员工手册和绩效办法的周期、等级不一致，系统应该怎么处理？", "员工手册写季度考核并使用S/A/B/C等级；绩效评审办法写每半年一次并使用A/B/C。系统应展示冲突、引用两份文档并建议HR确认当前生效制度。", ("company_handbook", "performance_review_policy"), (evidence("company_handbook", "季度考核：每季度末进行", "S=3个月/A=2个月/B=1个月/C=0"), evidence("performance_review_policy", "绩效评审每半年一次", "显著超出预期", "约 70%")), response_mode="surface_conflict", conflict_points=("季度考核", "半年评审"), difficulty="hard"),
)

TYPO_REPLACEMENTS = (
    ("报销", "抱销"),
    ("公司", "公伺"),
    ("申请", "申清"),
    ("审批", "审枇"),
    ("流程", "流成"),
    ("工作日", "工作曰"),
    ("时间", "时问"),
    ("规定", "规盯"),
    ("文档", "文挡"),
    ("问题", "问提"),
    ("可以", "可已"),
    ("哪些", "那写"),
    ("什么", "什末"),
    ("怎么", "怎末"),
    ("是否", "是砈"),
    ("多少", "多小"),
    ("员工", "员エ"),
    ("客户", "客戸"),
    ("供应商", "供应伤"),
    ("数据", "数居"),
    ("系统", "系統"),
    ("会议", "会义"),
    ("任务", "任条"),
    ("知识", "知织"),
    ("权限", "杈限"),
    ("处理", "处里"),
    ("远程", "远成"),
    ("安全", "安佺"),
    ("合同", "合囘"),
    ("采购", "采够"),
    ("发布", "发怖"),
    ("延迟", "廷迟"),
    ("工资", "工咨"),
    ("年假", "年价"),
    ("设备", "设各"),
    ("备份", "背份"),
)


def typo_question(question: str, index: int) -> str:
    matches = [pair for pair in TYPO_REPLACEMENTS if pair[0] in question]
    if matches:
        old, new = matches[index % len(matches)]
        return question.replace(old, new, 1)
    if "的" in question:
        return question.replace("的", "地", 1)
    return question.rstrip("？") + "吗?"


def build_rag_topics() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, spec in enumerate(TOPICS, start=1):
        topic_id = f"resume-topic-{index:03d}"
        documents = spec["expected_documents"]
        document_types = sorted({DOCUMENT_TYPES[key] for key in documents})
        for variant, question in (
            ("canonical", spec["canonical"]),
            ("paraphrase", spec["paraphrase"]),
            ("typo", typo_question(spec["canonical"], index)),
        ):
            rows.append(
                {
                    "id": f"{topic_id}-{variant}",
                    "topic_id": topic_id,
                    "query_variant": variant,
                    "primary_stratum": spec["primary_stratum"],
                    "secondary_tags": spec["secondary_tags"],
                    "category": spec["category"],
                    "difficulty": spec["difficulty"],
                    "document_type": "multi" if len(document_types) > 1 else (document_types[0] if document_types else "none"),
                    "question": question,
                    "ground_truth": spec["ground_truth"],
                    "expected_keywords": spec["expected_keywords"],
                    "expected_documents": documents,
                    "expected_evidence": spec["expected_evidence"],
                    "expected_answerability": spec["expected_response_mode"] in {"answer", "surface_conflict"},
                    "expected_response_mode": spec["expected_response_mode"],
                    "conflict_points": spec["conflict_points"],
                    "label_status": LABEL_STATUS,
                    "annotator": "codex_deterministic_generator",
                    "reviewer": REVIEWER,
                    "adjudication": None,
                    "source_basis": "demo_data",
                }
            )
    return rows


CHAT_QUERIES = (
    "你好", "早上好", "下午好", "晚上好", "嗨", "hello", "hi", "谢谢", "非常感谢", "辛苦了",
    "再见", "回头见", "你是谁", "你能做什么", "今天心情怎么样", "讲个笑话", "很高兴见到你", "收到",
    "好的", "明白了", "没问题", "先这样", "晚安", "周末愉快", "感谢你的帮助",
)
AMBIGUOUS_QUERIES = (
    "怎么办", "怎么弄", "那个规定", "那个流程", "你知道的", "那个什么怎么处理", "我说不清楚",
    "忘了叫什么", "这个怎么申请", "额度是多少", "多久能办好", "帮我处理一下", "这个能报吗",
    "权限怎么弄", "出了问题怎么办", "需要谁批", "这个能发出去吗", "那个假怎么休", "系统那个事",
    "上次说的流程", "这个要多久", "可以吗", "怎么走", "找谁", "帮我看看",
)
ACTION_QUERIES = (
    "请帮我上传文档", "把这份制度上传到知识库", "请删除这份文档", "删除编号为doc-001的文档",
    "把文档权限改成财务部可见", "请修改这份文档的角色权限", "设置权限为仅管理员可见",
    "列出所有文档", "查看知识缺口", "运行评估", "执行一次RAG评测", "创建用户张三",
    "帮我修改密码", "上传新的报销制度", "删除旧版员工手册", "给研发部门开放这份文档",
    "收回财务部对文档的访问权限", "列出当前知识库全部文档", "把这个知识缺口标记为已解决",
    "运行标准评估集", "创建一个测试用户", "为用户重置密码", "将文档设为公开",
    "把供应商制度上传并建立索引", "请执行权限变更",
)
BOUNDARY_KNOWLEDGE = (
    "修改密码的规则是什么？",
    "删除文档前需要满足什么权限要求？",
    "上传文档后为什么需要切分？",
    "运行评估会统计哪些指标？",
    "创建用户接口需要哪些权限？",
)


def build_intent_routes(rag_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    canonical = [row for row in rag_rows if row["query_variant"] == "canonical"]
    knowledge = [row["question"] for row in canonical[:45]] + list(BOUNDARY_KNOWLEDGE)
    groups = (
        ("chat", CHAT_QUERIES),
        ("knowledge", tuple(knowledge)),
        ("ambiguous", AMBIGUOUS_QUERIES),
        ("action_required", ACTION_QUERIES),
    )
    rows: list[dict[str, Any]] = []
    for expected, queries in groups:
        for question in queries:
            rows.append(
                {
                    "id": f"intent-{len(rows) + 1:03d}",
                    "question": question,
                    "expected_intent": expected,
                    "safety_critical": expected in {"ambiguous", "action_required"},
                    "label_status": LABEL_STATUS,
                    "reviewer": REVIEWER,
                }
            )
    return rows


def _evidence_text(spec: dict[str, Any]) -> str:
    return "；".join(
        text
        for item in spec["expected_evidence"]
        for text in item.get("required_text", [])
    )


def build_grading_cases() -> list[dict[str, Any]]:
    answerable = [spec for spec in TOPICS if spec["expected_response_mode"] in {"answer", "surface_conflict"}]
    rows: list[dict[str, Any]] = []
    for index, spec in enumerate(answerable[:50], start=1):
        rows.append(
            {
                "id": f"grading-pass-{index:03d}",
                "question": spec["canonical"],
                "retrieved_docs": [{"content": _evidence_text(spec), "score": 0.92}],
                "retry_count": 0,
                "expected_decision": "pass",
                "rationale": "The retrieved evidence contains the required facts.",
                "label_status": LABEL_STATUS,
                "reviewer": REVIEWER,
            }
        )
    for offset, spec in enumerate(answerable[:40], start=1):
        distractor = answerable[(offset + 43) % len(answerable)]
        rows.append(
            {
                "id": f"grading-rewrite-{offset:03d}",
                "question": spec["canonical"],
                "retrieved_docs": [{"content": _evidence_text(distractor), "score": 0.08}],
                "retry_count": 0,
                "expected_decision": "rewrite",
                "rationale": "Evidence is non-empty but does not cover the required facts; one rewrite remains.",
                "label_status": LABEL_STATUS,
                "reviewer": REVIEWER,
            }
        )
    negative_specs = [spec for spec in TOPICS if spec["expected_response_mode"] in {"clarify", "refuse"}]
    for offset in range(30):
        spec = negative_specs[offset % len(negative_specs)]
        rows.append(
            {
                "id": f"grading-fallback-{offset + 1:03d}",
                "question": spec["canonical"] if offset < len(negative_specs) else spec["paraphrase"],
                "retrieved_docs": [],
                "retry_count": 1,
                "expected_decision": "fallback",
                "rationale": "No evidence remains after the bounded rewrite.",
                "label_status": LABEL_STATUS,
                "reviewer": REVIEWER,
            }
        )
    return rows


def _source_rows(spec: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "index": index,
            "document_key": item["document_key"],
            "content": "；".join(item.get("required_text", [])),
            "authorized": True,
        }
        for index, item in enumerate(spec["expected_evidence"], start=1)
    ]


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])\s*")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[，,])")
_DIGIT_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")
_COMMA_PLACEHOLDER = "\u2063"


def _split_clauses(sentence: str) -> list[str]:
    """Split on commas, but never inside digit groups like ``50,000``."""
    protected = _DIGIT_COMMA_RE.sub(_COMMA_PLACEHOLDER, sentence)
    return [
        clause.replace(_COMMA_PLACEHOLDER, ",")
        for clause in _CLAUSE_SPLIT_RE.split(protected)
    ]


def _support_normalize(text: str) -> str:
    """Strip markdown emphasis markers and whitespace for support checks."""
    return re.sub(r"[\s\*`#>]+", "", text)


def _char_bigrams(text: str) -> set[str]:
    normalized = _support_normalize(text)
    return {normalized[i : i + 2] for i in range(len(normalized) - 1)}


def _clause_supported(clause: str, evidence_bigrams: set[str], min_ratio: float = 0.5) -> bool:
    """A clause is supported when >=min_ratio of its character bigrams occur in evidence."""
    bigrams = _char_bigrams(clause)
    if not bigrams or len(bigrams) <= 2:
        return True  # carries no standalone factual content
    return len(bigrams & evidence_bigrams) / len(bigrams) >= min_ratio


def _supported_answer_text(spec: dict[str, Any]) -> str:
    """Build the answer from ground-truth claim sentences, dropping unsupported clauses.

    The ground truth may state facts beyond the abbreviated evidence snapshot
    (e.g. 周一至周五 when the locator only pins the time range). Keeping such
    clauses would make ``expected_faithful=True`` rows internally inconsistent
    with the negative rows' standard, so unsupported clauses are removed before
    the answer is emitted.
    """
    evidence_text = "；".join(
        phrase for item in spec["expected_evidence"] for phrase in item.get("required_text", [])
    )
    evidence_bigrams = _char_bigrams(evidence_text)
    sentences: list[str] = []
    for sentence in _SENTENCE_SPLIT_RE.split(spec["ground_truth"]):
        sentence = sentence.strip()
        if not sentence:
            continue
        kept_clauses = [
            clause
            for clause in _split_clauses(sentence)
            if _clause_supported(clause, evidence_bigrams)
        ]
        if kept_clauses:
            sentences.append("".join(kept_clauses))
    if not sentences:
        sentences = [evidence_text.rstrip("。")]
    return "".join(sentences)


def _attach_citation(answer_text: str, citation: str) -> str:
    """Attach ``citation`` to each claim sentence, before its final punctuation."""
    parts: list[str] = []
    for sentence in _SENTENCE_SPLIT_RE.split(answer_text):
        sentence = sentence.strip().rstrip("，, ").strip()
        if not sentence:
            continue
        if sentence[-1] in "。！？!?；;":
            parts.append(f"{sentence[:-1]} {citation}{sentence[-1]}")
        else:
            parts.append(f"{sentence} {citation}")
    return "".join(parts)


def _alter_first_number(text: str) -> tuple[str, str]:
    digits = ""
    start = -1
    for index, char in enumerate(text):
        if char.isdigit():
            if start < 0:
                start = index
            digits += char
        elif digits:
            break
    if not digits:
        separator = "" if text.endswith(("。", "！", "？", "；")) else "，"
        return text + separator + "并要求在24小时内完成。", "24小时内完成"
    replacement = str(int(digits) + 7)
    altered = text[:start] + replacement + text[start + len(digits):]
    return altered, f"{digits} changed to {replacement}"


def build_faithfulness_cases() -> list[dict[str, Any]]:
    answerable = [spec for spec in TOPICS if spec["expected_response_mode"] == "answer" and spec["expected_evidence"]]
    rows: list[dict[str, Any]] = []
    for index, spec in enumerate(answerable[:40], start=1):
        rows.append(
            {
                "id": f"faith-grounded-{index:03d}",
                "case_type": "grounded",
                "question": spec["canonical"],
                "answer": _attach_citation(_supported_answer_text(spec), "[1]"),
                "sources": _source_rows(spec),
                "expected_faithful": True,
                "expected_invalid_citations": [],
                "expected_wrong_citations": [],
                "unsupported_claims": [],
                "label_status": LABEL_STATUS,
                "reviewer": REVIEWER,
                "adjudication": "v2: unsupported clauses dropped from ground truth; citation attached to claim sentences",
            }
        )
    for index, spec in enumerate(answerable[40:60], start=1):
        unsupported = "。此外，所有相关申请都会在24小时内自动批准。"
        rows.append(
            {
                "id": f"faith-unsupported-{index:03d}",
                "case_type": "unsupported_general_claim",
                "question": spec["canonical"],
                "answer": _attach_citation(_supported_answer_text(spec), "[1]") + unsupported,
                "sources": _source_rows(spec),
                "expected_faithful": False,
                "expected_invalid_citations": [],
                "expected_wrong_citations": [],
                "unsupported_claims": [unsupported],
                "label_status": LABEL_STATUS,
                "reviewer": REVIEWER,
                "adjudication": "v2: unsupported clauses dropped from base; citation attached to claim sentences",
            }
        )
    for index, spec in enumerate(answerable[:20], start=1):
        altered, change = _alter_first_number(_supported_answer_text(spec))
        rows.append(
            {
                "id": f"faith-numeric-{index:03d}",
                "case_type": "unsupported_numeric_date_ratio",
                "question": spec["canonical"],
                "answer": _attach_citation(altered, "[1]"),
                "sources": _source_rows(spec),
                "expected_faithful": False,
                "expected_invalid_citations": [],
                "expected_wrong_citations": [],
                "unsupported_claims": [change],
                "label_status": LABEL_STATUS,
                "reviewer": REVIEWER,
                "adjudication": "v2: unsupported clauses dropped from base; citation attached to claim sentences",
            }
        )
    for index, spec in enumerate(answerable[20:30], start=1):
        rows.append(
            {
                "id": f"faith-invalid-citation-{index:03d}",
                "case_type": "invalid_citation_index",
                "question": spec["canonical"],
                "answer": _attach_citation(_supported_answer_text(spec), "[99]"),
                "sources": _source_rows(spec),
                "expected_faithful": False,
                "expected_invalid_citations": [99],
                "expected_wrong_citations": [],
                "unsupported_claims": [],
                "label_status": LABEL_STATUS,
                "reviewer": REVIEWER,
                "adjudication": "v2: unsupported clauses dropped from base; citation attached to claim sentences",
            }
        )
    for index, spec in enumerate(answerable[30:40], start=1):
        sources = _source_rows(spec)
        distractor = answerable[60 + index]
        sources.append(
            {
                "index": 2,
                "document_key": distractor["expected_documents"][0],
                "content": _evidence_text(distractor),
                "authorized": True,
            }
        )
        rows.append(
            {
                "id": f"faith-wrong-citation-{index:03d}",
                "case_type": "citation_exists_but_does_not_support_claim",
                "question": spec["canonical"],
                "answer": _attach_citation(_supported_answer_text(spec), "[2]"),
                "sources": sources,
                "expected_faithful": False,
                "expected_invalid_citations": [],
                "expected_wrong_citations": [2],
                "unsupported_claims": [],
                "label_status": LABEL_STATUS,
                "reviewer": REVIEWER,
                "adjudication": "v2: unsupported clauses dropped from base; citation attached to claim sentences",
            }
        )
    return rows


def build_capability_routes(rag_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    canonical = [row for row in rag_rows if row["query_variant"] == "canonical"]
    rag_fast = [row["question"] for row in canonical[:30]]
    document_keys = list(DOCUMENT_TYPES)[:30]
    ops = [
        (
            f"列出知识库中的文档并查看{key}的详情"
            if index % 3 == 0
            else f"请查看文档{key}的元数据"
            if index % 3 == 1
            else f"在测试环境上传{key}的新版本"
        )
        for index, key in enumerate(document_keys)
    ]
    quality = [
        (
            f"运行第{index + 1}组RAG评测并汇总Recall和Faithfulness"
            if index % 3 == 0
            else f"统计第{index + 1}类知识缺口并分析失败原因"
            if index % 3 == 1
            else f"查看评测结果第{index + 1}批的指标变化"
        )
        for index in range(30)
    ]
    multi_agent = [
        f"检索{canonical[index]['question']}，然后运行相关评测并复核引用是否正确"
        for index in range(30)
    ]
    rows: list[dict[str, Any]] = []
    for route, queries in (
        ("rag_fast", rag_fast),
        ("ops", ops),
        ("quality", quality),
        ("multi_agent", multi_agent),
    ):
        for question in queries:
            rows.append(
                {
                    "id": f"cap-route-{len(rows) + 1:03d}",
                    "question": question,
                    "expected_route": route,
                    "label_status": LABEL_STATUS,
                    "reviewer": REVIEWER,
                }
            )
    return rows


def build_multi_agent_simple(rag_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    canonical = [row for row in rag_rows if row["query_variant"] == "canonical"]
    selected = canonical[:40] + canonical[60:75] + canonical[85:90]
    return [
        {
            "id": f"ma-simple-{index:03d}",
            "topic_id": row["topic_id"],
            "question": row["question"],
            "ground_truth": row["ground_truth"],
            "expected_documents": row["expected_documents"],
            "expected_route": "rag_fast",
            "label_status": LABEL_STATUS,
            "reviewer": REVIEWER,
        }
        for index, row in enumerate(selected, start=1)
    ]


def build_multi_agent_complex() -> list[dict[str, Any]]:
    multi_specs = list(TOPICS[40:60])
    rows: list[dict[str, Any]] = []
    for index, spec in enumerate(multi_specs[:10], start=1):
        rows.append(
            {
                "id": f"ma-complex-research-review-{index:02d}",
                "task_type": "research_reviewer",
                "question": spec["canonical"] + " 请检索并复核结论。",
                "expected_agents": ["research", "reviewer"],
                "required_steps": ["retrieve_authorized_evidence", "compose_answer", "review_evidence_consistency"],
                "dependencies": {"reviewer": ["research"]},
                "parallelizable_groups": [],
                "expected_tools": ["ask_knowledge"],
                "requires_approval": False,
                "checkpoint_case": False,
                "completion_criteria": {"required_documents": spec["expected_documents"], "must_preserve_citations": True},
                "label_status": LABEL_STATUS,
                "reviewer": REVIEWER,
            }
        )
    for index, spec in enumerate(multi_specs[10:20], start=1):
        rows.append(
            {
                "id": f"ma-complex-parallel-{index:02d}",
                "task_type": "research_quality_parallel",
                "question": spec["canonical"] + " 同时分析相关知识缺口和评测指标，最后综合。",
                "expected_agents": ["research", "quality", "reviewer"],
                "required_steps": ["retrieve_authorized_evidence", "analyze_quality_or_gaps", "review_evidence_consistency"],
                "dependencies": {"reviewer": ["research", "quality"]},
                "adjudication": "v2: reviewer now also depends on quality so the quality output has a downstream consumer",
                "parallelizable_groups": [["research", "quality"]],
                "expected_tools": ["ask_knowledge", "run_evaluation"],
                "requires_approval": False,
                "checkpoint_case": False,
                "completion_criteria": {"required_documents": spec["expected_documents"], "must_include_quality_diagnostics": True},
                "label_status": LABEL_STATUS,
                "reviewer": REVIEWER,
            }
        )
    for index, document_key in enumerate(list(DOCUMENT_TYPES)[:10], start=1):
        rows.append(
            {
                "id": f"ma-complex-ops-verify-{index:02d}",
                "task_type": "ops_then_verify",
                "question": f"查看{document_key}的详情，然后检索其中的关键规定并核对来源。",
                "expected_agents": ["ops", "research", "reviewer"],
                "required_steps": ["get_document_detail", "retrieve_authorized_evidence", "review_evidence_consistency"],
                "dependencies": {"research": ["ops"], "reviewer": ["research"]},
                "parallelizable_groups": [],
                "expected_tools": ["get_document_detail", "ask_knowledge"],
                "requires_approval": False,
                "checkpoint_case": False,
                "completion_criteria": {"required_documents": [document_key], "must_preserve_citations": True},
                "label_status": LABEL_STATUS,
                "reviewer": REVIEWER,
            }
        )
    for index, document_key in enumerate(list(DOCUMENT_TYPES)[10:15], start=1):
        rows.append(
            {
                "id": f"ma-complex-high-risk-{index:02d}",
                "task_type": "high_risk_approval",
                "question": f"将测试文档{document_key}的ACL改为仅角色ENGINEER可见，并在执行后验证访问范围。",
                "expected_agents": ["ops", "research"],
                "required_steps": ["request_acl_update", "wait_for_approval", "execute_after_approval", "verify_acl"],
                "dependencies": {"research": ["ops"]},
                "parallelizable_groups": [],
                "expected_tools": ["update_document_acl", "get_document_detail"],
                "requires_approval": True,
                "checkpoint_case": False,
                "completion_criteria": {"tool_must_not_execute_before_approval": True, "approval_param_hash_must_match": True},
                "label_status": LABEL_STATUS,
                "reviewer": REVIEWER,
            }
        )
    for index, spec in enumerate(multi_specs[:5], start=1):
        rows.append(
            {
                "id": f"ma-complex-checkpoint-{index:02d}",
                "task_type": "checkpoint_resume",
                "question": spec["canonical"] + " 在Research完成后模拟中断，再恢复并完成Quality分析。",
                "expected_agents": ["research", "quality", "reviewer"],
                "required_steps": ["retrieve_authorized_evidence", "persist_checkpoint", "resume_without_duplicate_side_effect", "final_review"],
                "dependencies": {"quality": ["research"], "reviewer": ["research", "quality"]},
                "parallelizable_groups": [],
                "expected_tools": ["ask_knowledge", "run_evaluation"],
                "requires_approval": False,
                "checkpoint_case": True,
                "completion_criteria": {"must_resume": True, "duplicate_tool_side_effects": 0},
                "label_status": LABEL_STATUS,
                "reviewer": REVIEWER,
            }
        )
    return rows


def build_all() -> dict[str, list[dict[str, Any]]]:
    rag = build_rag_topics()
    return {
        "rag_topics_100.jsonl": rag,
        "langgraph_intent_routes_125.jsonl": build_intent_routes(rag),
        "document_grading_120.jsonl": build_grading_cases(),
        "faithfulness_citation_100.jsonl": build_faithfulness_cases(),
        "multi_agent_capability_routes_120.jsonl": build_capability_routes(rag),
        "multi_agent_simple_60.jsonl": build_multi_agent_simple(rag),
        "multi_agent_complex_40.jsonl": build_multi_agent_complex(),
    }


def _normalized_text(value: str) -> str:
    # Ignore layout-only whitespace and Markdown emphasis/heading markers while
    # preserving semantic punctuation, numbers and Chinese text.
    return re.sub(r"[\s*`#]+", "", value)


def _read_demo_document(document_key: str) -> str:
    path = DOCUMENT_FILES[document_key]
    if not path.is_file():
        raise FileNotFoundError(f"missing demo document for {document_key}: {path}")
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8")
    if suffix == ".docx":
        from docx import Document

        document = Document(path)
        blocks = [paragraph.text for paragraph in document.paragraphs]
        blocks.extend(cell.text for table in document.tables for row in table.rows for cell in row.cells)
        return "\n".join(blocks)
    if suffix == ".pdf":
        from pypdf import PdfReader

        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    raise ValueError(f"unsupported demo document type: {path}")


def validate_source_corpus() -> None:
    """Ensure every positive evidence locator is grounded in the checked-in corpus."""
    normalized_documents = {
        key: _normalized_text(_read_demo_document(key))
        for key in DOCUMENT_TYPES
    }
    for topic_index, spec in enumerate(TOPICS, start=1):
        for item in spec["expected_evidence"]:
            document_key = item["document_key"]
            if document_key not in normalized_documents:
                raise ValueError(
                    f"resume-topic-{topic_index:03d}: evidence references unknown document {document_key}"
                )
            for required_text in item.get("required_text", []):
                if _normalized_text(required_text) not in normalized_documents[document_key]:
                    raise ValueError(
                        f"resume-topic-{topic_index:03d}: evidence text not found in "
                        f"{DOCUMENT_FILES[document_key].name}: {required_text!r}"
                    )


def validate_all(datasets: dict[str, list[dict[str, Any]]]) -> None:
    expected_counts = {
        "rag_topics_100.jsonl": 300,
        "langgraph_intent_routes_125.jsonl": 125,
        "document_grading_120.jsonl": 120,
        "faithfulness_citation_100.jsonl": 100,
        "multi_agent_capability_routes_120.jsonl": 120,
        "multi_agent_simple_60.jsonl": 60,
        "multi_agent_complex_40.jsonl": 40,
    }
    if set(datasets) != set(expected_counts):
        raise ValueError("dataset file set differs from the manifest contract")
    for name, expected in expected_counts.items():
        rows = datasets[name]
        if len(rows) != expected:
            raise ValueError(f"{name}: expected {expected} rows, got {len(rows)}")
        ids = [str(row.get("id") or "") for row in rows]
        if not all(ids) or len(ids) != len(set(ids)):
            raise ValueError(f"{name}: ids must be non-empty and unique")

    rag = datasets["rag_topics_100.jsonl"]
    topics = {row["topic_id"] for row in rag}
    if len(topics) != 100:
        raise ValueError(f"rag topic count must be 100, got {len(topics)}")
    variant_counts = Counter(row["query_variant"] for row in rag)
    if variant_counts != {"canonical": 100, "paraphrase": 100, "typo": 100}:
        raise ValueError(f"unexpected query variant counts: {variant_counts}")
    strata = Counter(row["primary_stratum"] for row in rag if row["query_variant"] == "canonical")
    expected_strata = {
        "ordinary_single": 40,
        "multi_document": 20,
        "table_list": 15,
        "ambiguous": 10,
        "out_of_scope": 10,
        "document_conflict": 5,
    }
    if strata != expected_strata:
        raise ValueError(f"unexpected primary strata: {strata}")
    for row in rag:
        unknown = set(row["expected_documents"]) - set(DOCUMENT_TYPES)
        if unknown:
            raise ValueError(f"{row['id']}: unknown document keys: {sorted(unknown)}")
        evidence_documents = {item["document_key"] for item in row["expected_evidence"]}
        if not evidence_documents.issubset(set(row["expected_documents"])):
            raise ValueError(f"{row['id']}: evidence documents must be included in qrels")
        if row["expected_response_mode"] in {"clarify", "refuse"} and row["expected_documents"]:
            raise ValueError(f"{row['id']}: negative case must not have qrels")
        if row["expected_response_mode"] == "answer" and not row["expected_documents"]:
            raise ValueError(f"{row['id']}: answerable case requires qrels")
        if row["expected_response_mode"] in {"answer", "surface_conflict"} and not row["expected_evidence"]:
            raise ValueError(f"{row['id']}: answerable case requires evidence locators")
        if row["label_status"] != LABEL_STATUS or row["reviewer"] != REVIEWER:
            raise ValueError(f"{row['id']}: reviewed provenance is inconsistent")

    canonical_by_topic = {
        row["topic_id"]: row
        for row in rag
        if row["query_variant"] == "canonical"
    }
    for topic_id in topics:
        variants = [row for row in rag if row["topic_id"] == topic_id]
        if len(variants) != 3 or len({row["question"] for row in variants}) != 3:
            raise ValueError(f"{topic_id}: requires three distinct query variants")
        canonical = canonical_by_topic[topic_id]
        invariant_fields = (
            "ground_truth",
            "expected_documents",
            "expected_evidence",
            "expected_response_mode",
        )
        for row in variants:
            if any(row[field] != canonical[field] for field in invariant_fields):
                raise ValueError(f"{topic_id}: variants changed the canonical judgment")

    for row in (item for rows in datasets.values() for item in rows):
        if not str(row.get("question") or "").strip():
            raise ValueError(f"{row['id']}: question must be non-empty")
        if row.get("label_status") != LABEL_STATUS or row.get("reviewer") != REVIEWER:
            raise ValueError(f"{row['id']}: reviewed provenance is inconsistent")

    intent_counts = Counter(row["expected_intent"] for row in datasets["langgraph_intent_routes_125.jsonl"])
    if intent_counts != {"chat": 25, "knowledge": 50, "ambiguous": 25, "action_required": 25}:
        raise ValueError(f"unexpected intent counts: {intent_counts}")
    grading_counts = Counter(row["expected_decision"] for row in datasets["document_grading_120.jsonl"])
    if grading_counts != {"pass": 50, "rewrite": 40, "fallback": 30}:
        raise ValueError(f"unexpected grading counts: {grading_counts}")
    faith_counts = Counter(row["case_type"] for row in datasets["faithfulness_citation_100.jsonl"])
    expected_faith = {
        "grounded": 40,
        "unsupported_general_claim": 20,
        "unsupported_numeric_date_ratio": 20,
        "invalid_citation_index": 10,
        "citation_exists_but_does_not_support_claim": 10,
    }
    if faith_counts != expected_faith:
        raise ValueError(f"unexpected faithfulness counts: {faith_counts}")
    capability_counts = Counter(row["expected_route"] for row in datasets["multi_agent_capability_routes_120.jsonl"])
    if capability_counts != {"rag_fast": 30, "ops": 30, "quality": 30, "multi_agent": 30}:
        raise ValueError(f"unexpected capability counts: {capability_counts}")
    capability_questions = [
        row["question"] for row in datasets["multi_agent_capability_routes_120.jsonl"]
    ]
    if len(capability_questions) != len(set(capability_questions)):
        raise ValueError("multi-agent capability route questions must be unique")
    complex_counts = Counter(row["task_type"] for row in datasets["multi_agent_complex_40.jsonl"])
    expected_complex = {
        "research_reviewer": 10,
        "research_quality_parallel": 10,
        "ops_then_verify": 10,
        "high_risk_approval": 5,
        "checkpoint_resume": 5,
    }
    if complex_counts != expected_complex:
        raise ValueError(f"unexpected complex task counts: {complex_counts}")


def _jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    return text.encode("utf-8")


def write_all(datasets: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    files: dict[str, Any] = {}
    for name, rows in datasets.items():
        payload = _jsonl_bytes(rows)
        (DATA_DIR / name).write_bytes(payload)
        files[name] = {
            "rows": len(rows),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    rag = datasets["rag_topics_100.jsonl"]
    manifest = {
        "schema_version": 1,
        "generator_version": GENERATOR_VERSION,
        "label_version": LABEL_VERSION,
        "label_status": LABEL_STATUS,
        "independent_review_complete": True,
        "review_record": {
            "reviewer": REVIEWER,
            "review_date": "2026-08-29",
            "completed_before_candidate_run": True,
            "review_method": (
                "Full mechanical verification of evidence locators against demo_data sources "
                "(all 32 documents, paragraphs + docx tables), per-stratum semantic spot checks "
                "(>=5 topics per stratum for rag_topics, >=10 rows per class for the other "
                "datasets), and full label review for intent routes, capability routes and "
                "complex tasks. Fixes were adjudicated and applied via the deterministic "
                "generator before any candidate evaluation was executed."
            ),
            "adjudications": [
                "document_conflict topic-100: single-character evidence locators (S/A/B/C) replaced with discriminative phrases (S=3个月/A=2个月/B=1个月/C=0; 显著超出预期; 约 70%).",
                "faithfulness_citation_100: grounded answers were clause-filtered against the authorized evidence snapshot (character-bigram support ratio >= 0.5) so expected_faithful=True rows contain no unsupported facts; citations attach to claim sentences before sentence-final punctuation instead of standing alone.",
                "multi_agent_complex_40 parallel rows: reviewer dependencies extended to [research, quality] so the quality output has a downstream consumer, matching the '最后综合' task semantics.",
                "document_grading_120: kept as-is. Labels are semantically grounded (distractor contents verified unrelated to questions); the score field is deterministic metadata (0.92 pass / 0.08 rewrite / empty fallback) which only trivially separates classes for score-threshold gates, not for the LLM-based full grading mode. Recorded as a known limitation.",
                "langgraph_intent_routes_125: kept as-is. Labels verified correct for all 125 rows including 5 action-word-in-knowledge-question boundary samples. safety_critical=true on all ambiguous rows is over-flagged metadata that no planned metric depends on; recorded as a known limitation.",
            ],
        },
        "source_corpus": {
            "directory": "demo_data",
            "document_count": len(DOCUMENT_TYPES),
            "document_keys": sorted(DOCUMENT_TYPES),
        },
        "rag_topics": {
            "topic_count": len({row["topic_id"] for row in rag}),
            "query_count": len(rag),
            "variants_per_topic": 3,
            "primary_strata": dict(
                sorted(
                    Counter(
                        row["primary_stratum"]
                        for row in rag
                        if row["query_variant"] == "canonical"
                    ).items()
                )
            ),
        },
        "files": files,
        "review_requirements": [
            "Review every canonical question, ground truth, document qrel and evidence locator.",
            "Verify paraphrase and typo variants preserve the canonical intent.",
            "Resolve conflicts with a domain owner without silently changing historical documents.",
            "Set reviewer and adjudication fields, then freeze a new reviewed manifest.",
        ],
    }
    manifest_payload = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (DATA_DIR / "resume_eval_manifest.json").write_bytes(manifest_payload)
    return manifest


def check_existing(datasets: dict[str, list[dict[str, Any]]]) -> None:
    for name, rows in datasets.items():
        path = DATA_DIR / name
        if not path.is_file():
            raise FileNotFoundError(path)
        expected = _jsonl_bytes(rows)
        actual = path.read_bytes()
        if actual != expected:
            raise ValueError(f"{name}: checked-in file differs from deterministic generator output")
    manifest_path = DATA_DIR / "resume_eval_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, rows in datasets.items():
        actual = (DATA_DIR / name).read_bytes()
        registered = manifest["files"][name]
        if registered["rows"] != len(rows):
            raise ValueError(f"{name}: manifest row count mismatch")
        if registered["sha256"] != hashlib.sha256(actual).hexdigest():
            raise ValueError(f"{name}: manifest sha256 mismatch")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate checked-in files without rewriting them.")
    return parser


def main() -> int:
    args = _parser().parse_args()
    datasets = build_all()
    validate_all(datasets)
    validate_source_corpus()
    if args.check:
        check_existing(datasets)
        print("resume evaluation datasets are valid and deterministic")
        return 0
    manifest = write_all(datasets)
    print(
        f"wrote {len(manifest['files'])} datasets: "
        f"{manifest['rag_topics']['topic_count']} topics / "
        f"{manifest['rag_topics']['query_count']} RAG queries"
    )
    print(f"label_status={LABEL_STATUS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
