#!/usr/bin/env python3
"""Generate reproducible TXT, DOCX and PDF documents for heterogeneous RAG evaluation.

The generated files are source fixtures, not screenshots or renamed text files.
DOCX files use native heading/list/table structures; PDFs use embedded Chinese
fonts, page headers/footers, paragraphs, lists and tables so the layout-aware
parser is exercised by realistic inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "demo_data"

type SectionBody = tuple[str, object]


@dataclass(frozen=True, slots=True)
class Fixture:
    filename: str
    title: str
    sections: tuple[tuple[str, tuple[SectionBody, ...]], ...]


TXT_FIXTURES: tuple[Fixture, ...] = (
    Fixture(
        "office_access_safety.txt",
        "办公区域门禁与访客安全须知",
        (
            (
                "工作日门禁",
                (("p", "员工工作日 07:30 至 22:30 可刷工牌进入办公区；22:30 后进入需要值班经理在工单中批准。"),),
            ),
            (
                "访客接待",
                (("p", "访客必须至少提前 2 小时登记，由接待员工全程陪同。临时访客证须在当日 20:00 前归还前台。"),),
            ),
            (
                "异常处理",
                (
                    (
                        "p",
                        "发现尾随进入应立即制止，并在 10 分钟内拨打安全热线 6000；"
                        "工牌遗失后应先在企业服务台冻结，再申请补卡。",
                    ),
                ),
            ),
        ),
    ),
    Fixture(
        "payroll_benefits_faq.txt",
        "薪酬发放与福利常见问题",
        (
            (
                "发薪安排",
                (
                    (
                        "p",
                        "工资在每月 8 日发放；遇法定节假日提前到最近一个工作日。"
                        "工资单通常在发薪前 1 个工作日开放查询。",
                    ),
                ),
            ),
            (
                "补充医疗",
                (
                    (
                        "p",
                        "补充医疗门诊报销年度上限为 5,000 元，员工先在福利平台上传发票与费用明细，"
                        "材料齐全后 7 个工作日内完成审核。",
                    ),
                ),
            ),
            (
                "咨询渠道",
                (
                    (
                        "p",
                        "薪资金额问题提交 HR-SALARY 工单，福利理赔问题提交 HR-BENEFIT 工单；不要在公共群聊发送工资单。",
                    ),
                ),
            ),
        ),
    ),
    Fixture(
        "data_backup_contacts.txt",
        "业务数据备份联系人清单",
        (
            (
                "联系人",
                (
                    (
                        "p",
                        "订单库主联系人为李明，值班分机 7101；客户中心主联系人为周琪，值班分机 7202；"
                        "数据仓库主联系人为陈涛，值班分机 7303。",
                    ),
                ),
            ),
            ("升级规则", (("p", "备份失败 15 分钟未恢复时升级到平台值班经理；连续两次失败时同时通知信息安全值班。"),)),
            ("演练", (("p", "每季度最后一个周三执行恢复抽检，抽检记录保留 12 个月。"),)),
        ),
    ),
    Fixture(
        "cafeteria_shuttle_guide.txt",
        "园区餐厅与班车指南",
        (
            (
                "餐厅",
                (
                    (
                        "p",
                        "早餐供应时间为 07:30-09:00，午餐为 11:30-13:30。加班餐券在 19:30 后生效，每人每天限用 1 张。",
                    ),
                ),
            ),
            (
                "班车",
                (("p", "晚间班车工作日 20:30 和 22:00 各一班，从 A 座南门发车；乘车需在发车前 30 分钟完成预约。"),),
            ),
            ("取消", (("p", "预约后无法乘车，应最晚在发车前 20 分钟取消；连续 3 次爽约将暂停预约权限 7 天。"),)),
        ),
    ),
    Fixture(
        "legal_contract_intake.txt",
        "合同法务初审提交说明",
        (
            (
                "材料",
                (
                    (
                        "p",
                        "初审必须提交可编辑合同正文、交易背景、对方主体信息和金额说明。使用对方模板时还需附风险差异说明。",
                    ),
                ),
            ),
            (
                "时限",
                (
                    (
                        "p",
                        "标准合同初审 SLA 为 3 个工作日，非标准合同为 5 个工作日；"
                        "金额超过 100 万元的合同额外增加 2 个工作日。",
                    ),
                ),
            ),
            ("加急", (("p", "加急申请必须由部门负责人批准，并说明延误造成的业务影响。口头通知不视为有效加急。"),)),
        ),
    ),
)


DOCX_FIXTURES: tuple[Fixture, ...] = (
    Fixture(
        "project_delivery_playbook.docx",
        "项目交付管理手册",
        (
            (
                "1. 里程碑评审",
                (
                    ("p", "立项、方案冻结、上线准备和验收是四个强制里程碑。"),
                    (
                        "list",
                        (
                            "里程碑材料提前 2 个工作日发送",
                            "产品、研发、测试和运维必须参加",
                            "未关闭的高风险项由项目发起人书面接受",
                        ),
                    ),
                ),
            ),
            (
                "2. 状态分级",
                (
                    (
                        "table",
                        (
                            ("状态", "触发条件", "升级时限"),
                            ("黄色", "关键路径预计延期 3 天", "1 个工作日内"),
                            ("红色", "预计延期 5 天或预算超 10%", "4 小时内"),
                        ),
                    ),
                ),
            ),
            ("3. 验收", (("p", "验收单必须包含交付范围、遗留项、责任人和关闭日期；客户签字后项目才能转入质保期。"),)),
        ),
    ),
    Fixture(
        "performance_review_policy.docx",
        "绩效评审与申诉办法",
        (
            ("1. 评审周期", (("p", "绩效评审每半年一次，上半年评审在 7 月完成，下半年评审在次年 1 月完成。"),)),
            (
                "2. 评分校准",
                (
                    (
                        "table",
                        (
                            ("等级", "含义", "参考比例"),
                            ("A", "显著超出预期", "不超过 15%"),
                            ("B", "达到或部分超出预期", "约 70%"),
                            ("C", "未达到关键目标", "不设强制比例"),
                        ),
                    ),
                ),
            ),
            (
                "3. 申诉流程",
                (
                    (
                        "list",
                        (
                            "收到结果后 5 个工作日内提交申诉",
                            "直属负责人 3 个工作日内书面答复",
                            "仍有异议时由 HRBP 与隔级负责人在 5 个工作日内复核",
                        ),
                    ),
                ),
            ),
        ),
    ),
    Fixture(
        "crm_sales_process.docx",
        "CRM 商机与折扣审批流程",
        (
            ("1. 商机建档", (("p", "预计金额超过 5 万元的机会必须在首次客户会议后 24 小时内录入 CRM。"),)),
            (
                "2. 折扣权限",
                (
                    (
                        "table",
                        (
                            ("折扣", "审批人"),
                            ("不高于 10%", "销售经理"),
                            ("10%-20%", "销售总监与财务 BP"),
                            ("超过 20%", "销售副总裁与 CFO"),
                        ),
                    ),
                ),
            ),
            ("3. 赢单关闭", (("list", ("上传已签合同", "填写合同金额与服务期限", "关联回款计划", "通知交付负责人")),)),
        ),
    ),
    Fixture(
        "asset_inventory_policy.docx",
        "IT 资产盘点与报废规范",
        (
            ("1. 盘点频率", (("p", "笔记本电脑每半年盘点一次，服务器和网络设备每季度盘点一次。"),)),
            (
                "2. 资产异常",
                (
                    (
                        "table",
                        (
                            ("异常", "处理时限", "责任人"),
                            ("标签脱落", "2 个工作日", "资产管理员"),
                            ("设备遗失", "30 分钟内", "使用人和信息安全"),
                            ("账实不符", "5 个工作日", "部门资产接口人"),
                        ),
                    ),
                ),
            ),
            (
                "3. 报废",
                (("p", "报废前必须完成数据擦除并取得擦除报告；财务确认净值后，资产管理员才能移交合规回收商。"),),
            ),
        ),
    ),
    Fixture(
        "training_certification_guide.docx",
        "岗位培训与认证指南",
        (
            (
                "1. 必修课",
                (
                    (
                        "table",
                        (
                            ("人群", "课程", "完成期限"),
                            ("全员", "信息安全与行为准则", "入职后 10 个自然日"),
                            ("研发", "安全编码", "入职后 30 个自然日"),
                            ("管理者", "反骚扰与绩效反馈", "任命后 20 个自然日"),
                        ),
                    ),
                ),
            ),
            (
                "2. 补考",
                (("p", "首次考试低于 80 分需在 7 个自然日内补考；第二次仍未通过时，直属负责人必须制定学习计划。"),),
            ),
            ("3. 证书", (("list", ("外部证书上传学习平台", "证书到期前 30 天提醒", "续证费用由成本中心负责人审批")),)),
        ),
    ),
    Fixture(
        "business_continuity_plan.docx",
        "业务连续性与应急办公计划",
        (
            (
                "1. 启动条件",
                (
                    (
                        "p",
                        "主要办公场所预计不可用超过 4 小时，或关键业务人员到岗率低于 60% 时，"
                        "由应急总指挥启动连续性计划。",
                    ),
                ),
            ),
            (
                "2. 恢复目标",
                (
                    (
                        "table",
                        (
                            ("业务", "RTO", "RPO"),
                            ("客户服务", "2 小时", "15 分钟"),
                            ("订单处理", "4 小时", "30 分钟"),
                            ("内部协同", "8 小时", "4 小时"),
                        ),
                    ),
                ),
            ),
            (
                "3. 通知顺序",
                (("list", ("先通知应急工作组", "15 分钟内通知受影响员工", "30 分钟内向客户经理发布统一口径")),),
            ),
        ),
    ),
)


PDF_FIXTURES: tuple[Fixture, ...] = (
    Fixture(
        "cloud_resource_quota.pdf",
        "云资源配额与扩容规范",
        (
            (
                "1. 默认配额",
                (
                    (
                        "table",
                        (
                            ("环境", "CPU", "内存", "存储"),
                            ("开发", "32 核", "128 GB", "2 TB"),
                            ("测试", "64 核", "256 GB", "5 TB"),
                            ("生产", "按容量评审", "按容量评审", "10 TB 起"),
                        ),
                    ),
                ),
            ),
            (
                "2. 扩容审批",
                (
                    (
                        "p",
                        "开发和测试环境扩容不超过 25% 由平台负责人审批；"
                        "超过 25% 或任何生产扩容需成本中心负责人和 SRE 联合审批。",
                    ),
                ),
            ),
            ("3. 生效时间", (("p", "标准扩容在批准后 2 个工作日内生效，紧急生产扩容目标为 2 小时。"),)),
        ),
    ),
    Fixture(
        "database_backup_standard.pdf",
        "数据库备份与恢复标准",
        (
            (
                "1. 备份频率",
                (
                    (
                        "table",
                        (
                            ("级别", "全量备份", "增量或日志", "保留期"),
                            ("核心", "每日 01:00", "每 15 分钟", "90 天"),
                            ("重要", "每周日", "每 1 小时", "30 天"),
                            ("一般", "每周日", "每日", "14 天"),
                        ),
                    ),
                ),
            ),
            (
                "2. 恢复验证",
                (("p", "核心数据库每月执行一次恢复演练，重要数据库每季度一次；恢复结果必须由系统负责人和 DBA 双签。"),),
            ),
            ("3. 加密", (("p", "备份文件使用 AES-256 加密，密钥不得与备份文件存放在同一账号。"),)),
        ),
    ),
    Fixture(
        "privacy_request_sop.pdf",
        "个人信息权利请求处理 SOP",
        (
            (
                "1. 身份核验",
                (("p", "受理访问、更正或删除请求前，客服需完成双因素身份核验；无法核验时不得披露任何个人数据。"),),
            ),
            (
                "2. 处理时限",
                (
                    (
                        "table",
                        (
                            ("请求类型", "首次响应", "完成目标"),
                            ("访问", "2 个工作日", "15 个自然日"),
                            ("更正", "2 个工作日", "10 个自然日"),
                            ("删除", "1 个工作日", "7 个自然日"),
                        ),
                    ),
                ),
            ),
            ("3. 例外升级", (("p", "涉及诉讼保全、监管调查或财务留存义务时暂停删除，并在 4 小时内升级隐私官。"),)),
        ),
    ),
    Fixture(
        "vendor_security_assessment.pdf",
        "供应商安全评估准入标准",
        (
            (
                "1. 风险分级",
                (
                    (
                        "table",
                        (
                            ("等级", "场景", "复评周期"),
                            ("高风险", "处理客户数据或接入生产网络", "每 12 个月"),
                            ("中风险", "处理内部数据", "每 24 个月"),
                            ("低风险", "不接触公司数据", "每 36 个月"),
                        ),
                    ),
                ),
            ),
            (
                "2. 高风险材料",
                (
                    (
                        "list",
                        (
                            "最近一期渗透测试报告",
                            "ISO 27001 或等效控制说明",
                            "数据流图与分包商清单",
                            "安全事件通知联系人",
                        ),
                    ),
                ),
            ),
            ("3. 阻断项", (("p", "存在未修复的严重漏洞，或拒绝在 24 小时内通知重大安全事件，均不得准入。"),)),
        ),
    ),
    Fixture(
        "api_gateway_operations.pdf",
        "API 网关运行维护手册",
        (
            (
                "1. 限流基线",
                (
                    (
                        "table",
                        (
                            ("接口级别", "默认 QPS", "突发倍数"),
                            ("公开查询", "500", "2 倍持续 30 秒"),
                            ("登录认证", "100", "1.5 倍持续 10 秒"),
                            ("内部管理", "50", "不允许突发"),
                        ),
                    ),
                ),
            ),
            ("2. 熔断", (("p", "5 分钟窗口内错误率超过 30% 且请求数不少于 200 时触发熔断，半开探测间隔为 60 秒。"),)),
            ("3. 变更", (("p", "生产路由变更需双人复核，并保留旧配置至少 7 天。"),)),
        ),
    ),
    Fixture(
        "quality_release_checklist.pdf",
        "软件质量发布检查单",
        (
            (
                "1. 准入指标",
                (
                    (
                        "table",
                        (
                            ("指标", "最低要求"),
                            ("单元测试覆盖率", "80%"),
                            ("关键接口成功率", "99.9%"),
                            ("严重漏洞", "0 个"),
                            ("P0/P1 缺陷", "0 个"),
                        ),
                    ),
                ),
            ),
            (
                "2. 灰度观察",
                (("p", "每个灰度阶段至少观察 30 分钟；错误率相对基线增加 1 个百分点或 P95 延迟增加 20% 时立即回滚。"),),
            ),
            ("3. 签字", (("list", ("研发负责人确认变更范围", "测试负责人确认质量门禁", "运维负责人确认监控与回滚")),)),
        ),
    ),
    Fixture(
        "customer_onboarding_sop.pdf",
        "企业客户开通与交付 SOP",
        (
            (
                "1. 开通前",
                (("list", ("确认合同已生效", "完成客户管理员实名认证", "收集域名与网络白名单", "确认数据迁移范围")),),
            ),
            (
                "2. 时限",
                (
                    (
                        "table",
                        (
                            ("版本", "环境开通", "首次培训"),
                            ("标准版", "2 个工作日", "开通后 5 个工作日内"),
                            ("企业版", "5 个工作日", "开通后 3 个工作日内"),
                        ),
                    ),
                ),
            ),
            ("3. 验收", (("p", "客户连续 3 个工作日无阻断问题，且管理员完成验收清单后，项目转入 30 天护航期。"),)),
        ),
    ),
)


def _plain_text(fixture: Fixture) -> str:
    blocks = [fixture.title]
    for heading, bodies in fixture.sections:
        blocks.append(heading)
        for kind, payload in bodies:
            if kind == "p":
                blocks.append(str(payload))
            elif kind == "list":
                blocks.extend(f"- {item}" for item in payload)  # type: ignore[union-attr]
            elif kind == "table":
                blocks.extend(" | ".join(row) for row in payload)  # type: ignore[union-attr]
    return "\n\n".join(blocks) + "\n"


def _generate_txt(fixture: Fixture) -> None:
    (DEMO_DIR / fixture.filename).write_text(_plain_text(fixture), encoding="utf-8")


def _configure_docx_styles(document: object) -> None:
    from docx.enum.style import WD_STYLE_TYPE
    from docx.shared import Inches, Pt, RGBColor

    section = document.sections[0]  # type: ignore[attr-defined]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = section.bottom_margin = Inches(1)
    section.left_margin = section.right_margin = Inches(1)
    styles = document.styles  # type: ignore[attr-defined]
    normal = styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25
    for name, size, before, after in (
        ("Title", 22, 0, 12),
        ("Heading 1", 16, 18, 10),
        ("Heading 2", 13, 14, 7),
    ):
        style = styles[name]
        style.font.name = "Microsoft YaHei"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor(0x2E, 0x74, 0xB5)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
    if "Fixture Caption" not in styles:
        caption = styles.add_style("Fixture Caption", WD_STYLE_TYPE.PARAGRAPH)
        caption.font.name = "Microsoft YaHei"
        caption.font.size = Pt(9)
        caption.font.color.rgb = RGBColor(0x66, 0x66, 0x66)


def _set_cell_text(cell: object, value: str, *, bold: bool = False) -> None:
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt

    paragraph = cell.paragraphs[0]  # type: ignore[attr-defined]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(value)
    run.bold = bold
    run.font.name = "Microsoft YaHei"
    run.font.size = Pt(9.5)


def _generate_docx(fixture: Fixture) -> None:
    from docx import Document
    from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
    from docx.enum.text import WD_BREAK
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt

    document = Document()
    _configure_docx_styles(document)
    document.add_paragraph(fixture.title, style="Title")
    document.add_paragraph("内部知识库评测样本文档", style="Fixture Caption")
    for heading, bodies in fixture.sections:
        document.add_heading(heading, level=1)
        for kind, payload in bodies:
            if kind == "p":
                document.add_paragraph(str(payload))
            elif kind == "list":
                for item in payload:  # type: ignore[union-attr]
                    document.add_paragraph(str(item), style="List Bullet")
            elif kind == "table":
                rows = payload  # type: ignore[assignment]
                table = document.add_table(rows=len(rows), cols=len(rows[0]))
                table.autofit = False
                table.style = "Table Grid"
                widths = [Inches(6.5 / len(rows[0]))] * len(rows[0])
                for row_index, values in enumerate(rows):
                    for column_index, value in enumerate(values):
                        cell = table.cell(row_index, column_index)
                        cell.width = widths[column_index]
                        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                        cell.text = ""
                        _set_cell_text(cell, str(value), bold=row_index == 0)
                        if row_index == 0:
                            shading = OxmlElement("w:shd")
                            shading.set(qn("w:fill"), "E8EEF5")
                            cell._tc.get_or_add_tcPr().append(shading)
                table_element = table._tbl
                width = OxmlElement("w:tblW")
                width.set(qn("w:w"), "9360")
                width.set(qn("w:type"), "dxa")
                table_element.tblPr.append(width)
        document.add_paragraph()
    footer = document.sections[0].footer.paragraphs[0]
    footer.add_run("星汉科技 · 内部资料")
    footer.runs[0].font.name = "Microsoft YaHei"
    footer.runs[0].font.size = Pt(8)
    # Keep the final paragraph from being mistaken for an empty generated page.
    document.paragraphs[-1].add_run().add_break(WD_BREAK.LINE)
    document.save(DEMO_DIR / fixture.filename)


def _generate_pdf(fixture: Fixture) -> None:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (
        ListFlowable,
        ListItem,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    font_path = Path(r"C:\Windows\Fonts\msyh.ttc")
    bold_path = Path(r"C:\Windows\Fonts\msyhbd.ttc")
    pdfmetrics.registerFont(TTFont("MicrosoftYaHei", str(font_path)))
    pdfmetrics.registerFont(TTFont("MicrosoftYaHeiBold", str(bold_path)))
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "FixtureTitle",
        parent=styles["Title"],
        fontName="MicrosoftYaHeiBold",
        fontSize=20,
        leading=28,
        textColor=colors.HexColor("#1F4D78"),
        alignment=TA_CENTER,
        spaceAfter=16,
    )
    heading_style = ParagraphStyle(
        "FixtureHeading",
        parent=styles["Heading1"],
        fontName="MicrosoftYaHeiBold",
        fontSize=14,
        leading=20,
        textColor=colors.HexColor("#2E74B5"),
        spaceBefore=14,
        spaceAfter=8,
    )
    body_style = ParagraphStyle(
        "FixtureBody",
        parent=styles["BodyText"],
        fontName="MicrosoftYaHei",
        fontSize=10.5,
        leading=17,
        spaceAfter=7,
    )

    def header_footer(canvas: object, document: object) -> None:
        canvas.saveState()  # type: ignore[attr-defined]
        canvas.setFont("MicrosoftYaHei", 8)  # type: ignore[attr-defined]
        canvas.setFillColor(colors.HexColor("#666666"))  # type: ignore[attr-defined]
        canvas.drawString(inch, letter[1] - 0.55 * inch, "星汉科技内部知识库")  # type: ignore[attr-defined]
        canvas.drawRightString(letter[0] - inch, 0.55 * inch, f"第 {document.page} 页")  # type: ignore[attr-defined]
        canvas.restoreState()  # type: ignore[attr-defined]

    story: list[object] = [Paragraph(fixture.title, title_style)]
    for heading, bodies in fixture.sections:
        story.append(Paragraph(heading, heading_style))
        for kind, payload in bodies:
            if kind == "p":
                story.append(Paragraph(str(payload), body_style))
            elif kind == "list":
                items = [ListItem(Paragraph(str(item), body_style)) for item in payload]  # type: ignore[union-attr]
                story.append(ListFlowable(items, bulletType="bullet", leftIndent=22))
            elif kind == "table":
                rows = [[Paragraph(str(value), body_style) for value in row] for row in payload]  # type: ignore[union-attr]
                table = Table(rows, colWidths=[6.45 * inch / len(rows[0])] * len(rows[0]), repeatRows=1)
                table.setStyle(
                    TableStyle(
                        [
                            ("FONTNAME", (0, 0), (-1, -1), "MicrosoftYaHei"),
                            ("FONTNAME", (0, 0), (-1, 0), "MicrosoftYaHeiBold"),
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF5")),
                            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#AAB7C4")),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                            ("LEFTPADDING", (0, 0), (-1, -1), 7),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                            ("TOPPADDING", (0, 0), (-1, -1), 6),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                        ]
                    )
                )
                story.extend((table, Spacer(1, 8)))
    document = SimpleDocTemplate(
        str(DEMO_DIR / fixture.filename),
        pagesize=letter,
        leftMargin=inch,
        rightMargin=inch,
        topMargin=0.85 * inch,
        bottomMargin=0.85 * inch,
        title=fixture.title,
        author="Enterprise Knowledge Copilot",
    )
    document.build(story, onFirstPage=header_footer, onLaterPages=header_footer)


def main() -> int:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    for fixture in TXT_FIXTURES:
        _generate_txt(fixture)
    for fixture in DOCX_FIXTURES:
        _generate_docx(fixture)
    for fixture in PDF_FIXTURES:
        _generate_pdf(fixture)
    print(
        f"generated {len(TXT_FIXTURES)} TXT, {len(DOCX_FIXTURES)} DOCX and "
        f"{len(PDF_FIXTURES)} PDF fixtures in {DEMO_DIR}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
