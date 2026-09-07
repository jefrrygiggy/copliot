#!/usr/bin/env python3
"""Idempotently seed a complete, interview-ready demonstration workspace.

The seed intentionally exercises authorization boundaries: public documents,
department-scoped documents and role-scoped documents are all present. By
default source files are uploaded to MinIO and chunks are embedded/indexed in
Milvus. Use ``--database-only`` only for UI/API development without the model
and storage services; those documents remain PROCESSING rather than pretending
that a dense index exists.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import mimetypes
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import bcrypt
from sqlalchemy import delete, select
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from copilot.application.document.chunker import build_chunk_specs
from copilot.application.document.parsers import extract_document
from copilot.domain.knowledge_gap.entities import calculate_priority_score, normalize_question
from copilot.infrastructure.database.models.audit_log import AuditLogModel
from copilot.infrastructure.database.models.chat import ChatMessageModel, ChatSessionModel
from copilot.infrastructure.database.models.department import DepartmentModel
from copilot.infrastructure.database.models.document import (
    DocumentACLModel,
    DocumentChunkModel,
    DocumentModel,
)
from copilot.infrastructure.database.models.evaluation import (
    EvaluationDatasetModel,
    EvaluationRecordModel,
)
from copilot.infrastructure.database.models.knowledge_gap import KnowledgeGapModel
from copilot.infrastructure.database.models.permission import PermissionModel
from copilot.infrastructure.database.models.role import RoleModel
from copilot.infrastructure.database.models.user import UserModel

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "demo_data"
GOLDEN_DATASET = ROOT / "tests" / "evaluation" / "datasets" / "golden_dataset.jsonl"
TENANT_ID = "default"
DEFAULT_PASSWORD = "Demo@2026!"


def demo_id(kind: str, key: str) -> str:
    """Return a stable UUID so repeated runs update instead of duplicate."""
    return str(uuid5(NAMESPACE_URL, f"enterprise-copilot-demo:{kind}:{key}"))


@dataclass(frozen=True, slots=True)
class DemoUser:
    username: str
    email: str
    department: str
    roles: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DemoDocument:
    key: str
    title: str
    source_path: Path
    filename: str
    department_acl: str | None = None
    role_acl: str | None = None


DEPARTMENTS: dict[str, tuple[str, str]] = {
    "engineering": ("研发中台", "AI、平台、前端与质量工程团队"),
    "knowledge": ("知识运营部", "负责企业知识入库、质量治理与内容补齐"),
    "finance": ("财务部", "财务核算、预算、采购与资金管理"),
    "hr": ("人力资源部", "招聘、培训、绩效与员工关系"),
}

PERMISSIONS: dict[str, str] = {
    "document:read": "读取文档",
    "document:write": "上传与维护文档",
    "document:admin": "管理文档 ACL",
    "chat:use": "使用知识问答",
    "rag:query": "执行 RAG 查询",
    "gap:read": "查看知识缺口",
    "gap:write": "处理知识缺口",
    "evaluation:read": "查看评测",
    "evaluation:run": "执行评测",
    "tool:execute": "执行 MCP 工具",
    "observability:read": "查看全局链路",
}

ROLES: dict[str, tuple[str, tuple[str, ...]]] = {
    "ADMIN": ("系统管理员", tuple(PERMISSIONS)),
    "ENGINEER": (
        "研发工程师",
        (
            "document:read",
            "document:write",
            "chat:use",
            "rag:query",
            "evaluation:read",
            "tool:execute",
            "observability:read",
        ),
    ),
    "KNOWLEDGE_MANAGER": (
        "知识运营",
        (
            "document:read",
            "document:write",
            "chat:use",
            "gap:read",
            "gap:write",
            "evaluation:read",
            "evaluation:run",
        ),
    ),
    "FINANCE": (
        "财务专员",
        ("document:read", "chat:use"),
    ),
    "HR": (
        "HR 专员",
        ("document:read", "document:write", "chat:use"),
    ),
}

ROLE_DESCRIPTIONS: dict[str, str] = {
    "ADMIN": "管理用户、角色与全平台能力，负责系统级配置。",
    "ENGINEER": "调试 RAG、MCP 与链路指标，负责平台研发和运行保障。",
    "KNOWLEDGE_MANAGER": "维护知识文档、处理内容待办并持续评测回答质量。",
    "FINANCE": "使用财务范围内的知识问答并查看被授权的业务文档。",
    "HR": "使用人力资源知识、查看并维护本部门授权文档。",
}

USERS: tuple[DemoUser, ...] = (
    DemoUser("admin_demo", "admin.demo@example.com", "engineering", ("ADMIN",)),
    DemoUser(
        "engineer_demo",
        "engineer.demo@example.com",
        "engineering",
        ("ENGINEER",),
    ),
    DemoUser(
        "knowledge_demo",
        "knowledge.demo@example.com",
        "knowledge",
        ("KNOWLEDGE_MANAGER",),
    ),
    DemoUser("finance_demo", "finance.demo@example.com", "finance", ("FINANCE",)),
)

DOCUMENTS: tuple[DemoDocument, ...] = (
    DemoDocument(
        "company_handbook",
        "星汉科技员工手册",
        DEMO_DIR / "company_handbook.txt",
        "company_handbook.txt",
    ),
    DemoDocument(
        "expense_travel_policy",
        "费用报销与差旅管理制度",
        DEMO_DIR / "expense_travel_policy.md",
        "expense_travel_policy.md",
    ),
    DemoDocument(
        "leave_attendance_policy",
        "考勤、休假与加班管理办法",
        DEMO_DIR / "leave_attendance_policy.md",
        "leave_attendance_policy.md",
    ),
    DemoDocument(
        "it_service_catalog",
        "IT 服务目录与账号管理规范",
        DEMO_DIR / "it_service_catalog.md",
        "it_service_catalog.md",
    ),
    DemoDocument(
        "information_security_policy",
        "信息安全与数据分级规范",
        DEMO_DIR / "information_security_policy.md",
        "information_security_policy.md",
    ),
    DemoDocument(
        "procurement_vendor_policy",
        "采购与供应商管理流程",
        DEMO_DIR / "procurement_vendor_policy.md",
        "procurement_vendor_policy.md",
    ),
    DemoDocument(
        "remote_work_meeting_policy",
        "远程办公与会议协作规范",
        DEMO_DIR / "remote_work_meeting_policy.md",
        "remote_work_meeting_policy.md",
    ),
    DemoDocument(
        "customer_support_sla",
        "客户支持与升级 SLA",
        DEMO_DIR / "customer_support_sla.md",
        "customer_support_sla.md",
    ),
    DemoDocument(
        "onboarding_guide",
        "技术团队新员工入职指南",
        DEMO_DIR / "onboarding.md",
        "onboarding_guide.md",
        department_acl="engineering",
    ),
    DemoDocument(
        "rag_tech_guide",
        "企业 RAG 技术指南",
        DEMO_DIR / "rag_tech_guide.md",
        "rag_tech_guide.md",
        role_acl="ENGINEER",
    ),
    DemoDocument(
        "finance_budget_2026",
        "2026 年财务预算与采购审批办法",
        DEMO_DIR / "finance_budget_2026.md",
        "finance_budget_2026.md",
        department_acl="finance",
    ),
    DemoDocument(
        "incident_response",
        "生产事故响应手册",
        DEMO_DIR / "incident_response.md",
        "incident_response.md",
        role_acl="ENGINEER",
    ),
    DemoDocument(
        "engineering_release_policy",
        "生产发布与变更管理规范",
        DEMO_DIR / "engineering_release_policy.md",
        "engineering_release_policy.md",
        role_acl="ENGINEER",
    ),
    DemoDocument(
        "knowledge_governance_playbook",
        "企业知识运营手册",
        DEMO_DIR / "knowledge_governance_playbook.md",
        "knowledge_governance_playbook.md",
        role_acl="KNOWLEDGE_MANAGER",
    ),
    DemoDocument(
        "office_access_safety",
        "办公区域门禁与访客安全须知",
        DEMO_DIR / "office_access_safety.txt",
        "office_access_safety.txt",
    ),
    DemoDocument(
        "payroll_benefits_faq",
        "薪酬发放与福利常见问题",
        DEMO_DIR / "payroll_benefits_faq.txt",
        "payroll_benefits_faq.txt",
    ),
    DemoDocument(
        "data_backup_contacts",
        "业务数据备份联系人清单",
        DEMO_DIR / "data_backup_contacts.txt",
        "data_backup_contacts.txt",
        role_acl="ENGINEER",
    ),
    DemoDocument(
        "cafeteria_shuttle_guide",
        "园区餐厅与班车指南",
        DEMO_DIR / "cafeteria_shuttle_guide.txt",
        "cafeteria_shuttle_guide.txt",
    ),
    DemoDocument(
        "legal_contract_intake",
        "合同法务初审提交说明",
        DEMO_DIR / "legal_contract_intake.txt",
        "legal_contract_intake.txt",
    ),
    DemoDocument(
        "project_delivery_playbook",
        "项目交付管理手册",
        DEMO_DIR / "project_delivery_playbook.docx",
        "project_delivery_playbook.docx",
    ),
    DemoDocument(
        "performance_review_policy",
        "绩效评审与申诉办法",
        DEMO_DIR / "performance_review_policy.docx",
        "performance_review_policy.docx",
    ),
    DemoDocument(
        "crm_sales_process", "CRM 商机与折扣审批流程", DEMO_DIR / "crm_sales_process.docx", "crm_sales_process.docx"
    ),
    DemoDocument(
        "asset_inventory_policy",
        "IT 资产盘点与报废规范",
        DEMO_DIR / "asset_inventory_policy.docx",
        "asset_inventory_policy.docx",
        department_acl="engineering",
    ),
    DemoDocument(
        "training_certification_guide",
        "岗位培训与认证指南",
        DEMO_DIR / "training_certification_guide.docx",
        "training_certification_guide.docx",
    ),
    DemoDocument(
        "business_continuity_plan",
        "业务连续性与应急办公计划",
        DEMO_DIR / "business_continuity_plan.docx",
        "business_continuity_plan.docx",
    ),
    DemoDocument(
        "cloud_resource_quota",
        "云资源配额与扩容规范",
        DEMO_DIR / "cloud_resource_quota.pdf",
        "cloud_resource_quota.pdf",
        role_acl="ENGINEER",
    ),
    DemoDocument(
        "database_backup_standard",
        "数据库备份与恢复标准",
        DEMO_DIR / "database_backup_standard.pdf",
        "database_backup_standard.pdf",
        role_acl="ENGINEER",
    ),
    DemoDocument(
        "privacy_request_sop",
        "个人信息权利请求处理 SOP",
        DEMO_DIR / "privacy_request_sop.pdf",
        "privacy_request_sop.pdf",
    ),
    DemoDocument(
        "vendor_security_assessment",
        "供应商安全评估准入标准",
        DEMO_DIR / "vendor_security_assessment.pdf",
        "vendor_security_assessment.pdf",
    ),
    DemoDocument(
        "api_gateway_operations",
        "API 网关运行维护手册",
        DEMO_DIR / "api_gateway_operations.pdf",
        "api_gateway_operations.pdf",
        role_acl="ENGINEER",
    ),
    DemoDocument(
        "quality_release_checklist",
        "软件质量发布检查单",
        DEMO_DIR / "quality_release_checklist.pdf",
        "quality_release_checklist.pdf",
        role_acl="ENGINEER",
    ),
    DemoDocument(
        "customer_onboarding_sop",
        "企业客户开通与交付 SOP",
        DEMO_DIR / "customer_onboarding_sop.pdf",
        "customer_onboarding_sop.pdf",
    ),
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--password",
        default=os.getenv("DEMO_PASSWORD", DEFAULT_PASSWORD),
        help="Password assigned to all demo accounts (or DEMO_PASSWORD).",
    )
    parser.add_argument(
        "--database-only",
        action="store_true",
        help="Skip MinIO/embedding/Milvus; documents remain PROCESSING.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the seed plan without connecting to services.",
    )
    parser.add_argument(
        "--allow-remote-database",
        action="store_true",
        help="Allow seeding a DB host other than localhost/127.0.0.1/mysql.",
    )
    parser.add_argument(
        "--prune-legacy-demo",
        action="store_true",
        help=(
            "Mark exact-hash legacy demo copies (filename equals manifest key) "
            "as DELETED; never touches unrelated documents."
        ),
    )
    return parser


def validate_seed_plan() -> None:
    missing = [str(doc.source_path) for doc in DOCUMENTS if not doc.source_path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing demo source files: {missing}")
    if not GOLDEN_DATASET.is_file():
        raise FileNotFoundError(f"Missing golden dataset: {GOLDEN_DATASET}")
    ids = [demo_id("document", doc.key) for doc in DOCUMENTS]
    if len(ids) != len(set(ids)):
        raise ValueError("Demo document IDs are not unique")
    document_keys = {doc.key for doc in DOCUMENTS}
    if len(document_keys) != len(DOCUMENTS):
        raise ValueError("Demo document keys are not unique")
    for doc in DOCUMENTS:
        if doc.department_acl and doc.role_acl:
            raise ValueError(f"Document {doc.key} has two mutually exclusive ACL kinds")
    cases = _read_golden_cases()
    case_ids = [str(case.get("id", "")) for case in cases]
    if not all(case_ids) or len(case_ids) != len(set(case_ids)):
        raise ValueError("Golden dataset IDs must be present and unique")
    for case in cases:
        unknown = set(case.get("expected_documents", [])) - document_keys
        if unknown:
            raise ValueError(f"Golden case {case['id']} references unknown documents: {sorted(unknown)}")


def _print_plan(password: str, *, database_only: bool) -> None:
    print("=== Enterprise Knowledge Copilot demo seed ===")
    print(f"tenant: {TENANT_ID}")
    print(f"mode: {'database-only' if database_only else 'full-index'}")
    print("accounts:")
    for user in USERS:
        print(f"  - {user.username:<16} roles={','.join(user.roles)}")
    print(f"demo password: {password}")
    print("documents:")
    for doc in DOCUMENTS:
        scope = "public"
        if doc.department_acl:
            scope = f"department:{doc.department_acl}"
        elif doc.role_acl:
            scope = f"role:{doc.role_acl}"
        print(f"  - {doc.key:<24} {scope}")


async def _hash_password(password: str) -> str:
    value = await asyncio.to_thread(
        bcrypt.hashpw,
        password.encode("utf-8"),
        bcrypt.gensalt(),
    )
    return value.decode("utf-8")


async def _upsert_reference_data(
    session: AsyncSession, password: str
) -> tuple[dict[str, DepartmentModel], dict[str, RoleModel], dict[str, UserModel]]:
    departments: dict[str, DepartmentModel] = {}
    for key, (name, description) in DEPARTMENTS.items():
        department_result = await session.execute(select(DepartmentModel).where(DepartmentModel.name == name).limit(1))
        department = department_result.scalars().first()
        if department is None:
            department = DepartmentModel(id=demo_id("department", key), name=name, description=description)
            session.add(department)
        else:
            department.name = name
            department.description = description
        departments[key] = department

    permissions: dict[str, PermissionModel] = {}
    for code, name in PERMISSIONS.items():
        permission_result = await session.execute(select(PermissionModel).where(PermissionModel.code == code))
        permission = permission_result.scalar_one_or_none()
        if permission is None:
            permission = PermissionModel(id=demo_id("permission", code), code=code, name=name)
            session.add(permission)
        else:
            permission.code = code
            permission.name = name
        permissions[code] = permission
    await session.flush()

    roles: dict[str, RoleModel] = {}
    for code, (name, permission_codes) in ROLES.items():
        role_result = await session.execute(
            select(RoleModel).where(RoleModel.code == code).options(selectinload(RoleModel.permissions))
        )
        role = role_result.scalar_one_or_none()
        if role is None:
            role = RoleModel(
                id=demo_id("role", code),
                code=code,
                name=name,
                description=ROLE_DESCRIPTIONS[code],
            )
            session.add(role)
        else:
            role.code = code
            role.name = name
        role.description = ROLE_DESCRIPTIONS[code]
        role.permissions = [permissions[permission_code] for permission_code in permission_codes]
        roles[code] = role
    await session.flush()

    password_hash = await _hash_password(password)
    users: dict[str, UserModel] = {}
    for spec in USERS:
        user_result = await session.execute(
            select(UserModel).where(UserModel.username == spec.username).options(selectinload(UserModel.roles))
        )
        user = user_result.scalar_one_or_none()
        if user is None:
            user = UserModel(id=demo_id("user", spec.username))
            session.add(user)
        user.username = spec.username
        user.email = spec.email
        user.password_hash = password_hash
        user.department_id = str(departments[spec.department].id)
        user.status = 1
        user.roles = [roles[code] for code in spec.roles]
        users[spec.username] = user
    await session.flush()
    return departments, roles, users


async def _upsert_documents(
    session: AsyncSession,
    departments: dict[str, DepartmentModel],
    roles: dict[str, RoleModel],
    users: dict[str, UserModel],
    *,
    database_only: bool,
    prune_legacy_demo: bool,
) -> list[str]:
    document_ids: list[str] = []
    for spec in DOCUMENTS:
        data = spec.source_path.read_bytes()
        structured_document = await extract_document(data, spec.source_path.suffix)
        specs = await asyncio.to_thread(
            build_chunk_specs,
            structured_document,
            strategy="heading_aware_parent_child",
            parent_size=1000,
            child_size=360,
            child_overlap=60,
            hard_max_tokens=480,
            tokenizer_name=None,
        )
        doc_id = demo_id("document", spec.key)
        document_ids.append(doc_id)
        content_hash = hashlib.sha256(data).hexdigest()
        object_key = f"demo/{TENANT_ID}/{doc_id}/{spec.filename}"
        document = await session.get(DocumentModel, doc_id)
        if document is None:
            document = DocumentModel(id=doc_id)
            session.add(document)
        document.tenant_id = TENANT_ID
        document.title = spec.title
        document.filename = spec.filename
        document.object_key = object_key
        document.file_size = len(data)
        document.file_type = spec.source_path.suffix.lstrip(".")
        document.document_hash = content_hash
        document.upload_user_id = str(users["admin_demo"].id)
        document.version = 1
        # Chunks are (re)inserted at document_version=1 below, and the
        # DocumentModel.chunks relationship only loads rows whose
        # document_version equals active_version. A doc left at
        # active_version=2 by an earlier seeding would have its new v1
        # chunks invisible to _index_documents -> silently not indexed.
        document.active_version = 1
        document.pending_version = None
        document.retry_count = 0
        document.status = "PROCESSING" if database_only else "INDEXING"

        if prune_legacy_demo:
            legacy_result = await session.execute(
                select(DocumentModel).where(
                    DocumentModel.id != doc_id,
                    DocumentModel.tenant_id == TENANT_ID,
                    DocumentModel.filename == spec.filename,
                    DocumentModel.document_hash == content_hash,
                    DocumentModel.status != "DELETED",
                )
            )
            for legacy in legacy_result.scalars().all():
                legacy.status = "DELETED"

        await session.execute(delete(DocumentChunkModel).where(DocumentChunkModel.document_id == doc_id))
        await session.execute(delete(DocumentACLModel).where(DocumentACLModel.document_id == doc_id))
        await session.flush()

        chunk_ids = [demo_id("chunk", f"{spec.key}:{index}") for index in range(len(specs))]
        parent_ids = {
            chunk.parent_group: chunk_ids[index]
            for index, chunk in enumerate(specs)
            if chunk.chunk_type == "parent" and chunk.parent_group is not None
        }
        for index, chunk in enumerate(specs):
            chunk_hash = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
            session.add(
                DocumentChunkModel(
                    id=chunk_ids[index],
                    document_id=doc_id,
                    chunk_index=index,
                    chunk_text=chunk.text,
                    chunk_hash=chunk_hash,
                    chunk_type=chunk.chunk_type,
                    parent_chunk_id=(
                        parent_ids.get(chunk.parent_group)
                        if chunk.chunk_type == "child" and chunk.parent_group is not None
                        else None
                    ),
                    chunk_strategy=chunk.strategy,
                    chunk_metadata=chunk.metadata,
                )
            )

        if spec.department_acl:
            session.add(
                DocumentACLModel(
                    id=demo_id("acl", f"{spec.key}:department"),
                    document_id=doc_id,
                    department_id=str(departments[spec.department_acl].id),
                    role_id=None,
                )
            )
        elif spec.role_acl:
            session.add(
                DocumentACLModel(
                    id=demo_id("acl", f"{spec.key}:role"),
                    document_id=doc_id,
                    department_id=None,
                    role_id=str(roles[spec.role_acl].id),
                )
            )
    await session.flush()
    return document_ids


def _read_golden_cases() -> list[dict[str, Any]]:
    return [json.loads(line) for line in GOLDEN_DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]


async def _upsert_evaluation(session: AsyncSession) -> None:
    cases = _read_golden_cases()
    for index, case in enumerate(cases):
        dataset_id = demo_id("evaluation-dataset", str(case["id"]))
        dataset = await session.get(EvaluationDatasetModel, dataset_id)
        if dataset is None:
            dataset = EvaluationDatasetModel(id=dataset_id)
            session.add(dataset)
        dataset.question = str(case["question"])
        dataset.ground_truth = str(case["ground_truth"])
        dataset.expected_documents = list(case.get("expected_documents", []))
        dataset.tenant_id = TENANT_ID
        dataset.category = str(case.get("category", "general"))

        # Populate the dashboard with deterministic, plausible sample metrics.
        if index < 8:
            record_id = demo_id("evaluation-record", str(case["id"]))
            record = await session.get(EvaluationRecordModel, record_id)
            if record is None:
                record = EvaluationRecordModel(id=record_id, dataset_id=dataset_id)
                session.add(record)
            record.dataset_id = dataset_id
            record.recall_at_k = round(0.82 + (index % 3) * 0.04, 2)
            record.mrr = round(0.78 + (index % 4) * 0.05, 2)
            record.faithfulness = round(0.80 + (index % 3) * 0.04, 2)
            record.context_precision = round(0.76 + (index % 4) * 0.04, 2)
            record.answer_relevancy = round(0.84 + (index % 3) * 0.03, 2)
            record.completeness = round(0.79 + (index % 4) * 0.04, 2)
            record.judge_reasoning = "Demo baseline seeded for dashboard walkthrough."
            record.llm_judge_scores = {
                "source": "demo-seed",
                "verified": False,
            }


async def _upsert_gaps_and_chat(session: AsyncSession, users: dict[str, UserModel]) -> None:
    gaps = (
        # question, type, total asks, failures, status, category, business weight,
        # baseline and latest category quality (for archived demo history).
        ("远程办公补贴政策是什么？", "no_result", 10, 7, "ARCHIVED", "hr_policy", 1.0, 0.31, 0.86),
        ("客户数据删除申请的 SLA 是多久？", "low_relevance", 8, 4, "ARCHIVED", "security_compliance", 1.6, 0.48, 0.89),
        ("P0 事故多久建立事故群？", "user_feedback", 6, 2, "ARCHIVED", "incident_response", 2.0, 0.52, 0.92),
        ("员工家属商业保险理赔需要哪些材料？", "no_result", 12, 6, "OPEN", "employee_benefits", 1.2, None, None),
        ("私有化部署的最低硬件配置是什么？", "low_relevance", 9, 5, "OPEN", "deployment", 1.0, None, None),
        ("供应商碳排放评级有什么准入要求？", "no_result", 5, 3, "IN_PROGRESS", "supplier_compliance", 2.0, None, None),
    )
    for question, gap_type, question_count, failure_count, status, category, weight, baseline, latest in gaps:
        key = hashlib.sha256(f"{gap_type}:{question}".encode()).hexdigest()[:12]
        item = await session.get(KnowledgeGapModel, demo_id("gap", key))
        if item is None:
            item = KnowledgeGapModel(id=demo_id("gap", key))
            session.add(item)
        item.tenant_id = TENANT_ID
        item.question = question
        item.normalized_question = normalize_question(question)
        item.gap_type = gap_type
        item.frequency = failure_count
        item.question_count = question_count
        item.failure_count = failure_count
        item.business_weight = weight
        _, item.priority_score = calculate_priority_score(question_count, failure_count, weight)
        item.category = category
        item.assigned_to = str(users["knowledge_demo"].id) if status == "IN_PROGRESS" else None
        item.baseline_score = baseline
        item.latest_score = latest
        item.target_score = 0.8
        item.min_improvement = 0.05
        item.verification_attempts = 1 if status == "ARCHIVED" else 0
        item.resolution_notes = (
            f"demo category={category}; baseline={baseline:.2f}; latest={latest:.2f}"
            if status == "ARCHIVED" and baseline is not None and latest is not None
            else None
        )
        item.resolved_at = datetime.now(UTC).replace(tzinfo=None) if status == "ARCHIVED" else None
        item.status = status

    now = datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=10)
    conversations = {
        "engineer_demo": (
            "事故响应演示",
            (
                ("user", "P0 事故的响应目标是什么？"),
                (
                    "assistant",
                    "P0 事故要求 5 分钟内响应、15 分钟内建立事故群，目标 RTO 为 30 分钟。",
                ),
            ),
        ),
        "finance_demo": (
            "采购审批演示",
            (
                ("user", "单笔 8 万元采购需要谁审批？"),
                ("assistant", "需要部门负责人、财务 BP 和 CFO 审批。"),
            ),
        ),
        "knowledge_demo": (
            "内容待办演示",
            (
                ("user", "内容待办应该如何处理？"),
                (
                    "assistant",
                    "先复现问题并判断是内容缺失、检索表达还是权限导致；确认权威负责人后修订文档，用原问题和改写问题验证，来源和权限正确后再标记完成。",
                ),
            ),
        ),
    }
    for username, (title, messages) in conversations.items():
        session_id = demo_id("chat-session", username)
        chat_session = await session.get(ChatSessionModel, session_id)
        if chat_session is None:
            chat_session = ChatSessionModel(id=session_id)
            session.add(chat_session)
        chat_session.user_id = str(users[username].id)
        chat_session.title = title
        chat_session.summary = "演示环境预置对话，用于展示会话记忆与权限隔离。"
        for index, (role, content) in enumerate(messages):
            message_id = demo_id("chat-message", f"{username}:{index}")
            message = await session.get(ChatMessageModel, message_id)
            if message is None:
                message = ChatMessageModel(id=message_id, session_id=session_id)
                session.add(message)
            message.session_id = session_id
            message.role = role
            message.content = content
            message.token_count = len(content)
            message.created_at = now + timedelta(minutes=index)

    audit_id = demo_id("audit", "seed-complete")
    audit = await session.get(AuditLogModel, audit_id)
    if audit is None:
        audit = AuditLogModel(id=audit_id)
        session.add(audit)
    audit.user_id = str(users["admin_demo"].id)
    audit.action = "demo_seed"
    audit.resource_type = "workspace"
    audit.resource_id = None


async def _upload_sources() -> None:
    from copilot.infrastructure.minio.client import minio_client

    for spec in DOCUMENTS:
        data = spec.source_path.read_bytes()
        doc_id = demo_id("document", spec.key)
        object_key = f"demo/{TENANT_ID}/{doc_id}/{spec.filename}"
        content_type = mimetypes.guess_type(spec.filename)[0] or "application/octet-stream"
        await minio_client.put_object(
            object_key,
            io.BytesIO(data),
            len(data),
            content_type,
        )


async def _index_documents(document_ids: list[str]) -> list[str]:
    from copilot.infrastructure.database.connection import async_session_factory
    from copilot.infrastructure.elasticsearch.pipeline import (
        es_delete_document_version,
        es_index_nodes,
    )
    from copilot.infrastructure.langchain.embeddings import aembed_documents
    from copilot.infrastructure.llamaindex.ingest import (
        build_parent_text_nodes,
        build_text_nodes,
        delete_document_from_stores,
        delete_parent_document_version,
        ingest_nodes,
        ingest_parent_nodes,
        parent_mean_embeddings,
    )
    from copilot.infrastructure.llamaindex.settings import configure_llamaindex

    configure_llamaindex()
    failures: list[str] = []
    for doc_id in document_ids:
        async with async_session_factory() as session:
            result = await session.execute(
                select(DocumentModel)
                .where(DocumentModel.id == doc_id)
                .options(
                    selectinload(DocumentModel.chunks),
                    selectinload(DocumentModel.acl_entries),
                )
            )
            document = result.scalar_one()
            try:
                child_chunks = [chunk for chunk in document.chunks if chunk.chunk_type == "child"]
                parent_chunks = [chunk for chunk in document.chunks if chunk.chunk_type == "parent"]
                vectors = await aembed_documents([chunk.chunk_text for chunk in child_chunks])
                embeddings = {str(chunk.id): vector for chunk, vector in zip(child_chunks, vectors, strict=True)}
                document_version = int(document.active_version or document.version or 1)
                parent_embeddings = parent_mean_embeddings(document.chunks, embeddings)
                child_nodes = build_text_nodes(child_chunks, document, embeddings)
                parent_nodes = build_parent_text_nodes(
                    parent_chunks, document, parent_embeddings
                )
                await delete_document_from_stores(doc_id, document_version)
                await delete_parent_document_version(doc_id, document_version)
                await es_delete_document_version(doc_id, document_version)
                await ingest_nodes(child_nodes)
                await ingest_parent_nodes(parent_nodes)
                await es_index_nodes(child_nodes + parent_nodes)
                document.status = "READY"
            except Exception as exc:  # noqa: BLE001 - isolate one demo document
                document.status = "FAILED"
                document.retry_count += 1
                failures.append(f"{document.filename}: {type(exc).__name__}: {exc}")
            await session.commit()
    return failures


async def seed(
    password: str,
    *,
    database_only: bool,
    prune_legacy_demo: bool = False,
) -> list[str]:
    from copilot.infrastructure.database.connection import async_session_factory, engine

    if not database_only:
        await _upload_sources()

    async with async_session_factory() as session:
        departments, roles, users = await _upsert_reference_data(session, password)
        document_ids = await _upsert_documents(
            session,
            departments,
            roles,
            users,
            database_only=database_only,
            prune_legacy_demo=prune_legacy_demo,
        )
        await _upsert_evaluation(session)
        await _upsert_gaps_and_chat(session, users)
        await session.commit()

    failures: list[str] = []
    if not database_only:
        failures = await _index_documents(document_ids)
    await engine.dispose()
    return failures


async def main() -> int:
    args = _parser().parse_args()
    validate_seed_plan()
    _print_plan(args.password, database_only=args.database_only)
    if args.dry_run:
        print("dry-run: validation passed; no service was contacted")
        return 0

    from copilot.config import settings

    host = (make_url(settings.DATABASE_URL).host or "").lower()
    safe_hosts = {"localhost", "127.0.0.1", "::1", "mysql"}
    if host not in safe_hosts and not args.allow_remote_database:
        print(
            f"Refusing to seed remote database host {host!r}; "
            "pass --allow-remote-database only after explicit verification.",
            file=sys.stderr,
        )
        return 2

    try:
        failures = await seed(
            args.password,
            database_only=args.database_only,
            prune_legacy_demo=args.prune_legacy_demo,
        )
    except Exception as exc:  # noqa: BLE001 - CLI error boundary
        print(f"seed failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if failures:
        print("seeded relational data, but dual indexing failed:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1

    if args.database_only:
        print("database seed complete; run the full command later to build MinIO/Milvus data")
    else:
        print("demo seed complete: DB + MinIO + Milvus are ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
