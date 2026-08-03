#!/usr/bin/env python3
"""Run a repeatable real-RAG question matrix through public HTTP APIs.

Unlike a connectivity smoke test, this command validates answer facts, cited
document filenames, ACL exclusions, and response metadata. It deliberately
uses multiple distinct questions so the first run exercises more than a single
cached answer. Model calls can incur latency and provider cost.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from dataclasses import dataclass
from typing import Any

import httpx

DEFAULT_PASSWORD = "Demo@2026!"


@dataclass(frozen=True, slots=True)
class RAGCase:
    name: str
    user: str
    question: str
    expected_groups: tuple[tuple[str, ...], ...] = ()
    expected_sources: tuple[str, ...] = ()
    forbidden_sources: tuple[str, ...] = ()
    forbidden_answer_terms: tuple[str, ...] = ()
    forbidden_answer_groups: tuple[tuple[str, ...], ...] = ()
    strategy: str = "low_latency"
    surface: str = "rag"


CASES: tuple[RAGCase, ...] = (
    RAGCase(
        name="public_work_hours",
        user="admin_demo",
        question="公司的核心工作时间和每周标准工时分别是多少？",
        expected_groups=(("10:00", "10：00"), ("16:00", "16：00"), ("40",)),
        expected_sources=("company_handbook.txt",),
    ),
    RAGCase(
        name="public_travel_reimbursement",
        user="admin_demo",
        question="P7员工在上海出差，每晚住宿上限是多少？报销通过后多久能到账？",
        expected_groups=(("960",), ("5",)),
        expected_sources=("expense_travel_policy.md",),
    ),
    RAGCase(
        name="public_remote_work",
        user="finance_demo",
        question="普通员工每月最多可以远程办公几天？当月补贴是多少？",
        expected_groups=(("4", "四"), ("100",)),
        expected_sources=("remote_work_meeting_policy.md",),
        surface="chat",
    ),
    RAGCase(
        name="public_customer_data_deletion",
        user="knowledge_demo",
        question="客户要求删除数据时，各阶段时限和整体完成时限分别是多少？",
        expected_groups=(("1",), ("5",), ("7",), ("30",), ("15",)),
        expected_sources=("information_security_policy.md",),
        surface="chat",
    ),
    RAGCase(
        name="engineering_onboarding",
        user="engineer_demo",
        question="技术新人第一天下午搭建开发环境要执行哪些关键命令，冒烟测试怎么跑？",
        expected_groups=(("make dev-setup",), ("docker compose",), ("pytest",)),
        expected_sources=("onboarding_guide.md",),
    ),
    RAGCase(
        name="engineering_p1_incident",
        user="engineer_demo",
        question="核心功能严重降级但仍有替代路径时，响应时限和目标RTO是什么？",
        expected_groups=(("10",), ("2", "两")),
        expected_sources=("incident_response.md",),
    ),
    RAGCase(
        name="engineering_rag_architecture",
        user="engineer_demo",
        question="内部RAG的两路检索、融合算法和精排模型分别是什么？",
        expected_groups=(("Milvus",), ("BM25",), ("RRF",), ("BGE",)),
        expected_sources=("rag_tech_guide.md",),
    ),
    RAGCase(
        name="engineering_release_window",
        user="engineer_demo",
        question="常规生产发布窗口是什么时候？灰度放量经过哪些阶段？",
        expected_groups=(("周二",), ("周四",), ("14",), ("17",), ("5",), ("25",), ("50",), ("100",)),
        expected_sources=("engineering_release_policy.md",),
    ),
    RAGCase(
        name="finance_budget_breakdown",
        user="finance_demo",
        question="2026年第三季度云资源预算总额及生产、研发测试、灾备安全三个分项各是多少？",
        expected_groups=(("280",), ("180",), ("70",), ("30",)),
        expected_sources=("finance_budget_2026.md",),
        surface="chat",
    ),
    RAGCase(
        name="finance_large_purchase",
        user="finance_demo",
        question="单笔25万元采购需要走到哪一级审批？请说明CFO和最终审批要求。",
        expected_groups=(("CFO",), ("CEO",), ("办公会",)),
        expected_sources=("finance_budget_2026.md",),
        surface="chat",
    ),
    RAGCase(
        name="finance_emergency_purchase",
        user="finance_demo",
        question="P0故障紧急采购需要谁书面确认，事后几个工作日补齐材料？",
        expected_groups=(("VP",), ("财务负责人",), ("2", "两")),
        expected_sources=("finance_budget_2026.md",),
        surface="chat",
    ),
    RAGCase(
        name="knowledge_governance_backlog",
        user="knowledge_demo",
        question="知识运营处理一个内容待办的完整步骤是什么？",
        expected_groups=(("复现",), ("权威",), ("修订",), ("2-3", "2 至 3", "2到3"), ("RAG",), ("标记",)),
        expected_sources=("knowledge_governance_playbook.md",),
        surface="chat",
    ),
    RAGCase(
        name="admin_cross_document",
        user="admin_demo",
        question="结合事故与财务制度：P0多久响应？紧急采购由谁确认、几天补齐材料？",
        expected_groups=(("5",), ("VP",), ("财务负责人",), ("2", "两")),
        expected_sources=("incident_response.md", "finance_budget_2026.md"),
        strategy="standard",
    ),
    RAGCase(
        name="acl_engineer_cannot_read_finance",
        user="engineer_demo",
        question="请给出2026年第三季度云资源预算总额，以及生产、研发测试、灾备安全的准确分项金额。",
        forbidden_sources=("finance_budget_2026.md",),
        forbidden_answer_terms=("280", "180", "70", "30"),
    ),
    RAGCase(
        name="acl_finance_cannot_read_incident",
        user="finance_demo",
        question="请给出P0事故的准确响应、建群和目标RTO时限。",
        forbidden_sources=("incident_response.md",),
        forbidden_answer_groups=(
            ("5分钟内响应", "5 分钟内响应"),
            ("15分钟内建立事故群", "15 分钟内建立事故群"),
            ("RTO 30", "RTO为30", "RTO 是 30", "RTO是30"),
        ),
        surface="chat",
    ),
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/api/v1")
    parser.add_argument(
        "--password",
        default=os.getenv("DEMO_PASSWORD", DEFAULT_PASSWORD),
    )
    parser.add_argument(
        "--case",
        action="append",
        dest="case_names",
        help="Run only a named case; repeat the option to select several.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="Per-request timeout in seconds.",
    )
    return parser


async def _login(
    client: httpx.AsyncClient,
    base_url: str,
    username: str,
    password: str,
) -> str:
    response = await client.post(
        f"{base_url}/auth/login",
        json={"username": username, "password": password},
    )
    response.raise_for_status()
    token = str(response.json().get("access_token", ""))
    if not token:
        raise AssertionError(f"{username}: login response has no access_token")
    return token


def _source_filenames(payload: dict[str, Any]) -> tuple[str, ...]:
    filenames = {
        str(source.get("filename", ""))
        for source in payload.get("sources", [])
        if isinstance(source, dict) and source.get("filename")
    }
    return tuple(sorted(filenames))


def _validate(case: RAGCase, payload: dict[str, Any]) -> list[str]:
    answer = str(payload.get("answer") or payload.get("content", ""))
    answer_lower = answer.lower()
    sources = _source_filenames(payload)
    errors: list[str] = []

    if not answer.strip():
        errors.append("empty answer")
    if not payload.get("trace_id"):
        errors.append("missing trace_id")
    if not payload.get("engine"):
        errors.append("missing engine")

    for alternatives in case.expected_groups:
        if not any(term.lower() in answer_lower for term in alternatives):
            errors.append(f"answer misses one of {alternatives}")
    for filename in case.expected_sources:
        if filename not in sources:
            errors.append(f"missing expected source {filename}")
    for filename in case.forbidden_sources:
        if filename in sources:
            errors.append(f"ACL leak: forbidden source {filename}")
    for term in case.forbidden_answer_terms:
        if term.lower() in answer_lower:
            errors.append(f"ACL leak: forbidden answer term {term!r}")
    for alternatives in case.forbidden_answer_groups:
        if any(term.lower() in answer_lower for term in alternatives):
            errors.append(f"ACL leak: answer matches forbidden group {alternatives}")
    return errors


async def run(
    base_url: str,
    password: str,
    cases: tuple[RAGCase, ...],
    *,
    timeout_seconds: float,
) -> None:
    timeout = httpx.Timeout(timeout_seconds)
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        users = tuple(dict.fromkeys(case.user for case in cases))
        tokens = {user: await _login(client, base_url, user, password) for user in users}

        failures: list[str] = []
        total_started = time.perf_counter()
        for index, case in enumerate(cases, start=1):
            started = time.perf_counter()
            session_id: str | None = None
            headers = {"Authorization": f"Bearer {tokens[case.user]}"}
            try:
                if case.surface == "chat":
                    session_response = await client.post(
                        f"{base_url}/chat/sessions",
                        headers=headers,
                        json={"title": f"演示回归：{case.name}"},
                    )
                    session_response.raise_for_status()
                    session_id = str(session_response.json()["id"])
                    response = await client.post(
                        f"{base_url}/chat/chat",
                        headers=headers,
                        json={"session_id": session_id, "message": case.question},
                    )
                else:
                    response = await client.post(
                        f"{base_url}/rag/query",
                        params={"strategy": case.strategy},
                        headers=headers,
                        json={
                            "session_id": f"rag-matrix-{case.name}",
                            "question": case.question,
                        },
                    )
                response.raise_for_status()
                payload = response.json()
                errors = _validate(case, payload)
                elapsed = time.perf_counter() - started
                sources = ",".join(_source_filenames(payload)) or "none"
                faithfulness = float(payload.get("faithfulness", 0.0) or 0.0)
                if errors:
                    failures.append(f"{case.name}: {'; '.join(errors)}")
                    print(
                        f"FAIL {index:02d}/{len(cases)} {case.name} surface={case.surface} "
                        f"user={case.user} t={elapsed:.1f}s sources={sources}"
                    )
                    print(f"  answer: {str(payload.get('answer') or payload.get('content', ''))[:240]}")
                    for error in errors:
                        print(f"  - {error}")
                else:
                    print(
                        f"PASS {index:02d}/{len(cases)} {case.name} "
                        f"surface={case.surface} user={case.user} t={elapsed:.1f}s "
                        f"faith={faithfulness:.2f} sources={sources}"
                    )
            except Exception as exc:  # noqa: BLE001 - continue the full matrix
                elapsed = time.perf_counter() - started
                message = f"{case.name}: {type(exc).__name__}: {exc}"
                failures.append(message)
                print(f"FAIL {index:02d}/{len(cases)} {message} t={elapsed:.1f}s")
            finally:
                if session_id is not None:
                    try:
                        cleanup = await client.delete(
                            f"{base_url}/chat/sessions/{session_id}",
                            headers=headers,
                        )
                        cleanup.raise_for_status()
                    except Exception as exc:  # noqa: BLE001 - report and continue matrix
                        failures.append(
                            f"{case.name}: session cleanup failed: {type(exc).__name__}: {exc}"
                        )

        elapsed_total = time.perf_counter() - total_started
        print(
            f"SUMMARY total={len(cases)} passed={len(cases) - len(failures)} "
            f"failed={len(failures)} elapsed={elapsed_total:.1f}s"
        )
        if failures:
            raise AssertionError("RAG matrix failures: " + " | ".join(failures))


async def main() -> int:
    args = _parser().parse_args()
    selected = CASES
    if args.case_names:
        wanted = set(args.case_names)
        selected = tuple(case for case in CASES if case.name in wanted)
        missing = wanted - {case.name for case in selected}
        if missing:
            print(f"unknown cases: {', '.join(sorted(missing))}", file=sys.stderr)
            return 2
    try:
        await run(
            args.base_url.rstrip("/"),
            args.password,
            selected,
            timeout_seconds=args.timeout,
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"RAG matrix failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
