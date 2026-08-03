#!/usr/bin/env python3
"""Smoke-test the seeded demo through public HTTP APIs.

The default run is fast and checks authentication, document ACL isolation,
evaluation dashboard data and knowledge-gap data. ``--rag`` additionally sends
one engineering-lab query plus one business-user chat question and may incur
model cost/latency.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from typing import Any

import httpx

DEFAULT_PASSWORD = "Demo@2026!"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/api/v1")
    parser.add_argument(
        "--password",
        default=os.getenv("DEMO_PASSWORD", DEFAULT_PASSWORD),
    )
    parser.add_argument("--rag", action="store_true")
    return parser


async def _login(client: httpx.AsyncClient, base_url: str, user: str, password: str) -> str:
    response = await client.post(
        f"{base_url}/auth/login",
        json={"username": user, "password": password},
    )
    response.raise_for_status()
    token = str(response.json().get("access_token", ""))
    if not token:
        raise AssertionError(f"{user}: login response has no access_token")
    return token


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _documents(
    client: httpx.AsyncClient, base_url: str, token: str
) -> dict[str, dict[str, Any]]:
    response = await client.get(f"{base_url}/documents", headers=_headers(token))
    response.raise_for_status()
    return {str(item["filename"]): item for item in response.json()}


async def run(base_url: str, password: str, *, include_rag: bool) -> None:
    timeout = httpx.Timeout(120.0 if include_rag else 15.0)
    # Local demo calls must not be routed through a developer machine's
    # corporate HTTP(S)_PROXY, which commonly returns a misleading 502 for
    # 127.0.0.1.
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        tokens = {
            user: await _login(client, base_url, user, password)
            for user in (
                "admin_demo",
                "engineer_demo",
                "knowledge_demo",
                "finance_demo",
            )
        }
        docs = {
            user: await _documents(client, base_url, token)
            for user, token in tokens.items()
        }

        public = {
            "company_handbook.txt",
            "expense_travel_policy.md",
            "leave_attendance_policy.md",
            "it_service_catalog.md",
            "information_security_policy.md",
            "procurement_vendor_policy.md",
            "remote_work_meeting_policy.md",
            "customer_support_sla.md",
        }
        engineering = {
            "onboarding_guide.md",
            "rag_tech_guide.md",
            "incident_response.md",
            "engineering_release_policy.md",
        }
        finance = {"finance_budget_2026.md"}
        knowledge = {"knowledge_governance_playbook.md"}
        canonical = public | engineering | finance | knowledge
        assert canonical <= set(docs["admin_demo"]), "admin cannot see every demo document"
        assert public | engineering <= set(docs["engineer_demo"])
        assert not (finance | knowledge).intersection(docs["engineer_demo"])
        assert public | finance <= set(docs["finance_demo"])
        assert not (engineering | knowledge).intersection(docs["finance_demo"])
        assert public | knowledge <= set(docs["knowledge_demo"])
        assert not (engineering | finance).intersection(docs["knowledge_demo"])
        for filename in canonical:
            assert docs["admin_demo"][filename]["status"] == "READY", (
                f"{filename} is not fully indexed"
            )

        admin_headers = _headers(tokens["admin_demo"])
        dashboard = await client.get(
            f"{base_url}/evaluation/dashboard", headers=admin_headers
        )
        dashboard.raise_for_status()
        assert int(dashboard.json().get("total_evaluations", 0)) > 0

        gaps = await client.get(f"{base_url}/gaps/statistics", headers=admin_headers)
        gaps.raise_for_status()
        assert int(gaps.json().get("total", 0)) >= 3

        print("PASS auth: admin_demo, engineer_demo, knowledge_demo, finance_demo")
        print(
            "PASS ACL: admin=all, engineer=engineering, knowledge=governance, finance=finance"
        )
        print(
            "PASS dashboard/gaps: "
            f"evaluations={dashboard.json()['total_evaluations']} "
            f"gaps={gaps.json()['total']}"
        )

        if include_rag:
            response = await client.post(
                f"{base_url}/rag/query",
                params={"strategy": "low_latency"},
                headers=_headers(tokens["engineer_demo"]),
                json={
                    "session_id": "smoke-engineer",
                    "question": "P0 事故要求多久响应、多久建群，目标 RTO 是多少？",
                },
            )
            response.raise_for_status()
            answer = str(response.json().get("answer", ""))
            assert all(term in answer for term in ("5", "15", "30")), answer
            print(f"PASS RAG lab engineer_demo: {answer[:100]}")

            session = await client.post(
                f"{base_url}/chat/sessions",
                headers=_headers(tokens["finance_demo"]),
                json={"title": "财务业务问答冒烟"},
            )
            session.raise_for_status()
            session_id = str(session.json()["id"])
            try:
                response = await client.post(
                    f"{base_url}/chat/chat",
                    headers=_headers(tokens["finance_demo"]),
                    json={
                        "session_id": session_id,
                        "message": "2026年第三季度云资源预算总额是多少？",
                    },
                )
                response.raise_for_status()
                answer = str(response.json().get("content", ""))
                assert "280" in answer, answer
                print(f"PASS business chat finance_demo: {answer[:100]}")
            finally:
                cleanup = await client.delete(
                    f"{base_url}/chat/sessions/{session_id}",
                    headers=_headers(tokens["finance_demo"]),
                )
                cleanup.raise_for_status()


async def main() -> int:
    args = _parser().parse_args()
    try:
        await run(args.base_url.rstrip("/"), args.password, include_rag=args.rag)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"demo smoke failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
