from __future__ import annotations

from httpx import AsyncClient
from sqlalchemy import insert, select

from copilot.infrastructure.database.models.agent_approval import AgentApprovalRequestModel
from copilot.infrastructure.database.models.chat import ChatMessageModel
from copilot.infrastructure.database.models.role import RoleModel
from copilot.infrastructure.database.models.user import UserModel, user_roles
from copilot.rag.engines.base import RAGResult


async def _register_and_login(client: AsyncClient, username: str) -> str:
    response = await client.post(
        "/api/v1/auth/register",
        json={"username": username, "email": f"{username}@example.com", "password": "password123"},
    )
    assert response.status_code == 201, response.text
    login = await client.post(
        "/api/v1/auth/login", json={"username": username, "password": "password123"}
    )
    assert login.status_code == 200, login.text
    return login.json()["access_token"]


async def test_admin_decision_resumes_graph_and_persists_result(
    client: AsyncClient, db_session, monkeypatch
) -> None:
    requester_token = await _register_and_login(client, "approval_requester")
    await _register_and_login(client, "approval_admin")
    admin = (
        await db_session.execute(select(UserModel).where(UserModel.username == "approval_admin"))
    ).scalar_one()
    requester = (
        await db_session.execute(select(UserModel).where(UserModel.username == "approval_requester"))
    ).scalar_one()
    role = RoleModel(code="ADMIN", name="Administrator")
    db_session.add(role)
    await db_session.flush()
    await db_session.execute(insert(user_roles).values(user_id=admin.id, role_id=role.id))
    await db_session.commit()
    admin_login = await client.post(
        "/api/v1/auth/login",
        json={"username": "approval_admin", "password": "password123"},
    )
    admin_token = admin_login.json()["access_token"]

    session_response = await client.post(
        "/api/v1/chat/sessions",
        headers={"Authorization": f"Bearer {requester_token}"},
        json={"title": "approval"},
    )
    session_id = session_response.json()["id"]
    request_row = AgentApprovalRequestModel(
        id="approval-1",
        session_id=session_id,
        requester_id=str(requester.id),
        tenant_id="default",
        question="delete the old file",
        payload={"risk_level": "high", "step": {"agent": "ops"}},
        status="pending",
    )
    db_session.add(request_row)
    await db_session.commit()

    async def resume(session_id_arg: str, approved: bool) -> RAGResult:
        assert session_id_arg == session_id
        assert approved is True
        return RAGResult(answer="operation completed", engine="multi_agent")

    monkeypatch.setattr(
        "copilot.interfaces.agent_approvals.router.resume_after_approval", resume
    )
    response = await client.post(
        "/api/v1/agent-approvals/approval-1/decision",
        headers={"Authorization": f"Bearer {admin_token}"},
        json={"decision": "approve", "reason": "reviewed"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "completed"
    assert response.json()["result_answer"] == "operation completed"
    message = (
        await db_session.execute(
            select(ChatMessageModel).where(ChatMessageModel.session_id == session_id)
        )
    ).scalar_one()
    assert message.content == "operation completed"


async def test_non_admin_cannot_list_approvals(client: AsyncClient) -> None:
    token = await _register_and_login(client, "approval_plain")
    response = await client.get(
        "/api/v1/agent-approvals", headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 403
