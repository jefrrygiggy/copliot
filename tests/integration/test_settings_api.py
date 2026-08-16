from __future__ import annotations

from httpx import AsyncClient
from sqlalchemy import insert, select

from copilot.infrastructure.database.models.role import RoleModel
from copilot.infrastructure.database.models.user import UserModel, user_roles


async def _login(client: AsyncClient, username: str, password: str) -> str:
    response = await client.post(
        "/api/v1/auth/login", json={"username": username, "password": password}
    )
    assert response.status_code == 200, response.text
    return response.json()["access_token"]


async def _create_admin(client: AsyncClient, db_session) -> str:
    await client.post(
        "/api/v1/auth/register",
        json={
            "username": "settings_admin",
            "email": "settings-admin@example.com",
            "password": "password123",
        },
    )
    user = (
        await db_session.execute(
            select(UserModel).where(UserModel.username == "settings_admin")
        )
    ).scalar_one()
    role = RoleModel(code="ADMIN", name="Administrator")
    db_session.add(role)
    await db_session.flush()
    await db_session.execute(
        insert(user_roles).values(user_id=user.id, role_id=role.id)
    )
    await db_session.commit()
    return await _login(client, "settings_admin", "password123")


async def test_authenticated_user_reads_defaults(client: AsyncClient) -> None:
    await client.post(
        "/api/v1/auth/register",
        json={
            "username": "settings_reader",
            "email": "settings-reader@example.com",
            "password": "password123",
        },
    )
    token = await _login(client, "settings_reader", "password123")
    response = await client.get(
        "/api/v1/settings", headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 200, response.text
    values = {item["key"]: item for item in response.json()["settings"]}
    assert values["default_rag_strategy"]["value"] == "standard"


async def test_admin_updates_setting_and_new_session_uses_it(
    client: AsyncClient, db_session
) -> None:
    token = await _create_admin(client, db_session)
    updated = await client.patch(
        "/api/v1/settings",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "updates": [
                {
                    "key": "default_rag_strategy",
                    "value": "deep_research",
                    "expected_version": 0,
                }
            ]
        },
    )
    assert updated.status_code == 200, updated.text

    session = await client.post(
        "/api/v1/chat/sessions",
        headers={"Authorization": f"Bearer {token}"},
        json={"title": "runtime setting"},
    )
    assert session.status_code == 200, session.text
    assert session.json()["strategy"] == "deep_research"


async def test_non_admin_cannot_update_settings(client: AsyncClient) -> None:
    await client.post(
        "/api/v1/auth/register",
        json={
            "username": "settings_plain",
            "email": "settings-plain@example.com",
            "password": "password123",
        },
    )
    token = await _login(client, "settings_plain", "password123")
    response = await client.patch(
        "/api/v1/settings",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "updates": [
                {"key": "knowledge_gap_top_n", "value": 10, "expected_version": 0}
            ]
        },
    )
    assert response.status_code == 403
