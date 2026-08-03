"""Integration coverage for administrator RBAC and department assignments."""

from __future__ import annotations

from httpx import AsyncClient
from sqlalchemy import select

from copilot.infrastructure.database.models.department import DepartmentModel
from copilot.infrastructure.database.models.permission import PermissionModel
from copilot.infrastructure.database.models.role import RoleModel
from copilot.infrastructure.database.models.user import UserModel


async def _seed_admin_and_catalog(client: AsyncClient, db_session):
    await client.post(
        "/api/v1/auth/register",
        json={"username": "access-admin", "email": "access-admin@example.com", "password": "password123"},
    )
    await client.post(
        "/api/v1/auth/register",
        json={"username": "access-user", "email": "access-user@example.com", "password": "password123"},
    )
    admin = (
        await db_session.execute(select(UserModel).where(UserModel.username == "access-admin"))
    ).scalar_one()
    target = (
        await db_session.execute(select(UserModel).where(UserModel.username == "access-user"))
    ).scalar_one()
    permission = PermissionModel(code="document:read", name="Read documents")
    admin_role = RoleModel(name="Administrator", code="ADMIN", description="Full access")
    user_role = RoleModel(name="Reader", code="READER", description="Read access")
    admin_role.permissions = [permission]
    department = DepartmentModel(name="Engineering", description="Engineering team")
    db_session.add_all([permission, admin_role, user_role, department])
    await db_session.flush()
    admin.roles = [admin_role]
    await db_session.commit()
    login = await client.post(
        "/api/v1/auth/login",
        json={"username": "access-admin", "password": "password123"},
    )
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    return admin, target, admin_role, user_role, permission, department, headers


async def test_admin_can_assign_user_access_and_role_permissions(
    client: AsyncClient, db_session
) -> None:
    admin, target, _admin_role, user_role, permission, department, headers = (
        await _seed_admin_and_catalog(client, db_session)
    )

    catalog = await client.get("/api/v1/users/access/catalog", headers=headers)
    assert catalog.status_code == 200
    assert {item["code"] for item in catalog.json()["roles"]} == {"ADMIN", "READER"}

    updated = await client.put(
        f"/api/v1/users/{target.id}/access",
        headers=headers,
        json={
            "role_ids": [str(user_role.id)],
            "department_id": str(department.id),
            "status": 1,
        },
    )
    assert updated.status_code == 200
    assert updated.json()["roles"] == ["READER"]
    assert updated.json()["department_id"] == str(department.id)

    role_update = await client.put(
        f"/api/v1/users/roles/{user_role.id}/permissions",
        headers=headers,
        json={"permission_ids": [str(permission.id)]},
    )
    assert role_update.status_code == 200
    assert role_update.json()["permission_ids"] == [str(permission.id)]

    users = await client.get("/api/v1/users/", headers=headers)
    assert users.status_code == 200
    target_row = next(item for item in users.json() if item["id"] == str(target.id))
    assert target_row["role_ids"] == [str(user_role.id)]


async def test_admin_cannot_lock_out_self(client: AsyncClient, db_session) -> None:
    admin, _target, _admin_role, user_role, _permission, department, headers = (
        await _seed_admin_and_catalog(client, db_session)
    )
    response = await client.put(
        f"/api/v1/users/{admin.id}/access",
        headers=headers,
        json={
            "role_ids": [str(user_role.id)],
            "department_id": str(department.id),
            "status": 1,
        },
    )
    assert response.status_code == 409

