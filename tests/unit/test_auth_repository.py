"""Regression tests for AuthRepository permission/role queries.

These guard against the "ambiguous column name: roles.id" SQLite failure that
was surfaced when ``AuthService.build_security_context`` (phase 1) began calling
``get_user_permissions``. The previous query joined both
``RoleModel.permissions`` and ``UserModel.roles``, producing two join paths to
the ``roles`` table. The fix anchors the query on the user and joins through a
single explicit path (user_roles -> roles -> role_permissions -> permissions).

Run against the in-memory SQLite test DB (see ``tests/conftest.py``), which is
the dialect that exposes the ambiguity.
"""

from __future__ import annotations

import pytest
from sqlalchemy import insert, select

from copilot.infrastructure.database.models.department import DepartmentModel
from copilot.infrastructure.database.models.permission import PermissionModel
from copilot.infrastructure.database.models.role import RoleModel, role_permissions
from copilot.infrastructure.database.models.user import UserModel, user_roles
from copilot.infrastructure.repositories.auth import AuthRepository

PASSWORD_HASH = (
    "$2b$12$" + "x" * 53  # placeholder; we never log in here
)


async def _seed_user_with_role_and_permissions(
    session,
    *,
    username: str,
    role_code: str,
    permission_codes: list[str],
) -> str:
    """Create a user, one role, and the given permission codes on that role."""
    user = UserModel(
        username=username,
        email=f"{username}@example.com",
        password_hash=PASSWORD_HASH,
        status=1,
    )
    session.add(user)
    await session.flush()
    role = RoleModel(name=role_code.title(), code=role_code)
    session.add(role)
    await session.flush()
    await session.execute(
        insert(user_roles).values(user_id=user.id, role_id=role.id)
    )
    for code in permission_codes:
        perm = PermissionModel(code=code, name=code)
        session.add(perm)
        await session.flush()
        await session.execute(
            insert(role_permissions).values(role_id=role.id, permission_id=perm.id)
        )
    await session.commit()
    return str(user.id)


@pytest.mark.asyncio
class TestAuthRepositoryPermissionQuery:
    async def test_get_user_permissions_returns_codes(self, db_session) -> None:
        """A user's permission codes come back, deduplicated."""
        user_id = await _seed_user_with_role_and_permissions(
            db_session,
            username="permuser",
            role_code="editor",
            permission_codes=["document:read", "document:write"],
        )
        repo = AuthRepository(db_session)
        perms = await repo.get_user_permissions(user_id)
        assert set(perms) == {"document:read", "document:write"}

    async def test_get_user_permissions_no_ambiguous_column_on_sqlite(
        self, db_session
    ) -> None:
        """The query must not raise 'ambiguous column name: roles.id' on SQLite.

        This is the exact regression: the old join produced two paths to the
        ``roles`` table. SQLite rejects it; Postgres would silently pick one.
        """
        user_id = await _seed_user_with_role_and_permissions(
            db_session,
            username="ambiguser",
            role_code="viewer",
            permission_codes=["document:read"],
        )
        repo = AuthRepository(db_session)
        # If the join is ambiguous this raises OperationalError, not returns [].
        perms = await repo.get_user_permissions(user_id)
        assert perms == ["document:read"]

    async def test_get_user_permissions_empty_when_no_roles(self, db_session) -> None:
        user = UserModel(
            username="noroles",
            email="noroles@example.com",
            password_hash=PASSWORD_HASH,
            status=1,
        )
        db_session.add(user)
        await db_session.commit()
        repo = AuthRepository(db_session)
        perms = await repo.get_user_permissions(str(user.id))
        assert perms == []

    async def test_get_user_permissions_dedupes_across_roles(self, db_session) -> None:
        """The same permission on two of a user's roles is reported once."""
        user = UserModel(
            username="dupperm",
            email="dupperm@example.com",
            password_hash=PASSWORD_HASH,
            status=1,
        )
        db_session.add(user)
        await db_session.flush()
        perm = PermissionModel(code="document:read", name="document:read")
        db_session.add(perm)
        await db_session.flush()
        role_a = RoleModel(name="A", code="role_a")
        role_b = RoleModel(name="B", code="role_b")
        db_session.add_all([role_a, role_b])
        await db_session.flush()
        await db_session.execute(
            insert(user_roles).values(user_id=user.id, role_id=role_a.id)
        )
        await db_session.execute(
            insert(user_roles).values(user_id=user.id, role_id=role_b.id)
        )
        await db_session.execute(
            insert(role_permissions).values(role_id=role_a.id, permission_id=perm.id)
        )
        await db_session.execute(
            insert(role_permissions).values(role_id=role_b.id, permission_id=perm.id)
        )
        await db_session.commit()
        repo = AuthRepository(db_session)
        perms = await repo.get_user_permissions(str(user.id))
        assert perms == ["document:read"]

    async def test_get_user_roles_and_role_ids_consistent(self, db_session) -> None:
        """Roles/role-ids queries use the same user_roles path and must agree."""
        user_id = await _seed_user_with_role_and_permissions(
            db_session,
            username="roleuser",
            role_code="manager",
            permission_codes=["document:read"],
        )
        repo = AuthRepository(db_session)
        roles = await repo.get_user_roles(user_id)
        role_ids = await repo.get_user_role_ids(user_id)
        assert roles == ["manager"]
        assert len(role_ids) == 1
        # Sanity: the role id resolves back to the seeded role code.
        role_row = (
            await db_session.execute(
                select(RoleModel.code).where(RoleModel.id == role_ids[0])
            )
        ).scalar_one()
        assert role_row == "manager"

    async def test_access_catalog_and_user_assignment(self, db_session) -> None:
        department = DepartmentModel(name="Engineering", description="Product engineering")
        permission = PermissionModel(code="document:read", name="Read documents")
        role = RoleModel(name="Reader", code="READER", description="Read-only")
        role.permissions = [permission]
        user = UserModel(
            username="assign-user",
            email="assign-user@example.com",
            password_hash=PASSWORD_HASH,
            status=1,
        )
        db_session.add_all([department, permission, role, user])
        await db_session.commit()

        repo = AuthRepository(db_session)
        assert [item.code for item in await repo.list_roles()] == ["READER"]
        assert [item.code for item in await repo.list_permissions()] == ["document:read"]
        assert [item.name for item in await repo.list_departments()] == ["Engineering"]

        updated = await repo.update_user_access(
            str(user.id),
            role_ids=[str(role.id)],
            department_id=str(department.id),
            status=1,
        )
        assert updated.department_id == str(department.id)
        assert await repo.get_user_roles(str(user.id)) == ["READER"]

    async def test_replace_role_permissions(self, db_session) -> None:
        first = PermissionModel(code="document:read", name="Read")
        second = PermissionModel(code="document:write", name="Write")
        role = RoleModel(name="Editor", code="EDITOR", description="Editor")
        role.permissions = [first]
        db_session.add_all([first, second, role])
        await db_session.commit()

        updated = await AuthRepository(db_session).update_role_permissions(
            str(role.id), [str(second.id)]
        )
        assert updated.permission_ids == (str(second.id),)
