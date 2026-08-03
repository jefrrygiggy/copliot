"""Unit tests for the port-based AuthService (subtask t4).

These tests exercise ``AuthService`` against pure in-memory fakes of the
``UnitOfWork`` / ``AuthRepositoryPort`` / ``DocumentQueryPort`` /
``TokenRevocationPort`` / ``ClockPort`` / ``IDGeneratorPort``. No SQLAlchemy,
ORM model, or Redis client is imported - the service is exercised exactly as
it will be used in production, through the ports alone.

NOTE: this file depends on ``copilot.application.ports`` and
``copilot.application.auth.dto.UserDTO`` which are owned by subtask t1. It
runs once t1 has landed those modules (synthesis runs the gates after all
agents finish).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from copilot.application.auth.dto import DepartmentDTO, PermissionDTO, RoleDTO, UserDTO
from copilot.application.auth.service import (
    USER_STATUS_ACTIVE,
    AuthService,
    _hash_password,
    _verify_password,
)
from copilot.config import settings
from copilot.domain.auth.exceptions import (
    AccessControlError,
    InvalidCredentialsError,
    InvalidTokenError,
    TokenExpiredError,
    UserAlreadyExistsError,
)


class FakeAuthRepo:
    def __init__(self) -> None:
        self.users: dict[str, UserDTO] = {}
        self._roles: dict[str, list[tuple[str, str]]] = {}  # user_id -> [(code, id)]
        self._permissions: dict[str, list[str]] = {}
        self._department: dict[str, str | None] = {}
        self.created: list[UserDTO] = []
        self.roles_catalog: list[RoleDTO] = []
        self.permissions_catalog: list[PermissionDTO] = []
        self.departments_catalog: list[DepartmentDTO] = []

    async def get_user_by_username(self, username: str) -> UserDTO | None:
        return next((u for u in self.users.values() if u.username == username), None)

    async def get_user_by_email(self, email: str) -> UserDTO | None:
        return next((u for u in self.users.values() if u.email == email), None)

    async def get_user_by_id(self, user_id: str) -> UserDTO | None:
        return self.users.get(user_id)

    async def create_user(self, user: UserDTO) -> UserDTO:
        self.users[user.id] = user
        self.created.append(user)
        return user

    async def get_user_roles(self, user_id: str) -> list[str]:
        return [code for code, _ in self._roles.get(user_id, [])]

    async def get_user_role_ids(self, user_id: str) -> list[str]:
        return [rid for _, rid in self._roles.get(user_id, [])]

    async def get_user_permissions(self, user_id: str) -> list[str]:
        return list(self._permissions.get(user_id, []))

    async def get_user_department_id(self, user_id: str) -> str | None:
        return self._department.get(user_id)

    async def list_users(self, offset: int = 0, limit: int = 20) -> list[UserDTO]:
        return list(self.users.values())[offset : offset + limit]

    async def list_roles(self) -> list[RoleDTO]:
        return list(self.roles_catalog)

    async def list_permissions(self) -> list[PermissionDTO]:
        return list(self.permissions_catalog)

    async def list_departments(self) -> list[DepartmentDTO]:
        return list(self.departments_catalog)

    async def update_user_access(
        self,
        user_id: str,
        *,
        role_ids: list[str],
        department_id: str | None,
        status: int,
    ) -> UserDTO:
        current = self.users[user_id]
        updated = UserDTO(
            id=current.id,
            username=current.username,
            email=current.email,
            password_hash=current.password_hash,
            status=status,
            department_id=department_id,
        )
        self.users[user_id] = updated
        codes = {item.id: item.code for item in self.roles_catalog}
        self._roles[user_id] = [(codes[item], item) for item in role_ids]
        self._department[user_id] = department_id
        return updated

    async def update_role_permissions(
        self, role_id: str, permission_ids: list[str]
    ) -> RoleDTO:
        role = next(item for item in self.roles_catalog if item.id == role_id)
        updated = RoleDTO(
            id=role.id,
            code=role.code,
            name=role.name,
            description=role.description,
            permission_ids=tuple(permission_ids),
        )
        self.roles_catalog = [updated if item.id == role_id else item for item in self.roles_catalog]
        return updated


class FakeDocQuery:
    def __init__(self) -> None:
        self.accessible: list[str] = []

    async def get_accessible_doc_ids(
        self,
        department_id: str | None,
        role_ids: list[str],
        include_public: bool = True,
        *,
        tenant_id: str | None = None,
    ) -> list[str]:
        return list(self.accessible)


class FakeRevocation:
    def __init__(self) -> None:
        self.revoked: set[str] = set()
        self.revoke_fails = False
        self.check_raises = False

    async def is_token_revoked(self, jti: str) -> bool:
        if self.check_raises:
            raise RuntimeError("store unavailable")
        return jti in self.revoked

    async def revoke_token(self, jti: str, ttl: int) -> bool:
        if self.revoke_fails:
            return False
        self.revoked.add(jti)
        return True


class FakeClock:
    def __init__(self, now: datetime) -> None:
        self._now = now

    def now(self) -> datetime:
        return self._now

    def utc_timestamp(self) -> int:
        return int(self._now.timestamp())


class FakeIds:
    def __init__(self) -> None:
        self.counter = 0

    def new_id(self) -> str:
        self.counter += 1
        return f"id-{self.counter}"


class _FakeChatRepo:
    """Minimal ``ChatRepositoryPort`` stub for auth-only UOW fakes.

    Auth tests never touch chat, so every method raises ``NotImplementedError``;
    the signatures exist only to structurally satisfy the port so ``FakeUow``
    is a valid ``UnitOfWork`` for mypy.
    """

    async def create_session(self, chat_session: Any) -> Any:
        raise NotImplementedError

    async def get_session(self, session_id: str) -> Any:
        raise NotImplementedError

    async def list_sessions(
        self, user_id: str, offset: int = 0, limit: int = 20
    ) -> list[Any]:
        raise NotImplementedError

    async def count_sessions(self, user_id: str) -> int:
        raise NotImplementedError

    async def delete_session(self, session_id: str) -> None:
        raise NotImplementedError

    async def add_message(self, message: Any) -> Any:
        raise NotImplementedError

    async def get_messages(self, session_id: str, limit: int = 50) -> list[Any]:
        raise NotImplementedError

    async def get_message_by_id(self, message_id: str) -> Any:
        raise NotImplementedError

    async def get_preceding_user_message(
        self, session_id: str, message_id: str
    ) -> Any:
        raise NotImplementedError

    async def update_session_summary(self, session_id: str, summary: str) -> None:
        raise NotImplementedError


class _FakeDocumentRepo:
    """Minimal ``DocumentRepositoryPort`` stub for auth-only UOW fakes.

    ``build_security_context`` uses ``document_query`` (preferred) so this write
    port is never exercised in auth tests; signatures exist to satisfy the port.
    """

    async def create(self, doc: Any) -> Any:
        raise NotImplementedError

    async def get_by_id(self, doc_id: str) -> Any:
        raise NotImplementedError

    async def find_by_hash(self, user_id: str, document_hash: str) -> Any:
        raise NotImplementedError

    async def list_documents(self, offset: int = 0, limit: int = 20) -> list[Any]:
        raise NotImplementedError

    async def list_documents_by_ids(self, doc_ids: list[str]) -> list[Any]:
        raise NotImplementedError

    async def count_documents(self) -> int:
        raise NotImplementedError

    async def update_status(self, doc_id: str, status: str) -> None:
        raise NotImplementedError

    async def update_status_transitioned(self, doc_id: str, target: Any) -> None:
        raise NotImplementedError

    async def delete(self, doc_id: str) -> None:
        raise NotImplementedError

    async def update_acl(self, doc_id: str, acl_entries: list[Any]) -> None:
        raise NotImplementedError

    async def get_acl(self, doc_id: str) -> list[Any]:
        raise NotImplementedError


class FakeUow:
    def __init__(self) -> None:
        self.auth_repo = FakeAuthRepo()
        self.document_query = FakeDocQuery()
        # Auth tests never exercise chat / document writes; these satisfy the
        # ``UnitOfWork`` protocol structurally (mypy) without pulling in the
        # real SQLAlchemy adapters.
        self.chat_repo = _FakeChatRepo()
        self.document_repo = _FakeDocumentRepo()
        self.committed = False
        self.rolled_back = False

    async def commit(self) -> None:
        self.committed = True

    async def rollback(self) -> None:
        self.rolled_back = True

    async def __aenter__(self) -> FakeUow:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


@pytest.fixture
def uow() -> FakeUow:
    return FakeUow()


@pytest.fixture
def revocation() -> FakeRevocation:
    return FakeRevocation()


@pytest.fixture
def clock() -> FakeClock:
    # A future timestamp so tokens minted with this clock are not yet expired
    # when ``jwt.decode`` validates ``exp`` against the real wall clock.
    return FakeClock(datetime(2030, 1, 1, tzinfo=UTC))


@pytest.fixture
def ids() -> FakeIds:
    return FakeIds()


@pytest.fixture
def service(
    uow: FakeUow,
    revocation: FakeRevocation,
    clock: FakeClock,
    ids: FakeIds,
) -> AuthService:
    return AuthService(uow, clock=clock, ids=ids, revocation=revocation)


def _make_user(
    repo: FakeAuthRepo,
    *,
    username: str = "alice",
    email: str = "alice@example.com",
    password: str = "password123",
    status: int = USER_STATUS_ACTIVE,
    department_id: str | None = "dept-1",
    user_id: str = "u-1",
) -> UserDTO:
    user = UserDTO(
        id=user_id,
        username=username,
        email=email,
        password_hash=_hash_password(password),
        status=status,
        department_id=department_id,
    )
    repo.users[user.id] = user
    # ``get_user_department_id`` is resolved by id (mirrors the real repo,
    # which queries the DB rather than reading the DTO), so seed it too.
    repo._department[user.id] = department_id
    return user


class TestPasswordHelpers:
    def test_hash_and_verify(self) -> None:
        hashed = _hash_password("mypassword")
        assert _verify_password("mypassword", hashed) is True
        assert _verify_password("wrong", hashed) is False

    def test_hash_is_bcrypt(self) -> None:
        assert _hash_password("test").startswith("$2b$")


class TestRegister:
    async def test_register_returns_dto(
        self, service: AuthService, uow: FakeUow, ids: FakeIds
    ) -> None:
        user = await service.register("bob", "bob@example.com", "secret")
        assert isinstance(user, UserDTO)
        assert user.id == "id-1"
        assert user.username == "bob"
        assert user.status == USER_STATUS_ACTIVE
        assert uow.auth_repo.created[-1] is user

    async def test_register_duplicate_username(
        self, service: AuthService, uow: FakeUow
    ) -> None:
        _make_user(uow.auth_repo, username="bob")
        with pytest.raises(UserAlreadyExistsError, match="Username"):
            await service.register("bob", "other@example.com", "secret")

    async def test_register_duplicate_email(
        self, service: AuthService, uow: FakeUow
    ) -> None:
        _make_user(uow.auth_repo, email="bob@example.com")
        with pytest.raises(UserAlreadyExistsError, match="Email"):
            await service.register("other", "bob@example.com", "secret")


class TestLogin:
    async def test_login_success_returns_token_dict(
        self, service: AuthService, uow: FakeUow
    ) -> None:
        _make_user(uow.auth_repo, username="alice", password="password123")
        uow.auth_repo._roles["u-1"] = [("EMPLOYEE", "r-1")]
        tokens = await service.login("alice", "password123")
        assert tokens["token_type"] == "bearer"
        assert "access_token" in tokens and "refresh_token" in tokens
        assert tokens["user_id"] == "u-1"

    async def test_login_wrong_password(self, service: AuthService, uow: FakeUow) -> None:
        _make_user(uow.auth_repo, username="alice", password="password123")
        with pytest.raises(InvalidCredentialsError):
            await service.login("alice", "wrong")

    async def test_login_user_not_found(self, service: AuthService) -> None:
        with pytest.raises(InvalidCredentialsError):
            await service.login("ghost", "password123")

    async def test_login_rejects_disabled_user(
        self, service: AuthService, uow: FakeUow
    ) -> None:
        _make_user(uow.auth_repo, username="alice", password="password123", status=0)
        with pytest.raises(InvalidCredentialsError):
            await service.login("alice", "password123")


class TestRefreshAndGetUser:
    async def test_refresh_success(
        self, service: AuthService, uow: FakeUow
    ) -> None:
        _make_user(uow.auth_repo, username="alice")
        uow.auth_repo._roles["u-1"] = [("EMPLOYEE", "r-1")]
        tokens = service._create_tokens("u-1", ["EMPLOYEE"])
        refreshed = await service.refresh(tokens["refresh_token"])
        assert "access_token" in refreshed

    async def test_refresh_rejects_disabled_user(
        self, service: AuthService, uow: FakeUow
    ) -> None:
        _make_user(uow.auth_repo, username="alice", status=0)
        tokens = service._create_tokens("u-1", ["EMPLOYEE"])
        with pytest.raises(InvalidTokenError):
            await service.refresh(tokens["refresh_token"])

    async def test_refresh_rejects_access_token(
        self, service: AuthService, uow: FakeUow
    ) -> None:
        _make_user(uow.auth_repo, username="alice")
        tokens = service._create_tokens("u-1", ["EMPLOYEE"])
        with pytest.raises(InvalidTokenError, match="Invalid token type"):
            await service.refresh(tokens["access_token"])

    async def test_refresh_rejects_revoked_token(
        self, service: AuthService, uow: FakeUow, revocation: FakeRevocation
    ) -> None:
        _make_user(uow.auth_repo, username="alice")
        tokens = service._create_tokens("u-1", ["EMPLOYEE"])
        from jose import jwt as jose_jwt

        payload = jose_jwt.decode(
            tokens["refresh_token"], settings.JWT_SECRET_KEY, algorithms=[settings.JWT_ALGORITHM]
        )
        revocation.revoked.add(payload["jti"])
        with pytest.raises(InvalidTokenError, match="revoked"):
            await service.refresh(tokens["refresh_token"])

    async def test_get_current_user_returns_dto(
        self, service: AuthService, uow: FakeUow
    ) -> None:
        _make_user(uow.auth_repo, username="alice")
        tokens = service._create_tokens("u-1", ["EMPLOYEE"])
        user = await service.get_current_user(tokens["access_token"])
        assert isinstance(user, UserDTO)
        assert user.id == "u-1"

    async def test_get_current_user_invalid_token(self, service: AuthService) -> None:
        with pytest.raises((InvalidTokenError, TokenExpiredError)):
            await service.get_current_user("garbage")

    async def test_get_current_user_rejects_refresh_token_as_bearer(
        self, service: AuthService, uow: FakeUow
    ) -> None:
        _make_user(uow.auth_repo, username="alice")
        tokens = service._create_tokens("u-1", ["EMPLOYEE"])
        with pytest.raises(InvalidTokenError, match="Invalid token type"):
            await service.get_current_user(tokens["refresh_token"])

    async def test_get_current_user_rejects_disabled(
        self, service: AuthService, uow: FakeUow
    ) -> None:
        _make_user(uow.auth_repo, username="alice", status=0)
        tokens = service._create_tokens("u-1", ["EMPLOYEE"])
        with pytest.raises(InvalidTokenError, match="not active"):
            await service.get_current_user(tokens["access_token"])

    async def test_get_current_user_revoked_fail_closed(
        self, service: AuthService, uow: FakeUow, revocation: FakeRevocation
    ) -> None:
        _make_user(uow.auth_repo, username="alice")
        tokens = service._create_tokens("u-1", ["EMPLOYEE"])
        revocation.check_raises = True  # store outage -> fail closed
        with pytest.raises(InvalidTokenError, match="revoked"):
            await service.get_current_user(tokens["access_token"])


class TestSecurityContext:
    async def test_build_context_resolves_through_ports(
        self, service: AuthService, uow: FakeUow
    ) -> None:
        _make_user(uow.auth_repo, user_id="u-9", department_id="dept-x")
        uow.auth_repo._roles["u-9"] = [("EMPLOYEE", "r-1")]
        uow.auth_repo._permissions["u-9"] = ["document:read"]
        uow.document_query.accessible = ["d1", "d2"]
        ctx = await service.build_security_context("u-9")
        assert ctx.user_id == "u-9"
        assert ctx.department_id == "dept-x"
        assert ctx.roles == ("EMPLOYEE",)
        assert ctx.permissions == ("document:read",)
        assert ctx.accessible_document_ids == ("d1", "d2")
        assert ctx.is_admin is False

    async def test_build_context_admin_no_doc_query(
        self, service: AuthService, uow: FakeUow
    ) -> None:
        _make_user(uow.auth_repo, user_id="admin-1")
        uow.auth_repo._roles["admin-1"] = [("ADMIN", "r-admin")]
        uow.document_query.accessible = ["should-not-be-consulted"]
        ctx = await service.build_security_context("admin-1")
        assert ctx.is_admin is True
        # admins bypass the ACL lookup entirely -> empty snapshot
        assert ctx.accessible_document_ids == ()


class TestAccessControl:
    @staticmethod
    def _catalog(repo: FakeAuthRepo) -> None:
        repo.roles_catalog = [
            RoleDTO(id="role-admin", code="ADMIN", name="Admin"),
            RoleDTO(id="role-user", code="USER", name="User"),
        ]
        repo.permissions_catalog = [
            PermissionDTO(id="perm-read", code="document:read", name="Read")
        ]
        repo.departments_catalog = [
            DepartmentDTO(id="dept-engineering", name="Engineering")
        ]

    async def test_admin_updates_user_roles_department_and_status(
        self, service: AuthService, uow: FakeUow
    ) -> None:
        self._catalog(uow.auth_repo)
        _make_user(uow.auth_repo, user_id="admin-1", username="admin")
        _make_user(uow.auth_repo, user_id="user-1", username="employee")
        updated = await service.update_user_access(
            actor_id="admin-1",
            target_user_id="user-1",
            role_ids=["role-user"],
            department_id="dept-engineering",
            status=USER_STATUS_ACTIVE,
        )
        assert updated.department_id == "dept-engineering"
        assert await uow.auth_repo.get_user_roles("user-1") == ["USER"]

    async def test_admin_cannot_remove_own_admin_role(
        self, service: AuthService, uow: FakeUow
    ) -> None:
        self._catalog(uow.auth_repo)
        _make_user(uow.auth_repo, user_id="admin-1", username="admin")
        with pytest.raises(AccessControlError, match="cannot disable themselves"):
            await service.update_user_access(
                actor_id="admin-1",
                target_user_id="admin-1",
                role_ids=["role-user"],
                department_id="dept-engineering",
                status=USER_STATUS_ACTIVE,
            )

    async def test_role_permissions_are_replaced(
        self, service: AuthService, uow: FakeUow
    ) -> None:
        self._catalog(uow.auth_repo)
        role = await service.update_role_permissions(
            role_id="role-user", permission_ids=["perm-read"]
        )
        assert role.permission_ids == ("perm-read",)


class TestLogout:
    async def test_logout_revokes_both_tokens(
        self, service: AuthService, uow: FakeUow, revocation: FakeRevocation
    ) -> None:
        _make_user(uow.auth_repo, username="alice")
        tokens = service._create_tokens("u-1", ["EMPLOYEE"])
        user_id, unrevoked = await service.logout(
            tokens["access_token"], tokens["refresh_token"]
        )
        assert user_id == "u-1"
        assert unrevoked == []
        assert len(revocation.revoked) == 2

    async def test_logout_reports_unrevoked_when_store_fails(
        self, service: AuthService, uow: FakeUow, revocation: FakeRevocation
    ) -> None:
        _make_user(uow.auth_repo, username="alice")
        tokens = service._create_tokens("u-1", ["EMPLOYEE"])
        revocation.revoke_fails = True
        _user_id, unrevoked = await service.logout(
            tokens["access_token"], tokens["refresh_token"]
        )
        assert len(unrevoked) == 2


class TestInjectableClockAndIds:
    async def test_create_tokens_uses_injected_clock_and_ids(
        self, service: AuthService, clock: FakeClock, ids: FakeIds
    ) -> None:
        from jose import jwt as jose_jwt

        tokens = service._create_tokens("u-1", ["EMPLOYEE"])
        access_payload = jose_jwt.decode(
            tokens["access_token"], settings.JWT_SECRET_KEY, algorithms=[settings.JWT_ALGORITHM]
        )
        # IDs come from the deterministic FakeIds generator.
        assert access_payload["jti"] == "id-1"
        # ``exp`` is anchored on the injected clock, not wall time.
        expected_exp = int(
            (clock.now().timestamp()) + settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES * 60
        )
        assert int(access_payload["exp"]) == expected_exp
