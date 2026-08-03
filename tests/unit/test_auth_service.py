"""Unit tests for AuthService — tests business logic with mocked repository."""

from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from copilot.application.auth.service import AuthService, _hash_password, _verify_password
from copilot.domain.auth.exceptions import (
    InvalidCredentialsError,
    InvalidTokenError,
    PasswordChangeError,
    TokenExpiredError,
    UserAlreadyExistsError,
)
from copilot.infrastructure.database.models.user import UserModel


@pytest.fixture
def mock_session() -> AsyncMock:
    return AsyncMock()


@pytest.fixture
def service(mock_session: AsyncMock) -> AuthService:
    return AuthService(mock_session)


@pytest.fixture
def sample_user() -> UserModel:
    user_id = uuid4()
    return UserModel(
        id=user_id,
        username="testuser",
        email="test@example.com",
        password_hash=_hash_password("password123"),
        status=1,
    )


class TestPasswordHelpers:
    def test_hash_and_verify(self) -> None:
        hashed = _hash_password("mypassword")
        assert _verify_password("mypassword", hashed) is True
        assert _verify_password("wrongpassword", hashed) is False

    def test_hash_is_bcrypt(self) -> None:
        hashed = _hash_password("test")
        assert hashed.startswith("$2b$")


class TestPasswordChange:
    async def test_change_password_updates_hash_and_version(
        self, service: AuthService, sample_user: UserModel
    ) -> None:
        sample_user.credential_version = 0
        service.repo.get_user_by_id = AsyncMock(return_value=sample_user)
        service.repo.update_password = AsyncMock(return_value=sample_user)

        await service.change_password(
            user_id=str(sample_user.id),
            current_password="password123",
            new_password="NewPassword@2026",
            confirm_password="NewPassword@2026",
        )

        password_hash = service.repo.update_password.await_args.kwargs["password_hash"]
        assert _verify_password("NewPassword@2026", password_hash)

    async def test_change_password_rejects_wrong_current_password(
        self, service: AuthService, sample_user: UserModel
    ) -> None:
        service.repo.get_user_by_id = AsyncMock(return_value=sample_user)
        with pytest.raises(PasswordChangeError, match="Current password"):
            await service.change_password(
                user_id=str(sample_user.id),
                current_password="wrong",
                new_password="NewPassword@2026",
                confirm_password="NewPassword@2026",
            )

    async def test_old_token_rejected_after_credential_version_changes(
        self, service: AuthService, sample_user: UserModel
    ) -> None:
        sample_user.credential_version = 0
        tokens = service._create_tokens(str(sample_user.id), ["EMPLOYEE"], 0)
        sample_user.credential_version = 1
        service.repo.get_user_by_id = AsyncMock(return_value=sample_user)
        service._is_revoked = AsyncMock(return_value=False)

        with pytest.raises(InvalidTokenError, match="Credentials have changed"):
            await service.get_current_user(tokens["access_token"])


class TestRegister:
    async def test_register_success(self, service: AuthService, sample_user: UserModel) -> None:
        service.repo.get_user_by_username = AsyncMock(return_value=None)
        service.repo.get_user_by_email = AsyncMock(return_value=None)
        service.repo.create_user = AsyncMock(return_value=sample_user)

        user = await service.register("testuser", "test@example.com", "password123")
        assert user.username == "testuser"
        assert user.email == "test@example.com"
        service.repo.create_user.assert_called_once()

    async def test_register_duplicate_username(self, service: AuthService, sample_user: UserModel) -> None:
        service.repo.get_user_by_username = AsyncMock(return_value=sample_user)

        with pytest.raises(UserAlreadyExistsError, match="Username already exists"):
            await service.register("testuser", "new@example.com", "password123")

    async def test_register_duplicate_email(self, service: AuthService, sample_user: UserModel) -> None:
        service.repo.get_user_by_username = AsyncMock(return_value=None)
        service.repo.get_user_by_email = AsyncMock(return_value=sample_user)

        with pytest.raises(UserAlreadyExistsError, match="Email already exists"):
            await service.register("newuser", "test@example.com", "password123")


class TestCreateUserByAdmin:
    async def test_create_user_by_admin_success(self, service: AuthService, sample_user: UserModel) -> None:
        """Admin-only provisioning (H7): create the account, then assign
        roles/department/status through the validated ``update_user_access``
        path so role/department existence is checked.
        """
        from copilot.application.auth.dto import RoleDTO

        service.repo.get_user_by_username = AsyncMock(return_value=None)
        service.repo.get_user_by_email = AsyncMock(return_value=None)
        service.repo.create_user = AsyncMock(return_value=sample_user)
        # update_user_access re-reads the target user and the RBAC catalog.
        service.repo.get_user_by_id = AsyncMock(return_value=sample_user)
        service.repo.list_roles = AsyncMock(return_value=[RoleDTO(id="role-1", code="ADMIN", name="Admin")])
        service.repo.list_permissions = AsyncMock(return_value=[])
        service.repo.list_departments = AsyncMock(return_value=[])
        service.repo.update_user_access = AsyncMock(return_value=sample_user)

        user = await service.create_user_by_admin(
            actor_id="admin-actor",
            username="provisioned",
            email="prov@example.com",
            password="AdminUser@2026",
            role_ids=["role-1"],
            department_id=None,
            status=1,
        )
        assert user.id == sample_user.id
        service.repo.create_user.assert_awaited_once()
        service.repo.update_user_access.assert_awaited_once()

    async def test_create_user_by_admin_duplicate_username(
        self, service: AuthService, sample_user: UserModel
    ) -> None:
        service.repo.get_user_by_username = AsyncMock(return_value=sample_user)
        with pytest.raises(UserAlreadyExistsError, match="Username already exists"):
            await service.create_user_by_admin(
                actor_id="admin-actor",
                username="dup",
                email="dup@example.com",
                password="AdminUser@2026",
                role_ids=[],
                department_id=None,
                status=1,
            )


class TestLogin:
    async def test_login_success(self, service: AuthService, sample_user: UserModel) -> None:
        service.repo.get_user_by_username = AsyncMock(return_value=sample_user)
        service.repo.get_user_roles = AsyncMock(return_value=["EMPLOYEE"])

        tokens = await service.login("testuser", "password123")
        assert "access_token" in tokens
        assert "refresh_token" in tokens
        assert tokens["token_type"] == "bearer"

    async def test_login_wrong_password(self, service: AuthService, sample_user: UserModel) -> None:
        service.repo.get_user_by_username = AsyncMock(return_value=sample_user)

        with pytest.raises(InvalidCredentialsError):
            await service.login("testuser", "wrong_password")

    async def test_login_user_not_found(self, service: AuthService) -> None:
        service.repo.get_user_by_username = AsyncMock(return_value=None)

        with pytest.raises(InvalidCredentialsError):
            await service.login("nonexistent", "password123")


class TestRefresh:
    async def test_refresh_success(self, service: AuthService, sample_user: UserModel) -> None:
        tokens = service._create_tokens(str(sample_user.id), ["EMPLOYEE"])
        service.repo.get_user_roles = AsyncMock(return_value=["EMPLOYEE"])
        service.repo.get_user_by_id = AsyncMock(return_value=sample_user)
        revocation = AsyncMock()
        revocation.is_token_revoked.return_value = False
        revocation.revoke_token.return_value = True
        service._revocation = revocation

        result = await service.refresh(tokens["refresh_token"])
        assert "access_token" in result
        assert "refresh_token" in result
        revocation.revoke_token.assert_awaited_once()

    async def test_refresh_rejects_disabled_user(
        self, service: AuthService, sample_user: UserModel
    ) -> None:
        sample_user.status = 0  # disabled
        tokens = service._create_tokens(str(sample_user.id), ["EMPLOYEE"])
        service.repo.get_user_by_id = AsyncMock(return_value=sample_user)

        with pytest.raises(InvalidTokenError):
            await service.refresh(tokens["refresh_token"])

    async def test_refresh_invalid_token(self, service: AuthService) -> None:
        with pytest.raises(InvalidTokenError):
            await service.refresh("invalid_token_string")

    async def test_refresh_uses_access_token(self, service: AuthService, sample_user: UserModel) -> None:
        tokens = service._create_tokens(str(sample_user.id), ["EMPLOYEE"])
        # Access token should not be accepted for refresh
        with pytest.raises(InvalidTokenError, match="Invalid token type"):
            await service.refresh(tokens["access_token"])

    async def test_refresh_reuse_detected(self, service: AuthService, sample_user: UserModel) -> None:
        """A refresh whose jti is already revoked signals reuse/replay of a
        rotated token -> rejected (H5). Rotation revokes the presented refresh
        before issuing a new one, so a revoked jti reappearing means the chain
        was intercepted; refresh must fail-closed instead of re-issuing.
        """
        tokens = service._create_tokens(str(sample_user.id), ["EMPLOYEE"])
        service._is_revoked = AsyncMock(return_value=True)  # jti already revoked
        with pytest.raises(InvalidTokenError, match="revoked"):
            await service.refresh(tokens["refresh_token"])


class TestGetCurrentUser:
    async def test_get_current_user_success(self, service: AuthService, sample_user: UserModel) -> None:
        tokens = service._create_tokens(str(sample_user.id), ["EMPLOYEE"])
        service.repo.get_user_by_id = AsyncMock(return_value=sample_user)

        user = await service.get_current_user(tokens["access_token"])
        assert str(user.id) == str(sample_user.id)

    async def test_get_current_user_invalid_token(self, service: AuthService) -> None:
        with pytest.raises((InvalidTokenError, TokenExpiredError)):
            await service.get_current_user("invalid_token_string")

    async def test_get_current_user_not_found(self, service: AuthService, sample_user: UserModel) -> None:
        tokens = service._create_tokens(str(sample_user.id), ["EMPLOYEE"])
        service.repo.get_user_by_id = AsyncMock(return_value=None)

        with pytest.raises(InvalidTokenError, match="User not found"):
            await service.get_current_user(tokens["access_token"])

    async def test_refresh_token_rejected_as_bearer(
        self, service: AuthService, sample_user: UserModel
    ) -> None:
        """A refresh token must never authenticate an API call (req 7)."""
        tokens = service._create_tokens(str(sample_user.id), ["EMPLOYEE"])
        service.repo.get_user_by_id = AsyncMock(return_value=sample_user)

        with pytest.raises(InvalidTokenError, match="Invalid token type"):
            await service.get_current_user(tokens["refresh_token"])

    async def test_get_current_user_rejects_disabled_user(
        self, service: AuthService, sample_user: UserModel
    ) -> None:
        """A disabled user's access token must not authenticate (req 7)."""
        sample_user.status = 0  # disabled
        tokens = service._create_tokens(str(sample_user.id), ["EMPLOYEE"])
        service.repo.get_user_by_id = AsyncMock(return_value=sample_user)

        with pytest.raises(InvalidTokenError, match="not active"):
            await service.get_current_user(tokens["access_token"])

    async def test_login_rejects_disabled_user(
        self, service: AuthService, sample_user: UserModel
    ) -> None:
        """Disabled accounts cannot log in even with the correct password."""
        sample_user.status = 0
        service.repo.get_user_by_username = AsyncMock(return_value=sample_user)

        with pytest.raises(InvalidCredentialsError):
            await service.login("testuser", "password123")


class TestLogoutRevocation:
    async def test_logout_returns_unrevoked_when_redis_down(
        self, service: AuthService, sample_user: UserModel
    ) -> None:
        """When revocation cannot be persisted, logout reports the live jti."""
        tokens = service._create_tokens(str(sample_user.id), ["EMPLOYEE"])
        service._revoke = AsyncMock(return_value=False)  # Redis unavailable

        user_id, unrevoked = await service.logout(
            tokens["access_token"], tokens["refresh_token"]
        )
        assert user_id == str(sample_user.id)
        # Both jtis could not be written -> reported as still live
        assert len(unrevoked) == 2
        assert user_id is not None

    async def test_logout_fully_revoked_when_redis_up(
        self, service: AuthService, sample_user: UserModel
    ) -> None:
        tokens = service._create_tokens(str(sample_user.id), ["EMPLOYEE"])
        service._revoke = AsyncMock(return_value=True)

        _user_id, unrevoked = await service.logout(
            tokens["access_token"], tokens["refresh_token"]
        )
        assert unrevoked == []

    async def test_revoked_access_token_rejected(
        self, service: AuthService, sample_user: UserModel
    ) -> None:
        """A token whose jti is on the blacklist is rejected at the boundary."""
        tokens = service._create_tokens(str(sample_user.id), ["EMPLOYEE"])
        service.repo.get_user_by_id = AsyncMock(return_value=sample_user)
        service._is_revoked = AsyncMock(return_value=True)

        with pytest.raises(InvalidTokenError, match="revoked"):
            await service.get_current_user(tokens["access_token"])


class TestSecurityContext:
    async def test_security_context_is_immutable(
        self, service: AuthService, sample_user: UserModel
    ) -> None:
        """SecurityContext must be frozen so a request principal can't be mutated."""
        from dataclasses import FrozenInstanceError

        service.repo.get_user_roles = AsyncMock(return_value=["EMPLOYEE"])
        service.repo.get_user_role_ids = AsyncMock(return_value=["role-1"])
        service.repo.get_user_permissions = AsyncMock(return_value=["document:read"])
        service.repo.get_user_department_id = AsyncMock(return_value="dept-1")

        # The service resolves accessible doc ids through its document_query
        # port (``self._uow.document_query`` -> ``self._uow.document_repo``),
        # NOT through the concrete ``DocumentRepository``. Faithful wiring:
        # configure the UoW's document_query port to return the seeded ACL set
        # so the test exercises the real ``build_security_context`` path rather
        # than patching a concrete class the service never imports.
        service._uow.document_query = AsyncMock()  # type: ignore[attr-defined]
        service._uow.document_query.get_accessible_doc_ids = AsyncMock(
            return_value=["doc-1", "doc-2"]
        )
        ctx = await service.build_security_context(sample_user)
        assert ctx.user_id == str(sample_user.id)
        assert ctx.accessible_document_ids == ("doc-1", "doc-2")
        with pytest.raises(FrozenInstanceError):
            ctx.user_id = "tampered"

    async def test_security_context_admin_implicit_permissions(
        self, service: AuthService, sample_user: UserModel
    ) -> None:
        service.repo.get_user_roles = AsyncMock(return_value=["ADMIN"])
        service.repo.get_user_role_ids = AsyncMock(return_value=["role-admin"])
        service.repo.get_user_permissions = AsyncMock(return_value=[])
        service.repo.get_user_department_id = AsyncMock(return_value="mgmt")

        ctx = await service.build_security_context(sample_user)
        assert ctx.is_admin is True
        # Admins implicitly hold every permission (deny-by-default still
        # allows admins through required_permission checks).
        assert ctx.has_permission("document:admin") is True
        assert ctx.has_permission("any:thing") is True

    async def test_acl_fingerprint_differs_for_different_users(
        self, service: AuthService, sample_user: UserModel
    ) -> None:
        """Two ACL scopes must produce different fingerprints (req 4)."""
        from copilot.domain.auth.value_objects import SecurityContext

        ctx_a = SecurityContext(user_id="a", accessible_document_ids=("d1", "d2"))
        ctx_b = SecurityContext(user_id="b", accessible_document_ids=("d1", "d3"))
        ctx_same = SecurityContext(user_id="a", accessible_document_ids=("d2", "d1"))
        assert ctx_a.acl_fingerprint() != ctx_b.acl_fingerprint()
        # Order-independent: same set -> same fingerprint
        assert ctx_a.acl_fingerprint() == ctx_same.acl_fingerprint()

    async def test_token_contains_roles(self, service: AuthService, sample_user: UserModel) -> None:
        tokens = service._create_tokens(str(sample_user.id), ["ADMIN", "EMPLOYEE"])

        from jose import jwt as jose_jwt

        from copilot.config import settings

        payload = jose_jwt.decode(tokens["access_token"], settings.JWT_SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])
        assert payload["roles"] == ["ADMIN", "EMPLOYEE"]
        assert payload["type"] == "access"
