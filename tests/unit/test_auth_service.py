"""Unit tests for AuthService — tests business logic with mocked repository."""

from unittest.mock import AsyncMock
from uuid import uuid4

import bcrypt
import pytest

from copilot.application.auth.service import AuthService, _hash_password, _verify_password
from copilot.domain.auth.exceptions import (
    InvalidCredentialsError,
    InvalidTokenError,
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

        result = await service.refresh(tokens["refresh_token"])
        assert "access_token" in result
        assert "refresh_token" in result

    async def test_refresh_invalid_token(self, service: AuthService) -> None:
        with pytest.raises(InvalidTokenError):
            await service.refresh("invalid_token_string")

    async def test_refresh_uses_access_token(self, service: AuthService, sample_user: UserModel) -> None:
        tokens = service._create_tokens(str(sample_user.id), ["EMPLOYEE"])
        # Access token should not be accepted for refresh
        with pytest.raises(InvalidTokenError, match="Invalid token type"):
            await service.refresh(tokens["access_token"])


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

    async def test_token_contains_roles(self, service: AuthService, sample_user: UserModel) -> None:
        tokens = service._create_tokens(str(sample_user.id), ["ADMIN", "EMPLOYEE"])

        from jose import jwt as jose_jwt

        from copilot.config import settings

        payload = jose_jwt.decode(tokens["access_token"], settings.JWT_SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])
        assert payload["roles"] == ["ADMIN", "EMPLOYEE"]
        assert payload["type"] == "access"
