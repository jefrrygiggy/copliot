"""Integration tests for Auth API — tests full HTTP flow against test database."""

from unittest.mock import AsyncMock

from httpx import AsyncClient


class TestRegister:
    async def test_register_success(self, client: AsyncClient) -> None:
        response = await client.post(
            "/api/v1/auth/register",
            json={"username": "newuser", "email": "new@example.com", "password": "password123"},
        )
        assert response.status_code == 201
        data = response.json()
        assert data["username"] == "newuser"
        assert data["email"] == "new@example.com"
        assert "id" in data

    async def test_register_duplicate_username(self, client: AsyncClient) -> None:
        await client.post(
            "/api/v1/auth/register",
            json={"username": "dupuser", "email": "first@example.com", "password": "password123"},
        )
        response = await client.post(
            "/api/v1/auth/register",
            json={"username": "dupuser", "email": "second@example.com", "password": "password123"},
        )
        assert response.status_code == 400

    async def test_register_invalid_email(self, client: AsyncClient) -> None:
        response = await client.post(
            "/api/v1/auth/register",
            json={"username": "bademail", "email": "not-an-email", "password": "password123"},
        )
        assert response.status_code == 422


class TestLogin:
    async def test_login_success(self, client: AsyncClient) -> None:
        # Register first
        await client.post(
            "/api/v1/auth/register",
            json={"username": "loginuser", "email": "login@example.com", "password": "password123"},
        )
        # Login
        response = await client.post(
            "/api/v1/auth/login",
            json={"username": "loginuser", "password": "password123"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert "refresh_token" in data
        assert data["token_type"] == "bearer"

    async def test_login_wrong_password(self, client: AsyncClient) -> None:
        await client.post(
            "/api/v1/auth/register",
            json={"username": "wrongpw", "email": "wrongpw@example.com", "password": "password123"},
        )
        response = await client.post(
            "/api/v1/auth/login",
            json={"username": "wrongpw", "password": "wrong_password"},
        )
        assert response.status_code == 400

    async def test_login_nonexistent_user(self, client: AsyncClient) -> None:
        response = await client.post(
            "/api/v1/auth/login",
            json={"username": "ghost", "password": "password123"},
        )
        assert response.status_code == 400


class TestTokenRefresh:
    async def test_refresh_success(self, client: AsyncClient, monkeypatch) -> None:
        from copilot.infrastructure.redis.client import redis_client

        monkeypatch.setattr(
            redis_client,
            "is_token_revoked",
            AsyncMock(return_value=False),
        )
        monkeypatch.setattr(redis_client, "revoke_token", AsyncMock(return_value=None))
        # Register + login
        register_resp = await client.post(
            "/api/v1/auth/register",
            json={"username": "refreshuser", "email": "refresh@example.com", "password": "password123"},
        )
        assert register_resp.status_code == 201, register_resp.text
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "refreshuser", "password": "password123"},
        )
        assert login_resp.status_code == 200, login_resp.text

        # Refresh token is HttpOnly-cookie-only; the client cookie jar forwards it.
        response = await client.post("/api/v1/auth/refresh")
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert "refresh_token" in data

    async def test_refresh_invalid_token(self, client: AsyncClient) -> None:
        response = await client.post(
            "/api/v1/auth/refresh",
            json={"refresh_token": "invalid_token"},
        )
        assert response.status_code == 401


class TestUserMe:
    async def test_get_me_success(self, client: AsyncClient) -> None:
        # Register + login
        await client.post(
            "/api/v1/auth/register",
            json={"username": "meuser", "email": "me@example.com", "password": "password123"},
        )
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "meuser", "password": "password123"},
        )
        token = login_resp.json()["access_token"]

        # Get /me
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["username"] == "meuser"
        assert data["email"] == "me@example.com"
        assert data["permissions"] == []

    async def test_get_me_no_token(self, client: AsyncClient) -> None:
        response = await client.get("/api/v1/users/me")
        assert response.status_code in (401, 403)  # No auth header → 401 or 403

    async def test_get_me_invalid_token(self, client: AsyncClient) -> None:
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": "Bearer invalid_token"},
        )
        assert response.status_code == 401


class TestPasswordChange:
    async def test_change_password_invalidates_old_tokens(
        self, client: AsyncClient, monkeypatch
    ) -> None:
        from copilot.infrastructure.redis.client import redis_client

        monkeypatch.setattr(redis_client, "is_token_revoked", AsyncMock(return_value=False))
        await client.post(
            "/api/v1/auth/register",
            json={
                "username": "password_user",
                "email": "password@example.com",
                "password": "password123",
            },
        )
        login = await client.post(
            "/api/v1/auth/login",
            json={"username": "password_user", "password": "password123"},
        )
        old_token = login.json()["access_token"]

        changed = await client.put(
            "/api/v1/users/me/password",
            headers={"Authorization": f"Bearer {old_token}"},
            json={
                "current_password": "password123",
                "new_password": "NewPassword@2026",
                "confirm_password": "NewPassword@2026",
            },
        )
        assert changed.status_code == 204, changed.text

        old_access = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {old_token}"},
        )
        assert old_access.status_code == 401

        old_login = await client.post(
            "/api/v1/auth/login",
            json={"username": "password_user", "password": "password123"},
        )
        assert old_login.status_code == 400
        new_login = await client.post(
            "/api/v1/auth/login",
            json={"username": "password_user", "password": "NewPassword@2026"},
        )
        assert new_login.status_code == 200


class TestRefreshCookieFlow:
    async def test_login_sets_httponly_refresh_cookie(self, client: AsyncClient) -> None:
        """The refresh token is delivered as an HttpOnly cookie, never echoed
        in the login response body (H6)."""
        await client.post(
            "/api/v1/auth/register",
            json={"username": "cookieuser", "email": "cookie@example.com", "password": "password123"},
        )
        resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "cookieuser", "password": "password123"},
        )
        assert resp.status_code == 200
        # refresh_token is cookie-only -> null in the body
        assert resp.json()["refresh_token"] is None
        # the cookie jar carries the refresh token for the next request
        assert client.cookies.get("refresh_token") is not None

    async def test_refresh_without_cookie_rejected(self, client: AsyncClient) -> None:
        """No refresh cookie and no body fallback -> 401 (H6). The endpoint
        reads the cookie exclusively so a JS-readable body surface is absent."""
        resp = await client.post("/api/v1/auth/refresh")
        assert resp.status_code == 401


class TestRegisterGate:
    async def test_register_forbidden_when_disabled(self, client: AsyncClient, monkeypatch) -> None:
        """When ALLOW_SELF_REGISTER is false, public registration is closed
        (H7) - provisioning must go through the admin RBAC endpoint."""
        from copilot.config import settings

        monkeypatch.setattr(settings, "ALLOW_SELF_REGISTER", False)
        resp = await client.post(
            "/api/v1/auth/register",
            json={"username": "closeduser", "email": "closed@example.com", "password": "password123"},
        )
        assert resp.status_code == 403


class TestAdminCreateUser:
    async def test_admin_creates_user(self, client: AsyncClient, db_session) -> None:
        """Admin-only POST /users provisioning (H7)."""
        from sqlalchemy import insert, select

        from copilot.infrastructure.database.models.role import RoleModel
        from copilot.infrastructure.database.models.user import UserModel, user_roles

        # Bootstrap an admin principal: self-register (gate open in tests),
        # grant the ADMIN role directly, then log in.
        await client.post(
            "/api/v1/auth/register",
            json={"username": "provisioner", "email": "prov@example.com", "password": "password123"},
        )
        user = (
            await db_session.execute(select(UserModel).where(UserModel.username == "provisioner"))
        ).scalar_one()
        role = RoleModel(code="ADMIN", name="Administrator")
        db_session.add(role)
        await db_session.flush()
        await db_session.execute(insert(user_roles).values(user_id=user.id, role_id=role.id))
        await db_session.commit()
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "provisioner", "password": "password123"},
        )
        assert login_resp.status_code == 200
        admin_token = login_resp.json()["access_token"]

        resp = await client.post(
            "/api/v1/users/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "username": "created_by_admin",
                "email": "created@example.com",
                "password": "AdminUser@2026",
                "role_ids": [],
                "department_id": None,
                "status": 1,
            },
        )
        assert resp.status_code == 201, resp.text
        data = resp.json()
        assert data["username"] == "created_by_admin"
        assert data["email"] == "created@example.com"

    async def test_non_admin_cannot_create_user(self, client: AsyncClient) -> None:
        """A non-admin authenticated user is forbidden from provisioning (H7)."""
        await client.post(
            "/api/v1/auth/register",
            json={"username": "plainuser", "email": "plain@example.com", "password": "password123"},
        )
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "plainuser", "password": "password123"},
        )
        token = login_resp.json()["access_token"]
        resp = await client.post(
            "/api/v1/users/",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "username": "should_fail",
                "email": "fail@example.com",
                "password": "password123",
                "role_ids": [],
                "department_id": None,
                "status": 1,
            },
        )
        assert resp.status_code == 403
