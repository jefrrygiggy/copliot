"""Integration tests for Auth API — tests full HTTP flow against test database."""

import pytest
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
    async def test_refresh_success(self, client: AsyncClient) -> None:
        # Register + login
        await client.post(
            "/api/v1/auth/register",
            json={"username": "refreshuser", "email": "refresh@example.com", "password": "password123"},
        )
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "refreshuser", "password": "password123"},
        )
        refresh_token = login_resp.json()["refresh_token"]

        # Refresh
        response = await client.post(
            "/api/v1/auth/refresh",
            json={"refresh_token": refresh_token},
        )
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

    async def test_get_me_no_token(self, client: AsyncClient) -> None:
        response = await client.get("/api/v1/users/me")
        assert response.status_code in (401, 403)  # No auth header → 401 or 403

    async def test_get_me_invalid_token(self, client: AsyncClient) -> None:
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": "Bearer invalid_token"},
        )
        assert response.status_code == 401
