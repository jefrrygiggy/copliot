"""Integration tests for Chat API — tests full HTTP flow against test database."""

import pytest
from httpx import AsyncClient


async def _register_and_login(client: AsyncClient, username: str = "chatuser") -> str:
    """Helper: register a user and return access token."""
    await client.post(
        "/api/v1/auth/register",
        json={"username": username, "email": f"{username}@test.com", "password": "password123"},
    )
    login_resp = await client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": "password123"},
    )
    return login_resp.json()["access_token"]


class TestCreateSession:
    async def test_create_session(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "sessuser")
        response = await client.post(
            "/api/v1/chat/sessions",
            json={"title": "Test Chat"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["title"] == "Test Chat"
        assert "id" in data

    async def test_create_session_default_title(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "deftitle")
        response = await client.post(
            "/api/v1/chat/sessions",
            json={},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        assert response.json()["title"] == "New Chat"

    async def test_create_session_requires_auth(self, client: AsyncClient) -> None:
        response = await client.post("/api/v1/chat/sessions", json={"title": "No Auth"})
        assert response.status_code in (401, 403)


class TestListSessions:
    async def test_list_sessions(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "listuser")
        # Create a session first
        await client.post(
            "/api/v1/chat/sessions",
            json={"title": "Session 1"},
            headers={"Authorization": f"Bearer {token}"},
        )
        # List sessions
        response = await client.get(
            "/api/v1/chat/sessions",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) >= 1


class TestGetSession:
    async def test_get_session(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "getuser")
        # Create session
        create_resp = await client.post(
            "/api/v1/chat/sessions",
            json={"title": "Get Me"},
            headers={"Authorization": f"Bearer {token}"},
        )
        session_id = create_resp.json()["id"]

        # Get session
        response = await client.get(
            f"/api/v1/chat/sessions/{session_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        assert response.json()["title"] == "Get Me"

    async def test_get_session_not_found(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "notfounduser")
        response = await client.get(
            "/api/v1/chat/sessions/nonexistent-id",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 404


class TestChat:
    async def test_chat_sends_message(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "chatmsguser")
        # Create session
        create_resp = await client.post(
            "/api/v1/chat/sessions",
            json={"title": "Chat Test"},
            headers={"Authorization": f"Bearer {token}"},
        )
        session_id = create_resp.json()["id"]

        # Send message
        response = await client.post(
            "/api/v1/chat/chat",
            json={"session_id": session_id, "message": "你好"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "message_id" in data
        assert "content" in data
        assert data["session_id"] == session_id


class TestStreamChat:
    async def test_stream_chat(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "streamuser")
        # Create session
        create_resp = await client.post(
            "/api/v1/chat/sessions",
            json={"title": "Stream Test"},
            headers={"Authorization": f"Bearer {token}"},
        )
        session_id = create_resp.json()["id"]

        # Stream chat
        response = await client.post(
            "/api/v1/chat/chat/stream",
            json={"session_id": session_id, "message": "你好"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        assert "text/event-stream" in response.headers.get("content-type", "")
