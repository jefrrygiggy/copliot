"""Integration tests for Chat API — tests full HTTP flow against test database."""

from httpx import AsyncClient


class TestFeedbackPersistence:
    async def test_negative_feedback_is_persisted_and_gap_is_idempotent(self, client: AsyncClient, db_session) -> None:
        from datetime import UTC, datetime, timedelta
        from uuid import uuid4

        from sqlalchemy import func, select

        from copilot.infrastructure.database.models.chat import ChatMessageModel
        from copilot.infrastructure.database.models.knowledge_gap import (
            KnowledgeGapModel,
            KnowledgeGapOccurrenceModel,
        )

        token = await _register_and_login(client, "feedback_user")
        session = await client.post(
            "/api/v1/chat/sessions",
            json={"title": "feedback"},
            headers={"Authorization": f"Bearer {token}"},
        )
        session_id = session.json()["id"]
        now = datetime.now(UTC).replace(tzinfo=None)
        user_message = ChatMessageModel(
            id=str(uuid4()),
            session_id=session_id,
            role="user",
            content="预算是多少？",
            token_count=0,
            created_at=now,
            updated_at=now,
        )
        assistant_message = ChatMessageModel(
            id=str(uuid4()),
            session_id=session_id,
            role="assistant",
            content="不知道",
            token_count=0,
            created_at=now + timedelta(milliseconds=1),
            updated_at=now,
        )
        db_session.add_all([user_message, assistant_message])
        await db_session.commit()

        for expected_gap_created in (True, False):
            response = await client.post(
                f"/api/v1/chat/messages/{assistant_message.id}/feedback",
                json={"sentiment": "negative", "reason": "incorrect"},
                headers={"Authorization": f"Bearer {token}"},
            )
            assert response.status_code == 200, response.text
            assert response.json()["gap_created"] is expected_gap_created

        count = (await db_session.execute(select(func.count()).select_from(KnowledgeGapModel))).scalar_one()
        assert count == 1
        occurrence = (await db_session.execute(select(KnowledgeGapOccurrenceModel))).scalar_one()
        assert occurrence.reason == "incorrect"
        assert occurrence.question == "预算是多少？"
        assert occurrence.answer_snapshot == "不知道"
        assert occurrence.source_id == assistant_message.id
        history = await client.get(
            f"/api/v1/chat/sessions/{session_id}/messages",
            headers={"Authorization": f"Bearer {token}"},
        )
        assistant = next(item for item in history.json() if item["role"] == "assistant")
        assert assistant["feedback"] == "negative"
        assert assistant["feedback_reason"] == "incorrect"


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


class TestDeleteSession:
    async def test_delete_owned_session(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "deleteuser")
        create_resp = await client.post(
            "/api/v1/chat/sessions",
            json={"title": "Temporary regression session"},
            headers={"Authorization": f"Bearer {token}"},
        )
        session_id = create_resp.json()["id"]

        response = await client.delete(
            f"/api/v1/chat/sessions/{session_id}",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 204
        get_response = await client.get(
            f"/api/v1/chat/sessions/{session_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert get_response.status_code == 404

    async def test_delete_cross_user_session_is_not_found(self, client: AsyncClient) -> None:
        token_a = await _register_and_login(client, "deleteownera")
        token_b = await _register_and_login(client, "deleteownerb")
        create_resp = await client.post(
            "/api/v1/chat/sessions",
            json={"title": "A private session"},
            headers={"Authorization": f"Bearer {token_a}"},
        )

        response = await client.delete(
            f"/api/v1/chat/sessions/{create_resp.json()['id']}",
            headers={"Authorization": f"Bearer {token_b}"},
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

        messages = await client.get(
            f"/api/v1/chat/sessions/{session_id}/messages",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert [item["role"] for item in messages.json()] == ["user", "assistant"]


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


class TestCrossUserIsolation:
    """User A must not be able to read or write user B's chat resources.

    Cross-user access returns a consistent 404 so resource existence is not
    leaked (requirement 2).
    """

    async def _two_users_with_session(self, client: AsyncClient):
        token_a = await _register_and_login(client, "usera")
        token_b = await _register_and_login(client, "userb")
        create_resp = await client.post(
            "/api/v1/chat/sessions",
            json={"title": "A's private session"},
            headers={"Authorization": f"Bearer {token_a}"},
        )
        session_id = create_resp.json()["id"]
        return token_a, token_b, session_id

    async def test_user_b_cannot_get_user_a_session(self, client: AsyncClient) -> None:
        _ta, token_b, session_id = await self._two_users_with_session(client)
        resp = await client.get(
            f"/api/v1/chat/sessions/{session_id}",
            headers={"Authorization": f"Bearer {token_b}"},
        )
        assert resp.status_code == 404

    async def test_user_b_cannot_list_user_a_messages(self, client: AsyncClient) -> None:
        _ta, token_b, session_id = await self._two_users_with_session(client)
        resp = await client.get(
            f"/api/v1/chat/sessions/{session_id}/messages",
            headers={"Authorization": f"Bearer {token_b}"},
        )
        assert resp.status_code == 404

    async def test_user_b_cannot_chat_into_user_a_session(self, client: AsyncClient) -> None:
        _ta, token_b, session_id = await self._two_users_with_session(client)
        resp = await client.post(
            "/api/v1/chat/chat",
            json={"session_id": session_id, "message": "intrusion"},
            headers={"Authorization": f"Bearer {token_b}"},
        )
        assert resp.status_code == 404

    async def test_user_b_cannot_stream_into_user_a_session(self, client: AsyncClient) -> None:
        _ta, token_b, session_id = await self._two_users_with_session(client)
        resp = await client.post(
            "/api/v1/chat/chat/stream",
            json={"session_id": session_id, "message": "intrusion"},
            headers={"Authorization": f"Bearer {token_b}"},
        )
        assert resp.status_code == 404

    async def test_user_b_cannot_feedback_user_a_message(self, client: AsyncClient) -> None:
        token_a, token_b, session_id = await self._two_users_with_session(client)
        # User A sends a message -> creates an assistant message
        chat_resp = await client.post(
            "/api/v1/chat/chat",
            json={"session_id": session_id, "message": "hello"},
            headers={"Authorization": f"Bearer {token_a}"},
        )
        message_id = chat_resp.json()["message_id"]
        # User B tries to leave feedback on A's message -> 404
        resp = await client.post(
            f"/api/v1/chat/messages/{message_id}/feedback",
            json={"sentiment": "positive"},
            headers={"Authorization": f"Bearer {token_b}"},
        )
        assert resp.status_code == 404

    async def test_nonexistent_session_returns_404(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "nfuser")
        resp = await client.get(
            "/api/v1/chat/sessions/does-not-exist",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 404


class TestSessionStrategy:
    """Per-session RAG retrieval strategy persistence."""

    async def test_create_session_with_strategy(self, client: AsyncClient) -> None:
        """POST /chat/sessions accepts an optional strategy and persists it."""
        token = await _register_and_login(client, "stratuser")
        resp = await client.post(
            "/api/v1/chat/sessions",
            headers={"Authorization": f"Bearer {token}"},
            json={"title": "research", "strategy": "deep_research"},
        )
        assert resp.status_code == 200
        assert resp.json()["strategy"] == "deep_research"

    async def test_update_session_strategy_returns_204(self, client: AsyncClient) -> None:
        """PUT /chat/sessions/{id}/strategy returns 204 and the change is visible in /chat/sessions."""
        token = await _register_and_login(client, "upduser")
        create = await client.post(
            "/api/v1/chat/sessions",
            headers={"Authorization": f"Bearer {token}"},
            json={"title": "t"},
        )
        sid = create.json()["id"]
        resp = await client.put(
            f"/api/v1/chat/sessions/{sid}/strategy",
            headers={"Authorization": f"Bearer {token}"},
            json={"strategy": "fast_faq"},
        )
        assert resp.status_code == 204
        list_resp = await client.get(
            "/api/v1/chat/sessions",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert list_resp.json()[0]["strategy"] == "fast_faq"

    async def test_clear_session_strategy(self, client: AsyncClient) -> None:
        """Passing null clears the override (orchestrator auto-selects on next RAG call)."""
        token = await _register_and_login(client, "clruser")
        create = await client.post(
            "/api/v1/chat/sessions",
            headers={"Authorization": f"Bearer {token}"},
            json={"title": "t", "strategy": "deep_research"},
        )
        sid = create.json()["id"]
        resp = await client.put(
            f"/api/v1/chat/sessions/{sid}/strategy",
            headers={"Authorization": f"Bearer {token}"},
            json={"strategy": None},
        )
        assert resp.status_code == 204
        list_resp = await client.get(
            "/api/v1/chat/sessions",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert list_resp.json()[0]["strategy"] is None

    async def test_cross_user_strategy_update_returns_404(self, client: AsyncClient) -> None:
        """Cross-user PUT surfaces as 404 (SessionNotFoundError), never 403."""
        token_a = await _register_and_login(client, "ownera")
        token_b = await _register_and_login(client, "ownerb")
        create = await client.post(
            "/api/v1/chat/sessions",
            headers={"Authorization": f"Bearer {token_a}"},
            json={"title": "t"},
        )
        sid = create.json()["id"]
        resp = await client.put(
            f"/api/v1/chat/sessions/{sid}/strategy",
            headers={"Authorization": f"Bearer {token_b}"},
            json={"strategy": "fast_faq"},
        )
        assert resp.status_code == 404
