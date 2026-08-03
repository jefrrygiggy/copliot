"""Auth boundary security tests (requirement 1, 7, 8).

Covers:
  * refresh token used as bearer -> 401 (unit + API integration)
  * disabled user -> 401 at login / refresh / get_current_user
  * revoked token rejected at the boundary
  * cross-user chat session / message / feedback access -> consistent 404
  * logout with Redis down reports unrevoked_jtis (never silently succeeds)
  * (req 8) error responses carry no token fragments / secrets

These tests rely only on AuthService + the FastAPI app (shared conftest
overrides get_db with an in-memory SQLite session). No external infra.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from copilot.application.auth.service import USER_STATUS_ACTIVE, AuthService, _hash_password
from copilot.dependencies import get_db, get_uow
from copilot.domain.auth.exceptions import InvalidTokenError
from copilot.domain.chat.exceptions import SessionNotFoundError
from copilot.infrastructure.database.models.base import Base
from copilot.infrastructure.database.models.chat import ChatMessageModel, ChatSessionModel
from copilot.infrastructure.database.models.user import UserModel
from copilot.infrastructure.database.unit_of_work import SqlAlchemyUnitOfWork
from copilot.main import app

# A separate engine so these tests can seed users/sessions without colliding
# with the shared autouse schema setup. We still reuse the app's get_db
# override wired to the shared test_session_factory in conftest.
_BOUNDARY_ENGINE = create_async_engine("sqlite+aiosqlite://")
_BOUNDARY_FACTORY = async_sessionmaker(_BOUNDARY_ENGINE, class_=AsyncSession, expire_on_commit=False)


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _seed_user(db: AsyncSession, username: str, *, status: int = USER_STATUS_ACTIVE) -> UserModel:
    user = UserModel(
        id=str(uuid4()),
        username=username,
        email=f"{username}@example.com",
        password_hash=_hash_password("password123"),
        status=status,
    )
    db.add(user)
    await db.flush()
    return user


async def _seed_session(db: AsyncSession, user_id: str, title: str = "t") -> ChatSessionModel:
    session = ChatSessionModel(id=str(uuid4()), user_id=user_id, title=title)
    db.add(session)
    await db.flush()
    msg = ChatMessageModel(
        id=str(uuid4()),
        session_id=str(session.id),
        role="assistant",
        content="hello",
    )
    db.add(msg)
    await db.flush()
    return session


class TestRefreshAsBearerRejected:
    """A refresh token must never authenticate an API call."""

    async def test_refresh_token_rejected_at_get_current_user_unit(
        self,
    ) -> None:
        db = AsyncMock()
        service = AuthService(db)
        user = UserModel(
            id=str(uuid4()),
            username="u",
            email="u@e.com",
            password_hash=_hash_password("p"),
            status=USER_STATUS_ACTIVE,
        )
        service.repo.get_user_by_id = AsyncMock(return_value=user)
        tokens = service._create_tokens(str(user.id), ["EMPLOYEE"])

        with pytest.raises(InvalidTokenError, match="Invalid token type"):
            await service.get_current_user(tokens["refresh_token"])

    async def test_refresh_token_as_bearer_returns_401_via_api(self) -> None:
        """End-to-end: refresh token in Authorization header -> 401."""
        async with _BOUNDARY_ENGINE.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with _BOUNDARY_FACTORY() as db:
            user = await _seed_user(db, "boundaryuser")
            await db.commit()
            service = AuthService(db)
            tokens = service._create_tokens(str(user.id), ["EMPLOYEE"])

        async def _override() -> Any:
            async with _BOUNDARY_FACTORY() as s:
                yield s

        app.dependency_overrides[get_db] = _override
        try:
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                # /api/v1/users/me requires auth; refresh token must be rejected.
                resp = await ac.get("/api/v1/users/me", headers=_bearer(tokens["refresh_token"]))
            assert resp.status_code == 401
        finally:
            app.dependency_overrides.pop(get_db, None)
            async with _BOUNDARY_ENGINE.begin() as conn:
                await conn.run_sync(Base.metadata.drop_all)


class TestDisabledUserRejected:
    """Disabled / soft-deleted users are rejected everywhere."""

    async def test_disabled_user_login_unit(self) -> None:
        from copilot.domain.auth.exceptions import InvalidCredentialsError

        db = AsyncMock()
        service = AuthService(db)
        user = UserModel(
            id=str(uuid4()),
            username="d",
            email="d@e.com",
            password_hash=_hash_password("password123"),
            status=0,  # disabled
        )
        service.repo.get_user_by_username = AsyncMock(return_value=user)
        with pytest.raises(InvalidCredentialsError):
            await service.login("d", "password123")

    async def test_disabled_user_refresh_unit(self) -> None:
        db = AsyncMock()
        service = AuthService(db)
        user = UserModel(
            id=str(uuid4()),
            username="d",
            email="d@e.com",
            password_hash=_hash_password("p"),
            status=0,
        )
        service.repo.get_user_by_id = AsyncMock(return_value=user)
        tokens = service._create_tokens(str(user.id), ["EMPLOYEE"])
        with pytest.raises(InvalidTokenError):
            await service.refresh(tokens["refresh_token"])

    async def test_disabled_user_get_current_user_unit(self) -> None:
        db = AsyncMock()
        service = AuthService(db)
        user = UserModel(
            id=str(uuid4()),
            username="d",
            email="d@e.com",
            password_hash=_hash_password("p"),
            status=0,
        )
        service.repo.get_user_by_id = AsyncMock(return_value=user)
        tokens = service._create_tokens(str(user.id), ["EMPLOYEE"])
        with pytest.raises(InvalidTokenError, match="not active"):
            await service.get_current_user(tokens["access_token"])

    async def test_disabled_user_api_returns_401(self) -> None:
        async with _BOUNDARY_ENGINE.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with _BOUNDARY_FACTORY() as db:
            user = await _seed_user(db, "disabledapi", status=0)
            await db.commit()
            service = AuthService(db)
            tokens = service._create_tokens(str(user.id), ["EMPLOYEE"])

        async def _override() -> Any:
            async with _BOUNDARY_FACTORY() as s:
                yield s

        app.dependency_overrides[get_db] = _override
        try:
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                resp = await ac.get("/api/v1/users/me", headers=_bearer(tokens["access_token"]))
            assert resp.status_code == 401
        finally:
            app.dependency_overrides.pop(get_db, None)
            async with _BOUNDARY_ENGINE.begin() as conn:
                await conn.run_sync(Base.metadata.drop_all)


class TestRevocation:
    async def test_revoked_token_rejected(self) -> None:
        db = AsyncMock()
        service = AuthService(db)
        user = UserModel(
            id=str(uuid4()),
            username="r",
            email="r@e.com",
            password_hash=_hash_password("p"),
            status=USER_STATUS_ACTIVE,
        )
        service.repo.get_user_by_id = AsyncMock(return_value=user)
        service._is_revoked = AsyncMock(return_value=True)
        tokens = service._create_tokens(str(user.id), ["EMPLOYEE"])
        with pytest.raises(InvalidTokenError, match="revoked"):
            await service.get_current_user(tokens["access_token"])

    async def test_is_revoked_fails_closed_when_redis_unreachable(self) -> None:
        """When the blacklist store is unreachable, the safe default is revoked=True."""
        db = AsyncMock()
        service = AuthService(db)
        with patch(
            "copilot.infrastructure.redis.client.redis_client.is_token_revoked",
            side_effect=RuntimeError("redis down"),
        ):
            assert await service._is_revoked("some-jti") is True


class TestLogoutFailureExplicit:
    """Logout never silently succeeds when revocation cannot be persisted."""

    async def test_logout_reports_unrevoked_jtis_when_redis_down(self) -> None:
        db = AsyncMock()
        service = AuthService(db)
        user = UserModel(
            id=str(uuid4()),
            username="l",
            email="l@e.com",
            password_hash=_hash_password("p"),
            status=USER_STATUS_ACTIVE,
        )
        service._revoke = AsyncMock(return_value=False)  # Redis unavailable
        tokens = service._create_tokens(str(user.id), ["EMPLOYEE"])

        user_id, unrevoked = await service.logout(tokens["access_token"], tokens["refresh_token"])
        assert user_id == str(user.id)
        # Both jtis could not be persisted -> reported as still live (not hidden).
        assert len(unrevoked) == 2
        # fully_revoked is implicitly False because there are unrevoked jtis.
        assert unrevoked  # truthy => NOT fully revoked

    async def test_logout_fully_revoked_when_redis_up(self) -> None:
        db = AsyncMock()
        service = AuthService(db)
        user = UserModel(
            id=str(uuid4()),
            username="l",
            email="l@e.com",
            password_hash=_hash_password("p"),
            status=USER_STATUS_ACTIVE,
        )
        service._revoke = AsyncMock(return_value=True)
        tokens = service._create_tokens(str(user.id), ["EMPLOYEE"])

        _user_id, unrevoked = await service.logout(tokens["access_token"], tokens["refresh_token"])
        assert unrevoked == []


class TestCrossUserIsolation:
    """User A cannot read user B's session / messages / feedback -> 404, not 403."""

    async def test_cross_user_session_returns_404(self) -> None:
        async with _BOUNDARY_ENGINE.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with _BOUNDARY_FACTORY() as db:
            owner = await _seed_user(db, "owner_a")
            intruder = await _seed_user(db, "intruder_b")
            session = await _seed_session(db, str(owner.id), "private")
            await db.commit()

            service_a = AuthService(db)
            tokens_a = service_a._create_tokens(str(owner.id), ["EMPLOYEE"])
            service_b = AuthService(db)
            tokens_b = service_b._create_tokens(str(intruder.id), ["EMPLOYEE"])

            from copilot.application.chat.service import ChatService

            chat = ChatService(db)
            # Owner can access.
            got = await chat.get_session_for_user(str(session.id), str(owner.id))
            assert str(got.id) == str(session.id)
            # Intruder gets the same NotFound as a truly missing session.
            with pytest.raises(SessionNotFoundError):
                await chat.get_session_for_user(str(session.id), str(intruder.id))
            # A genuinely missing id also raises NotFound (existence not leaked).
            with pytest.raises(SessionNotFoundError):
                await chat.get_session_for_user(str(uuid4()), str(intruder.id))

        async with _BOUNDARY_ENGINE.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        # keep tokens referenced so linters don't complain
        assert tokens_a and tokens_b

    async def test_cross_user_session_messages_api_returns_404(self) -> None:
        async with _BOUNDARY_ENGINE.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with _BOUNDARY_FACTORY() as db:
            owner = await _seed_user(db, "msgowner")
            intruder = await _seed_user(db, "msgintruder")
            session = await _seed_session(db, str(owner.id), "private")
            await db.commit()
            tokens_owner = AuthService(db)._create_tokens(str(owner.id), ["EMPLOYEE"])
            tokens_intruder = AuthService(db)._create_tokens(str(intruder.id), ["EMPLOYEE"])
            session_id = str(session.id)

        async def _override_db() -> Any:
            async with _BOUNDARY_FACTORY() as s:
                yield s

        async def _override_uow() -> Any:
            async with SqlAlchemyUnitOfWork(_BOUNDARY_FACTORY) as uow:
                yield uow

        # Chat endpoints now consume get_uow (owner-scoped UoW wiring). The
        # boundary-seeded session lives in _BOUNDARY_FACTORY, so override
        # get_uow to a UoW backed by that factory; get_db stays overridden for
        # the auth/user endpoints that still use it.
        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[get_uow] = _override_uow
        try:
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                # Owner can read messages.
                ok = await ac.get(
                    f"/api/v1/chat/sessions/{session_id}/messages",
                    headers=_bearer(tokens_owner["access_token"]),
                )
                assert ok.status_code == 200
                # Intruder -> 404 (existence not leaked, NOT 403).
                denied = await ac.get(
                    f"/api/v1/chat/sessions/{session_id}/messages",
                    headers=_bearer(tokens_intruder["access_token"]),
                )
                assert denied.status_code == 404
        finally:
            app.dependency_overrides.pop(get_db, None)
            app.dependency_overrides.pop(get_uow, None)
            async with _BOUNDARY_ENGINE.begin() as conn:
                await conn.run_sync(Base.metadata.drop_all)

    async def test_cross_user_feedback_api_returns_404(self) -> None:
        async with _BOUNDARY_ENGINE.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with _BOUNDARY_FACTORY() as db:
            owner = await _seed_user(db, "fbowner")
            intruder = await _seed_user(db, "fbintruder")
            session = await _seed_session(db, str(owner.id), "private")
            # locate the seeded assistant message id
            from sqlalchemy import select

            res = await db.execute(
                select(ChatMessageModel).where(ChatMessageModel.session_id == str(session.id))
            )
            msg = res.scalars().first()
            assert msg is not None
            message_id = str(msg.id)
            await db.commit()
            tokens_intruder = AuthService(db)._create_tokens(str(intruder.id), ["EMPLOYEE"])

        async def _override_db() -> Any:
            async with _BOUNDARY_FACTORY() as s:
                yield s

        async def _override_uow() -> Any:
            async with SqlAlchemyUnitOfWork(_BOUNDARY_FACTORY) as uow:
                yield uow

        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[get_uow] = _override_uow
        try:
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                resp = await ac.post(
                    f"/api/v1/chat/messages/{message_id}/feedback",
                    headers=_bearer(tokens_intruder["access_token"]),
                    json={"sentiment": "positive"},
                )
                assert resp.status_code == 404
        finally:
            app.dependency_overrides.pop(get_db, None)
            app.dependency_overrides.pop(get_uow, None)
            async with _BOUNDARY_ENGINE.begin() as conn:
                await conn.run_sync(Base.metadata.drop_all)

    async def test_cross_user_rag_trace_returns_404(self) -> None:
        """A RAG trace owned by another user returns a consistent 404 (req 3).

        The trace detail endpoint must never reveal whether a trace exists to
        a non-owner: an intruder hitting the owner's trace id gets the same
        404 as a genuinely missing trace id. Admins / observability holders
        (``can_observe()``) still see it.
        """
        from copilot.domain.auth.value_objects import SecurityContext
        from copilot.interfaces.users.router import get_security_context
        from copilot.rag.tracing import _TRACE_STORE, RAGTrace

        owner_id = "owner-trace-user"
        intruder_id = "intruder-trace-user"
        trace = RAGTrace(
            trace_id="trace-owner-123",
            user_id=owner_id,
            session_id="sess-1",
            question="q",
            engine="rag",
        )
        _TRACE_STORE[trace.trace_id] = trace
        try:
            async with _BOUNDARY_ENGINE.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)

            intruder_ctx = SecurityContext(user_id=intruder_id, is_admin=False)
            owner_ctx = SecurityContext(user_id=owner_id, is_admin=False)
            admin_ctx = SecurityContext(user_id="admin", is_admin=True)

            async def _override_uow() -> Any:
                async with SqlAlchemyUnitOfWork(_BOUNDARY_FACTORY) as uow:
                    yield uow

            def _ctx_for(ctx: SecurityContext) -> Any:
                async def _override() -> SecurityContext:
                    return ctx

                return _override

            app.dependency_overrides[get_uow] = _override_uow

            # Intruder -> 404 (existence not leaked, NOT 403).
            app.dependency_overrides[get_security_context] = _ctx_for(intruder_ctx)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                intruder_resp = await ac.get(
                    "/api/v1/rag/traces/trace-owner-123"
                )
            assert intruder_resp.status_code == 404
            assert intruder_resp.status_code != 403

            # Owner -> 200 (sees their own trace).
            app.dependency_overrides[get_security_context] = _ctx_for(owner_ctx)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                owner_resp = await ac.get(
                    "/api/v1/rag/traces/trace-owner-123"
                )
            assert owner_resp.status_code == 200
            assert owner_resp.json()["trace"]["trace_id"] == "trace-owner-123"

            # Admin -> 200 (observability bypass).
            app.dependency_overrides[get_security_context] = _ctx_for(admin_ctx)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                admin_resp = await ac.get(
                    "/api/v1/rag/traces/trace-owner-123"
                )
            assert admin_resp.status_code == 200

            # A genuinely missing trace id returns the same 404 (no existence
            # leak distinction between missing and foreign).
            app.dependency_overrides[get_security_context] = _ctx_for(intruder_ctx)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                missing_resp = await ac.get(
                    "/api/v1/rag/traces/does-not-exist-999"
                )
            assert missing_resp.status_code == 404
        finally:
            app.dependency_overrides.pop(get_uow, None)
            app.dependency_overrides.pop(get_security_context, None)
            _TRACE_STORE.pop(trace.trace_id, None)
            async with _BOUNDARY_ENGINE.begin() as conn:
                await conn.run_sync(Base.metadata.drop_all)


class TestErrorResponsesSanitized:
    """(req 8) 401 responses must not echo the token or stack traces."""

    async def test_invalid_token_response_has_no_token_fragment(self) -> None:
        async with _BOUNDARY_ENGINE.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with _BOUNDARY_FACTORY() as db:
            await _seed_user(db, "sanuser")
            await db.commit()

        async def _override() -> Any:
            async with _BOUNDARY_FACTORY() as s:
                yield s

        secret_token = "eyJhbGciOiJIUzI1NiJ9.SUPERSECRETVALUE.payload"
        app.dependency_overrides[get_db] = _override
        try:
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                resp = await ac.get("/api/v1/users/me", headers=_bearer(secret_token))
            assert resp.status_code == 401
            body = resp.text
            # The raw token / secret must never appear in the error body.
            assert "SUPERSECRETVALUE" not in body
            assert secret_token not in body
            # No stack traces leaked.
            assert "Traceback" not in body
        finally:
            app.dependency_overrides.pop(get_db, None)
            async with _BOUNDARY_ENGINE.begin() as conn:
                await conn.run_sync(Base.metadata.drop_all)
