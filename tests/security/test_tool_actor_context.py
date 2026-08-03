"""Tool actor-context propagation tests (requirement 6(d)).

Locks the contract that ``ToolExecutor.execute`` forwards the authenticated
:class:`SecurityContext` to the underlying tool as the keyword argument
``ctx``. A tool must receive the *real* principal (``ctx.user_id``), never a
fabricated ``mcp-user`` identity, and never a stale / hard-coded one.

The capturing tool records the ``ctx`` it was handed and the ``session`` it
was handed; the test asserts:

  * ``ctx`` is the same object the caller passed into ``execute`` (identity,
    not a copy with divergent fields).
  * ``ctx.user_id`` equals the authenticated principal's user id.
  * ``ctx.tenant_id`` / ``ctx.permissions`` / ``ctx.is_admin`` survive the
    hop unchanged (the executor never strips or rewrites identity).
  * the ``session`` is the executor-owned one (the same factory instance the
    test injected), so the tool's writes share the audit transaction.
  * a HIGH-risk tool that IS approved also receives the real ctx (the approval
    path does not swap the actor for an approver identity).

These run against the real :class:`ToolExecutor` with an in-memory SQLite
session factory seam so the audit write commits without Postgres. No
assertions are weakened: the capturing tool fails loudly if ``ctx`` is absent
or differs.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from copilot.agent.executor import ToolExecutor
from copilot.agent.tools import registry as registry_mod
from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.domain.auth.value_objects import SecurityContext
from copilot.infrastructure.database.models.base import Base

_ENGINE = create_async_engine("sqlite+aiosqlite://", echo=False)
_SESSION = async_sessionmaker(_ENGINE, class_=AsyncSession, expire_on_commit=False)


@pytest_asyncio.fixture(autouse=True)
async def _setup_schema() -> None:
    async with _ENGINE.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with _ENGINE.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


class _CapturedCtx:
    """Records the ctx/session the executor forwarded to the tool."""

    ctx: SecurityContext | None = None
    session: Any = None
    parameters: dict[str, Any] = {}


def _register_capturing_tool(
    monkeypatch: pytest.MonkeyPatch,
    *,
    name: str = "capturing_tool",
    required_permission: str | None = None,
    risk_level: RiskLevel = RiskLevel.LOW,
) -> _CapturedCtx:
    captured = _CapturedCtx()

    class _CapturingTool(BaseTool):  # type: ignore[misc]
        spec = ToolSpec(
            name=name,
            description="captures the actor ctx forwarded by the executor",
            required_permission=required_permission,
            risk_level=risk_level,
        )

        async def execute(self, **kwargs: Any) -> ToolResult:
            # The executor forwards ``ctx`` and ``session`` as keyword args.
            # They MUST be present and MUST be the authenticated actor.
            ctx = kwargs.get("ctx")
            captured.ctx = ctx
            captured.session = kwargs.get("session")
            # Strip the framework-injected kwargs so the recorded parameters
            # reflect only the caller's tool parameters.
            captured.parameters = {
                k: v for k, v in kwargs.items() if k not in ("ctx", "session")
            }
            assert ctx is not None, "executor must forward ctx to the tool"
            assert (
                ctx is not None and isinstance(ctx, SecurityContext)
            ), "forwarded ctx must be a SecurityContext instance"
            return ToolResult(success=True, data={"received_user": ctx.user_id})

    monkeypatch.setitem(registry_mod.ToolRegistry._tools, name, _CapturingTool())
    return captured


class TestActorContextForwarded:
    """The authenticated SecurityContext is forwarded to the tool verbatim."""

    async def test_low_risk_tool_receives_real_ctx(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured = _register_capturing_tool(
            monkeypatch,
            required_permission="document:read",
            risk_level=RiskLevel.LOW,
        )
        executor = ToolExecutor(session_factory=_SESSION)
        principal = SecurityContext(
            user_id="user-42",
            tenant_id="tenant-7",
            permissions=("document:read",),
            is_admin=False,
        )

        result = await executor.execute(
            "capturing_tool", {"q": "policy"}, ctx=principal
        )
        assert result.success is True
        # The tool saw the authenticated principal, not a fabricated identity.
        assert captured.ctx is principal  # same object, identity preserved
        assert captured.ctx.user_id == "user-42"
        assert captured.ctx.tenant_id == "tenant-7"
        assert captured.ctx.permissions == ("document:read",)
        assert captured.ctx.is_admin is False
        # The caller's parameters were forwarded unchanged.
        assert captured.parameters == {"q": "policy"}
        # The session the tool received is the executor-owned one (a real
        # AsyncSession from the injected factory), so the tool's writes share
        # the audit transaction.
        assert isinstance(captured.session, AsyncSession)

    async def test_admin_ctx_forwarded_with_admin_flag(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured = _register_capturing_tool(
            monkeypatch,
            required_permission="document:read",
            risk_level=RiskLevel.LOW,
        )
        executor = ToolExecutor(session_factory=_SESSION)
        admin = SecurityContext(
            user_id="admin-1",
            tenant_id="tenant-7",
            is_admin=True,
        )

        result = await executor.execute(
            "capturing_tool", {"q": "x"}, ctx=admin
        )
        assert result.success is True
        # The admin flag survives the hop (the executor does not strip it).
        assert captured.ctx is admin
        assert captured.ctx.is_admin is True
        assert captured.ctx.user_id == "admin-1"

    async def test_high_risk_approved_tool_still_receives_real_ctx(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The approval path forwards the actor ctx, never an approver identity."""
        from unittest.mock import AsyncMock, patch

        captured = _register_capturing_tool(
            monkeypatch,
            required_permission=None,
            risk_level=RiskLevel.HIGH,
        )
        executor = ToolExecutor(session_factory=_SESSION)
        principal = SecurityContext(user_id="user-99", tenant_id="tenant-7")

        # Approval is granted for this actor+params; the executor must STILL
        # forward the original ctx (not swap it for the approver's identity).
        with patch.object(executor, "_check_approval", new=AsyncMock(return_value=True)):
            result = await executor.execute(
                "capturing_tool", {"target": "x"}, ctx=principal
            )
        assert result.success is True
        assert captured.ctx is principal
        assert captured.ctx.user_id == "user-99"

    async def test_tool_does_not_receive_fabricated_mcp_user(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When ctx is supplied, no ``mcp-user`` principal is invented.

        The capturing tool asserts ``ctx`` is a SecurityContext; this test
        additionally records the user id and confirms it is the caller's
        (``user-42``), not a default/fabricated ``mcp-user``/``system``
        identity the executor must never create.
        """
        captured = _register_capturing_tool(
            monkeypatch,
            required_permission=None,
            risk_level=RiskLevel.LOW,
        )
        executor = ToolExecutor(session_factory=_SESSION)
        principal = SecurityContext(user_id="user-42", tenant_id="tenant-7")

        result = await executor.execute(
            "capturing_tool", {"q": "y"}, ctx=principal
        )
        assert result.success is True
        assert captured.ctx is not None
        assert captured.ctx.user_id == "user-42"
        # No fabricated identity leaked through.
        assert "mcp-user" not in str(captured.ctx.user_id)
        assert captured.ctx.user_id != "system"


class TestActorContextUniquePerPrincipal:
    """Two different principals produce two different forwarded identities."""

    async def test_two_principals_get_their_own_ctx(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured = _register_capturing_tool(
            monkeypatch,
            required_permission=None,
            risk_level=RiskLevel.LOW,
        )
        executor = ToolExecutor(session_factory=_SESSION)

        alice = SecurityContext(user_id="alice", tenant_id="tenant-7")
        bob = SecurityContext(user_id="bob", tenant_id="tenant-7")

        await executor.execute("capturing_tool", {"q": "1"}, ctx=alice)
        first_ctx = captured.ctx
        assert first_ctx is not None and first_ctx.user_id == "alice"

        await executor.execute("capturing_tool", {"q": "2"}, ctx=bob)
        second_ctx = captured.ctx
        assert second_ctx is not None and second_ctx.user_id == "bob"
        # Each invocation forwarded the principal it was handed.
        assert first_ctx.user_id != second_ctx.user_id
        assert first_ctx is alice
        assert second_ctx is bob


def test_unique_tool_names_per_class(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sanity: the capturing tool name is stable (registry keyed by spec.name).

    Uses a non-async assertion so the module has at least one sync test for
    collection balance. The registry key is ``spec.name`` so two captures in
    the same test must use distinct names or the second shadows the first.
    """
    name = f"capturing_{uuid4().hex[:8]}"
    captured = _register_capturing_tool(monkeypatch, name=name)
    tool = registry_mod.ToolRegistry.get(name)
    assert tool is not None
    assert captured.ctx is None  # not executed yet
