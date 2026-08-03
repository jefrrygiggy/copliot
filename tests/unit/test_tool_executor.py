"""Unit tests for ToolExecutor (phase 2 regression: transaction ownership).

The phase-2 contract for the MCP :class:`ToolExecutor`:

* The executor owns ONE DB session per tool invocation. It commits on success
  and rolls back on failure. Tools accept the executor's ``session`` and
  ``ctx`` as keyword args and MUST NOT open/commit their own session.
* The actor identity comes exclusively from the authenticated
  :class:`SecurityContext` ``ctx``. No ``mcp-user`` literal may appear as an
  audited actor. Missing identity (``ctx is None`` and no ``user_id``) is
  denied outright.
* Audit is recorded in the SAME transaction as the write (audit-before-write
  for write tools). A successful write + audit commit atomically; a mid-tool
  service failure rolls back BOTH the write and the audit row (no partial
  commit).

External infra (Postgres) is faked via a patched ``async_session_factory``;
no real network.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.agent.executor import ToolExecutor, get_executor
from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.domain.auth.value_objects import SecurityContext
from copilot.domain.document.exceptions import PublishError


def _ctx(
    user_id: str = "real-user-42", *, permissions: tuple[str, ...] = (), is_admin: bool = False
) -> SecurityContext:
    return SecurityContext(user_id=user_id, permissions=permissions, is_admin=is_admin)


class _FakeSession:
    """A minimal async-session double that records commit/rollback/close.

    Also a context manager (the executor opens it with ``async with``). It
    exposes ``add``/``flush`` so AuditLogService.record can call them.
    """

    def __init__(self) -> None:
        self.committed: bool = False
        self.rolled_back: bool = False
        self.closed: bool = False
        self.added: list[Any] = []
        self.flushed: bool = False
        self.execute = AsyncMock()

    async def __aenter__(self) -> _FakeSession:
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.closed = True

    def add(self, obj: Any) -> None:
        self.added.append(obj)

    async def flush(self) -> None:
        self.flushed = True

    async def commit(self) -> None:
        self.committed = True

    async def rollback(self) -> None:
        self.rolled_back = True

    async def close(self) -> None:
        self.closed = True


def _patch_session_factory(fake: _FakeSession):
    """Patch the executor's async_session_factory to return ``fake``.

    The executor uses ``async_session_factory()`` (a call, not a context
    manager) and then drives ``await session.commit()`` / ``rollback()``
    itself, closing in ``finally``. We patch the factory to return our fake.
    """
    return patch("copilot.agent.executor.async_session_factory", return_value=fake)


# --------------------------------------------------------------------------- #
# Mock tools
# --------------------------------------------------------------------------- #


class MockLowRiskTool(BaseTool):
    spec = ToolSpec(
        name="mock_low_risk",
        description="A low risk mock tool",
        parameters={"value": {"type": "string"}},
        risk_level=RiskLevel.LOW,
    )

    def __init__(self) -> None:
        self.received_ctx: SecurityContext | None = None
        self.received_session: Any = None
        self.received_kwargs: dict[str, Any] = {}

    async def execute(self, **kwargs: Any) -> ToolResult:
        self.received_ctx = kwargs.get("ctx")
        self.received_session = kwargs.get("session")
        self.received_kwargs = kwargs
        return ToolResult(success=True, data={"executed": True, "value": kwargs.get("value")})


class MockHighRiskTool(BaseTool):
    spec = ToolSpec(
        name="mock_high_risk",
        description="A high risk mock tool",
        parameters={"secret": {"type": "string"}},
        risk_level=RiskLevel.HIGH,
    )

    async def execute(self, **kwargs: Any) -> ToolResult:
        return ToolResult(success=True, data={"executed": True, "secret": "***"})


class MockFailingTool(BaseTool):
    """A write tool whose service raises a typed DocumentError mid-tool."""

    spec = ToolSpec(
        name="mock_failing",
        description="A failing mock tool",
        parameters={},
        risk_level=RiskLevel.MEDIUM,  # a write-level risk
    )

    async def execute(self, **kwargs: Any) -> ToolResult:
        raise PublishError("downstream publish failed", retryable=True)


class MockFailingToolUnexpected(BaseTool):
    """A write tool that raises an unexpected (non-DocumentError) exception."""

    spec = ToolSpec(
        name="mock_failing_unexpected",
        description="A tool that raises unexpectedly",
        parameters={},
        risk_level=RiskLevel.MEDIUM,
    )

    async def execute(self, **kwargs: Any) -> ToolResult:
        raise RuntimeError("boom")


def _register(tool: BaseTool) -> None:
    """Register a tool instance directly into the registry."""
    from copilot.agent.tools.registry import ToolRegistry

    ToolRegistry._tools[tool.spec.name] = tool


# --------------------------------------------------------------------------- #
# Existing executor behavioural tests (preserved)
# --------------------------------------------------------------------------- #


class TestToolExecutor:
    @pytest.fixture
    def executor(self) -> ToolExecutor:
        return ToolExecutor()

    async def test_execute_low_risk_tool_success(self, executor: ToolExecutor) -> None:
        tool = MockLowRiskTool()
        _register(tool)
        fake = _FakeSession()
        with _patch_session_factory(fake), patch(
            "copilot.agent.executor.AuditLogService"
        ) as mock_audit_cls:
            mock_audit = MagicMock()
            mock_audit.record = AsyncMock()
            mock_audit_cls.return_value = mock_audit

            result = await executor.execute(
                tool_name="mock_low_risk", parameters={"value": "test"}, ctx=_ctx()
            )

        assert result.success is True
        assert result.data["executed"] is True
        assert result.data["value"] == "test"

    async def test_execute_tool_not_found(self, executor: ToolExecutor) -> None:
        with patch("copilot.agent.executor.ToolRegistry") as mock_registry:
            mock_registry.get = MagicMock(return_value=None)
            result = await executor.execute(
                tool_name="nonexistent_tool", parameters={}, ctx=_ctx()
            )
        assert result.success is False
        assert "not found" in (result.error or "")

    async def test_execute_high_risk_tool_requires_approval(self, executor: ToolExecutor) -> None:
        tool = MockHighRiskTool()
        _register(tool)
        with patch.object(executor, "_check_approval", return_value=False) as mock_check:
            result = await executor.execute(
                tool_name="mock_high_risk", parameters={}, ctx=_ctx()
            )
        assert result.success is False
        assert "Approval required" in (result.error or "")
        assert result.metadata.get("pending_approval") is True
        mock_check.assert_called_once()

    async def test_execute_high_risk_tool_approved(self, executor: ToolExecutor) -> None:
        tool = MockHighRiskTool()
        _register(tool)
        fake = _FakeSession()
        with _patch_session_factory(fake), patch.object(
            executor, "_check_approval", return_value=True
        ), patch("copilot.agent.executor.AuditLogService") as mock_audit_cls:
            mock_audit = MagicMock()
            mock_audit.record = AsyncMock()
            mock_audit_cls.return_value = mock_audit
            result = await executor.execute(
                tool_name="mock_high_risk", parameters={}, ctx=_ctx()
            )
        assert result.success is True

    async def test_execute_failing_tool_returns_error(self, executor: ToolExecutor) -> None:
        tool = MockFailingTool()
        _register(tool)
        fake = _FakeSession()
        with _patch_session_factory(fake), patch(
            "copilot.agent.executor.AuditLogService"
        ) as mock_audit_cls:
            mock_audit = MagicMock()
            mock_audit.record = AsyncMock()
            mock_audit_cls.return_value = mock_audit
            result = await executor.execute(
                tool_name="mock_failing", parameters={}, ctx=_ctx()
            )
        assert result.success is False
        assert "failed" in (result.error or "").lower()

    async def test_check_approval_defaults_to_deny(self, executor: ToolExecutor) -> None:
        """_check_approval MUST default to deny when no persisted approval exists."""
        result = await executor._check_approval("tool", {}, "user")
        assert result is False


# --------------------------------------------------------------------------- #
# Phase 2: transaction ownership + real actor
# --------------------------------------------------------------------------- #


class TestExecutorTransactionOwnership:
    """Commit on success, rollback on failure; audit + write share one tx."""

    async def test_success_commits_audit_and_write(self) -> None:
        tool = MockLowRiskTool()
        _register(tool)
        fake = _FakeSession()
        executor = ToolExecutor()
        ctx = _ctx(user_id="real-user-42", permissions=("document:write",))

        recorded_actor: dict[str, Any] = {}

        class _AuditSvc:
            def __init__(self, session: AsyncSession) -> None:
                self.session = session

            async def record(self, **kw: Any) -> Any:
                recorded_actor.update(kw)
                # Simulate the audit row being added to the session.
                self.session.add(MagicMock())
                await self.session.flush()
                return MagicMock()

        with _patch_session_factory(fake), patch(
            "copilot.agent.executor.AuditLogService", _AuditSvc
        ):
            result = await executor.execute(
                tool_name="mock_low_risk", parameters={"value": "v"}, ctx=ctx
            )

        assert result.success is True
        # The transaction was committed exactly once.
        assert fake.committed is True
        assert fake.rolled_back is False
        # The executor forwarded its session + ctx to the tool.
        assert tool.received_session is fake
        assert tool.received_ctx is ctx

    async def test_service_failure_rolls_back_audit_and_write(self) -> None:
        """A mid-tool DocumentError rolls back BOTH write and audit (no partial)."""
        tool = MockFailingTool()  # raises PublishError (retryable)
        _register(tool)
        fake = _FakeSession()
        executor = ToolExecutor()
        ctx = _ctx(user_id="real-user-42", permissions=("document:write",))

        audit_rows: list[Any] = []

        class _AuditSvc:
            def __init__(self, session: AsyncSession) -> None:
                self.session = session

            async def record(self, **kw: Any) -> Any:
                row = MagicMock()
                audit_rows.append(row)
                self.session.add(row)
                await self.session.flush()
                return row

        with _patch_session_factory(fake), patch(
            "copilot.agent.executor.AuditLogService", _AuditSvc
        ):
            result = await executor.execute(
                tool_name="mock_failing", parameters={}, ctx=ctx
            )

        assert result.success is False
        # Failure MUST roll back (audit + write never committed).
        assert fake.rolled_back is True
        assert fake.committed is False
        # The retryability flag is surfaced from the typed error.
        assert result.metadata.get("retryable") is True
        assert result.metadata.get("error_type") == "PublishError"

    async def test_unexpected_failure_rolls_back_non_retryable(self) -> None:
        tool = MockFailingToolUnexpected()
        _register(tool)
        fake = _FakeSession()
        executor = ToolExecutor()
        ctx = _ctx(permissions=("document:write",))

        class _AuditSvc:
            def __init__(self, session: AsyncSession) -> None:
                self.session = session

            async def record(self, **kw: Any) -> Any:
                self.session.add(MagicMock())
                await self.session.flush()
                return MagicMock()

        with _patch_session_factory(fake), patch(
            "copilot.agent.executor.AuditLogService", _AuditSvc
        ):
            result = await executor.execute(
                tool_name="mock_failing_unexpected", parameters={}, ctx=ctx
            )

        assert result.success is False
        assert fake.rolled_back is True
        assert fake.committed is False
        assert result.metadata.get("retryable") is False

    async def test_read_tool_audit_failure_is_best_effort(self) -> None:
        """For a LOW-risk (read) tool, an audit-store failure is best-effort:
        the executor tolerates it (logs) and still runs the tool + commits.
        The contract reserves surfacing for durable writes (MEDIUM/HIGH)."""
        tool = MockLowRiskTool()
        _register(tool)
        fake = _FakeSession()
        executor = ToolExecutor()
        ctx = _ctx(permissions=("document:write",))

        class _AuditSvc:
            def __init__(self, session: AsyncSession) -> None:
                self.session = session

            async def record(self, **kw: Any) -> Any:
                raise RuntimeError("audit store down")

        with _patch_session_factory(fake), patch(
            "copilot.agent.executor.AuditLogService", _AuditSvc
        ):
            result = await executor.execute(
                tool_name="mock_low_risk", parameters={"value": "v"}, ctx=ctx
            )

        # LOW is read-only: audit failure is tolerated; the tool still runs.
        assert result.success is True
        assert fake.committed is True


class TestExecutorWriteRiskAuditSurface:
    """For MEDIUM/HIGH (write) tools, audit failure MUST surface -> rollback."""

    async def test_write_tool_audit_failure_rolls_back(self) -> None:
        class _WriteTool(BaseTool):
            spec = ToolSpec(
                name="write_tool_audit_fail",
                description="a write tool",
                risk_level=RiskLevel.MEDIUM,
            )

            async def execute(self, **kwargs: Any) -> ToolResult:
                return ToolResult(success=True, data={"ok": True})

        _register(_WriteTool())
        fake = _FakeSession()
        executor = ToolExecutor()
        ctx = _ctx(permissions=("document:write",))

        class _AuditSvc:
            def __init__(self, session: AsyncSession) -> None:
                self.session = session

            async def record(self, **kw: Any) -> Any:
                raise RuntimeError("audit store down for write")

        with _patch_session_factory(fake), patch(
            "copilot.agent.executor.AuditLogService", _AuditSvc
        ):
            result = await executor.execute(
                tool_name="write_tool_audit_fail", parameters={}, ctx=ctx
            )

        # Audit failure for a durable write surfaces -> no commit, rolled back.
        assert result.success is False
        assert fake.rolled_back is True
        assert fake.committed is False


class TestExecutorRealActorNoMcpUser:
    """The audit row records the REAL actor id, never 'mcp-user'."""

    async def test_audit_records_real_user_id(self) -> None:
        tool = MockLowRiskTool()
        _register(tool)
        fake = _FakeSession()
        executor = ToolExecutor()
        ctx = _ctx(user_id="real-user-42", permissions=("document:write",))

        recorded: dict[str, Any] = {}

        class _AuditSvc:
            def __init__(self, session: AsyncSession) -> None:
                self.session = session

            async def record(self, action: str, resource_type: str, **kw: Any) -> Any:
                recorded["action"] = action
                recorded["user_id"] = kw.get("user_id")
                self.session.add(MagicMock())
                await self.session.flush()
                return MagicMock()

        with _patch_session_factory(fake), patch(
            "copilot.agent.executor.AuditLogService", _AuditSvc
        ):
            await executor.execute(
                tool_name="mock_low_risk", parameters={"value": "v"}, ctx=ctx
            )

        assert recorded.get("user_id") == "real-user-42"
        assert recorded.get("user_id") != "mcp-user"

    async def test_deny_when_ctx_is_none_and_no_user_id(self) -> None:
        tool = MockLowRiskTool()
        _register(tool)
        executor = ToolExecutor()
        result = await executor.execute("mock_low_risk", {"value": "v"})
        assert result.success is False
        assert "denied" in (result.error or "").lower() or "permission" in (result.error or "").lower()

    async def test_no_mcp_user_string_in_audit_for_any_actor(self) -> None:
        """No audited row may carry the literal 'mcp-user' as its actor."""
        tool = MockLowRiskTool()
        _register(tool)
        fake = _FakeSession()
        executor = ToolExecutor()
        seen_actors: list[Any] = []

        class _AuditSvc:
            def __init__(self, session: AsyncSession) -> None:
                self.session = session

            async def record(self, action: str, resource_type: str, **kw: Any) -> Any:
                seen_actors.append(kw.get("user_id"))
                self.session.add(MagicMock())
                await self.session.flush()
                return MagicMock()

        with _patch_session_factory(fake), patch(
            "copilot.agent.executor.AuditLogService", _AuditSvc
        ):
            await executor.execute(
                "mock_low_risk", {"value": "v"}, ctx=_ctx(user_id="real-user-42")
            )
        assert "mcp-user" not in seen_actors


# --------------------------------------------------------------------------- #
# ToolResult / RiskLevel / ToolSpec / get_executor (preserved)
# --------------------------------------------------------------------------- #


class TestToolResult:
    def test_tool_result_success(self) -> None:
        result = ToolResult(success=True, data={"key": "value"})
        assert result.success is True
        assert result.data["key"] == "value"
        assert result.error is None

    def test_tool_result_failure(self) -> None:
        result = ToolResult(success=False, error="Something went wrong")
        assert result.success is False
        assert result.error == "Something went wrong"
        assert result.data == {}

    def test_tool_result_with_metadata(self) -> None:
        result = ToolResult(
            success=False, error="Approval required", metadata={"pending_approval": True}
        )
        assert result.metadata["pending_approval"] is True

    def test_tool_result_default_values(self) -> None:
        result = ToolResult(success=True)
        assert result.data == {}
        assert result.error is None
        assert result.metadata == {}


class TestRiskLevel:
    def test_risk_level_values(self) -> None:
        assert RiskLevel.LOW.value == "low"
        assert RiskLevel.MEDIUM.value == "medium"
        assert RiskLevel.HIGH.value == "high"


class TestToolSpec:
    def test_tool_spec_creation(self) -> None:
        spec = ToolSpec(
            name="test_tool",
            description="A test tool",
            parameters={"param": {"type": "string"}},
            risk_level=RiskLevel.MEDIUM,
        )
        assert spec.name == "test_tool"
        assert spec.description == "A test tool"
        assert spec.risk_level == RiskLevel.MEDIUM

    def test_tool_spec_default_risk_level(self) -> None:
        spec = ToolSpec(name="test", description="test")
        assert spec.risk_level == RiskLevel.LOW


class TestGetExecutor:
    def test_get_executor_returns_instance(self) -> None:
        assert isinstance(get_executor(), ToolExecutor)

    def test_get_executor_returns_new_instance(self) -> None:
        assert get_executor() is not get_executor()
