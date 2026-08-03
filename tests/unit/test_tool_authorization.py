"""Tool authorization tests (requirement 6).

Verifies the ToolExecutor contract:
  * missing required_permission on the SecurityContext -> denied WITHOUT executing
  * HIGH-risk tool with no persisted approval -> denied (deny-by-default)
  * HIGH-risk tool WITH an allow approval -> allowed
  * low-risk tool the principal is authorized for -> happy path allowed
  * admin implicitly holds required_permission (but NOT approval bypass)

ToolExecutor (src/copilot/agent/executor.py) enforces:
  execute(tool_name, parameters, *, ctx: SecurityContext) -> ToolResult
  - required_permission missing on ctx -> ToolResult(error="Permission denied")
  - risk_level==HIGH without a persisted allow verdict -> denied (deny-by-default)
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from copilot.agent.executor import ToolExecutor
from copilot.agent.tools.base import RiskLevel, ToolResult, ToolSpec
from copilot.domain.auth.value_objects import SecurityContext
from copilot.infrastructure.database.models.base import Base

# ---------------------------------------------------------------------------
# In-memory SQLite session factory seam for the ToolExecutor.
#
# The executor opens ONE async session per tool invocation (the audit row and
# the tool's write share that transaction). Production wires the real
# module-level ``async_session_factory`` (Postgres); the happy-path tests below
# inject this in-memory SQLite factory so the audit write (and HIGH-risk
# approval lookups) are exercised WITHOUT Postgres. The deny tests short-
# circuit before any session is opened, so they keep using ``ToolExecutor()``.
# ---------------------------------------------------------------------------
_ENGINE = create_async_engine("sqlite+aiosqlite://", echo=False)
_SESSION = async_sessionmaker(_ENGINE, class_=AsyncSession, expire_on_commit=False)


@pytest_asyncio.fixture(autouse=True)
async def _setup_schema() -> Any:
    """Create the schema once before each test, drop after (autouse)."""
    async with _ENGINE.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with _ENGINE.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


def _executor_with_session() -> ToolExecutor:
    """A ToolExecutor whose audit/approval session is in-memory SQLite."""
    return ToolExecutor(session_factory=_SESSION)


def _ctx(
    user_id: str = "user-1", *, permissions: tuple[str, ...] = (), is_admin: bool = False
) -> SecurityContext:
    return SecurityContext(user_id=user_id, permissions=permissions, is_admin=is_admin)


class _ToolExecutedHolder:
    """Tracks whether the most recently registered fake tool actually ran."""
    executed: bool = False


def _register_tool(
    monkeypatch: pytest.MonkeyPatch, spec: ToolSpec, result: ToolResult | None = None
) -> None:
    """Register a fake tool with the given spec into the ToolRegistry."""
    from copilot.agent.tools import registry as registry_mod
    from copilot.agent.tools.base import BaseTool

    class _FakeTool(BaseTool):  # type: ignore[misc]
        async def execute(self, **kwargs: Any) -> ToolResult:  # noqa: D401
            _ToolExecutedHolder.executed = True
            return result or ToolResult(success=True, data=kwargs)

    tool = _FakeTool()
    tool.spec = spec
    _ToolExecutedHolder.executed = False
    monkeypatch.setitem(registry_mod.ToolRegistry._tools, spec.name, tool)


class TestToolPermissionDenied:
    async def test_missing_permission_denies_without_executing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spec = ToolSpec(
            name="doc_admin_delete",
            description="delete a document",
            required_permission="document:delete",
            risk_level=RiskLevel.LOW,
        )
        _register_tool(monkeypatch, spec, ToolResult(success=True))
        executor = ToolExecutor()

        ctx = _ctx(permissions=("document:read",))  # lacks document:delete

        result = await executor.execute(spec.name, {"doc_id": "d1"}, ctx=ctx)
        assert result.success is False
        assert result.error is not None
        assert "denied" in result.error.lower() or "permission" in result.error.lower()
        # The underlying tool must NOT have run.
        assert _ToolExecutedHolder.executed is False


class TestHighRiskApproval:
    async def test_high_risk_no_approval_denied(self, monkeypatch: pytest.MonkeyPatch) -> None:
        spec = ToolSpec(
            name="bulk_purge",
            description="purge many docs",
            required_permission=None,
            risk_level=RiskLevel.HIGH,
        )
        _register_tool(monkeypatch, spec, ToolResult(success=True))
        executor = ToolExecutor()

        # Default deny: no persisted approval record.
        with patch.object(executor, "_check_approval", new=AsyncMock(return_value=False)):
            result = await executor.execute(spec.name, {"x": 1}, ctx=_ctx())
        assert result.success is False
        assert "approval" in (result.error or "").lower() or "denied" in (result.error or "").lower()
        assert _ToolExecutedHolder.executed is False

    async def test_high_risk_with_approval_allowed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        spec = ToolSpec(
            name="bulk_purge",
            description="purge many docs",
            required_permission=None,
            risk_level=RiskLevel.HIGH,
        )
        _register_tool(monkeypatch, spec, ToolResult(success=True, data={"purged": 5}))
        executor = _executor_with_session()

        with patch.object(executor, "_check_approval", new=AsyncMock(return_value=True)):
            result = await executor.execute(spec.name, {"x": 1}, ctx=_ctx())
        assert result.success is True
        assert _ToolExecutedHolder.executed is True

    async def test_default_check_approval_is_deny(self) -> None:
        """_check_approval MUST return False (deny) when no record exists."""
        executor = ToolExecutor()
        verdict = await executor._check_approval("some_tool", {"a": 1}, "user-1")
        assert verdict is False

    async def test_high_risk_admin_still_needs_approval(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Being an admin does NOT bypass HIGH-risk approval (admins are approvers)."""
        spec = ToolSpec(
            name="bulk_purge",
            description="purge many docs",
            required_permission=None,
            risk_level=RiskLevel.HIGH,
        )
        _register_tool(monkeypatch, spec, ToolResult(success=True))
        executor = ToolExecutor()
        with patch.object(executor, "_check_approval", new=AsyncMock(return_value=False)):
            result = await executor.execute(spec.name, {"x": 1}, ctx=_ctx(is_admin=True))
        assert result.success is False
        assert _ToolExecutedHolder.executed is False


class TestHappyPathAllowed:
    async def test_authorized_low_risk_executes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        spec = ToolSpec(
            name="doc_search",
            description="search docs",
            required_permission="document:read",
            risk_level=RiskLevel.LOW,
        )
        _register_tool(monkeypatch, spec, ToolResult(success=True, data={"hits": 1}))
        executor = _executor_with_session()
        ctx = _ctx(permissions=("document:read",))

        result = await executor.execute(spec.name, {"q": "policy"}, ctx=ctx)
        assert result.success is True
        assert _ToolExecutedHolder.executed is True

    async def test_admin_implicit_permission_allowed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spec = ToolSpec(
            name="doc_search",
            description="search docs",
            required_permission="document:read",
            risk_level=RiskLevel.LOW,
        )
        _register_tool(monkeypatch, spec, ToolResult(success=True))
        executor = _executor_with_session()
        ctx = _ctx(is_admin=True)  # admin implicitly holds all permissions

        result = await executor.execute(spec.name, {"q": "x"}, ctx=ctx)
        assert result.success is True

    async def test_missing_context_is_denied(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """No SecurityContext and no user_id -> denied, never auto-approved."""
        spec = ToolSpec(
            name="doc_search",
            description="search docs",
            required_permission=None,
            risk_level=RiskLevel.LOW,
        )
        _register_tool(monkeypatch, spec, ToolResult(success=True))
        executor = ToolExecutor()

        result = await executor.execute(spec.name, {"q": "x"})
        assert result.success is False
        assert _ToolExecutedHolder.executed is False


class TestApprovalService:
    """ApprovalService deny-by-default + explicit allow/deny contract."""

    async def test_no_decision_is_none(self) -> None:
        """Empty in-memory store -> None (executor treats as deny)."""
        from copilot.application.agent.approval_service import ApprovalService

        service = ApprovalService(session=None)
        assert await service.get_decision("t", "u", "h") is None

    async def test_record_then_get_allow(self) -> None:
        from copilot.application.agent.approval_service import ApprovalService

        service = ApprovalService(session=None)
        decision = await service.record_decision(
            "bulk_purge", "u1", "h1", "allow", approver_id="admin-1"
        )
        assert decision.verdict == "allow"
        got = await service.get_decision("bulk_purge", "u1", "h1")
        assert got is not None and got.verdict == "allow"

    async def test_record_deny_overrides_allow_on_same_key(self) -> None:
        from copilot.application.agent.approval_service import ApprovalService

        service = ApprovalService(session=None)
        await service.record_decision("t", "u", "h", "allow", approver_id="a")
        await service.record_decision("t", "u", "h", "deny", approver_id="a")
        got = await service.get_decision("t", "u", "h")
        assert got is not None and got.verdict == "deny"

    async def test_different_param_hash_is_separate_decision(self) -> None:
        """An approval for one param set cannot authorize a different one."""
        from copilot.application.agent.approval_service import ApprovalService

        service = ApprovalService(session=None)
        await service.record_decision("t", "u", "h1", "allow", approver_id="a")
        assert await service.get_decision("t", "u", "h2") is None

    async def test_compute_param_hash_stable_and_order_independent(self) -> None:
        from copilot.application.agent.approval_service import compute_param_hash

        h1 = compute_param_hash({"a": 1, "b": 2})
        h2 = compute_param_hash({"b": 2, "a": 1})
        assert h1 == h2
        assert len(h1) == 16
        assert compute_param_hash({"a": 1, "b": 3}) != h1

    async def test_invalid_verdict_rejected(self) -> None:
        from copilot.application.agent.approval_service import ApprovalService

        service = ApprovalService(session=None)
        with pytest.raises(ValueError):
            await service.record_decision("t", "u", "h", "maybe", approver_id="a")


class TestExecutorWiredToApprovalService:
    """End-to-end: HIGH-risk tool allowed only when ApprovalService holds allow."""

    async def test_high_risk_allowed_via_injected_allow(self, monkeypatch) -> None:
        from copilot.application.agent.approval_service import ApprovalService

        spec = ToolSpec(
            name="bulk_purge",
            description="purge",
            required_permission=None,
            risk_level=RiskLevel.HIGH,
        )
        _register_tool(monkeypatch, spec, ToolResult(success=True, data={"ok": 1}))
        executor = _executor_with_session()

        service = ApprovalService(session=None)
        await service.record_decision(
            "bulk_purge", "user-1", compute_param_hash_for({"x": 1}),
            "allow", approver_id="admin-1",
        )
        executor._approval_service_factory = service  # type: ignore[assignment]

        result = await executor.execute(spec.name, {"x": 1}, ctx=_ctx())
        assert result.success is True
        assert _ToolExecutedHolder.executed is True

    async def test_high_risk_denied_via_injected_deny(self, monkeypatch) -> None:
        from copilot.application.agent.approval_service import ApprovalService

        spec = ToolSpec(
            name="bulk_purge",
            description="purge",
            required_permission=None,
            risk_level=RiskLevel.HIGH,
        )
        _register_tool(monkeypatch, spec, ToolResult(success=True))
        executor = _executor_with_session()

        service = ApprovalService(session=None)
        await service.record_decision(
            "bulk_purge", "user-1", compute_param_hash_for({"x": 1}),
            "deny", approver_id="admin-1",
        )
        executor._approval_service_factory = service  # type: ignore[assignment]

        result = await executor.execute(spec.name, {"x": 1}, ctx=_ctx())
        assert result.success is False
        assert _ToolExecutedHolder.executed is False


class TestActionExecutorDenyByDefault:
    """action_executor must deny when no SecurityContext is in state metadata."""

    async def test_missing_security_context_denies(self, monkeypatch) -> None:
        from copilot.agent.tools import registry as registry_mod
        from copilot.agent.tools.base import BaseTool
        from copilot.rag.nodes.action_executor import ActionExecutorNode

        class _DenyCapturingTool(BaseTool):  # type: ignore[misc]
            spec = ToolSpec(
                name="captured_tool",
                description="captured",
                required_permission="document:admin",
                risk_level=RiskLevel.LOW,
            )

            async def execute(self, **kwargs: Any) -> ToolResult:
                return ToolResult(success=True, data={"ran": True})

        monkeypatch.setitem(registry_mod.ToolRegistry._tools, "captured_tool", _DenyCapturingTool())

        node = ActionExecutorNode()
        with patch.object(node, "llm") as mock_llm:
            mock_llm.ainvoke = AsyncMock(
                return_value=_mock_llm_response(
                    '{"tool_name": "captured_tool", "parameters": {}}'
                )
            )
            # No metadata.security_context -> executor degrades to deny-by-default.
            result = await node({"question": "do thing", "user_id": "u1"})

        assert result["answer"] is not None
        # The action result records the denial, not a successful execution.
        assert result["action_result"] == {"error": "Permission denied"}

    async def test_with_security_context_executes(self, monkeypatch) -> None:
        """When state metadata carries a valid SecurityContext, tools run."""
        from copilot.agent.tools import registry as registry_mod
        from copilot.agent.tools.base import BaseTool
        from copilot.rag.nodes.action_executor import ActionExecutorNode

        class _CapturingTool(BaseTool):  # type: ignore[misc]
            spec = ToolSpec(
                name="captured_tool2",
                description="captured",
                required_permission="document:read",
                risk_level=RiskLevel.LOW,
            )

            async def execute(self, **kwargs: Any) -> ToolResult:
                return ToolResult(success=True, data={"ran": True})

        monkeypatch.setitem(
            registry_mod.ToolRegistry._tools, "captured_tool2", _CapturingTool()
        )

        node = ActionExecutorNode()
        # The node's ToolExecutor opens a real Postgres session for the audit
        # row. Inject the in-memory SQLite factory so the audit write runs
        # without infrastructure (the S2 executor session seam).
        node.executor._session_factory = _SESSION  # type: ignore[attr-defined]
        with patch.object(node, "llm") as mock_llm:
            mock_llm.ainvoke = AsyncMock(
                return_value=_mock_llm_response(
                    '{"tool_name": "captured_tool2", "parameters": {}}'
                )
            )
            result = await node({
                "question": "list docs",
                "user_id": "u1",
                "metadata": {
                    "security_context": {
                        "user_id": "u1",
                        "permissions": ("document:read",),
                    }
                },
            })

        assert result["action_result"] == {"ran": True}


def compute_param_hash_for(parameters: dict) -> str:
    from copilot.application.agent.approval_service import compute_param_hash
    return compute_param_hash(parameters)


def _mock_llm_response(text: str):
    from unittest.mock import MagicMock
    resp = MagicMock()
    resp.content = text
    return resp
