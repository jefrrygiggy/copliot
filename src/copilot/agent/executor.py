"""Tool executor: the single transaction owner for MCP tool writes.

Authorization is enforced before any tool runs:

1. **Required permission** -- if ``ToolSpec.required_permission`` is set and the
   caller's :class:`SecurityContext` does not hold that permission, execution
   is refused with ``Permission denied`` and the call is never made.
2. **HIGH-risk approval** -- if ``ToolSpec.risk_level == HIGH`` a persisted,
   explicit ``allow`` verdict must exist for ``(tool_name, user_id,
   param_hash)``. Absence of a record is ``deny`` (deny-by-default). Being an
   admin does NOT bypass approval: admins are approvers, not auto-executors.

The caller MUST pass an authenticated :class:`SecurityContext` via ``ctx``.
When ``ctx`` is absent the executor refuses execution (missing identity ==
denied). The executor never invents an ``mcp-user`` principal: the real actor
is ``ctx.user_id`` and that is the id recorded in the audit log.

**Transaction ownership.** The executor opens exactly ONE async DB session per
tool invocation. That session is forwarded to the tool (and through it to the
application service) as the keyword argument ``session``. The audit row is
written to the *same* session so that audit + write commit or roll back
together. Tools MUST NOT open their own sessions or commit internally: the
executor owns ``commit()`` on success and ``rollback()`` on failure.

**Failure surfacing.** Typed :class:`DocumentError` subclasses raised by the
service are mapped to a :class:`ToolResult` carrying
``metadata={'retryable', 'error_type'}`` so callers can distinguish retryable
transient failures (storage/publish) from non-retryable validation failures.
Audit failures during a *write* operation are surfaced (never bare-except
swallowed) because a missing audit trail for a successful write is a
compliance defect.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from copilot.agent.tools.base import RiskLevel, ToolResult, ToolSpec
from copilot.agent.tools.registry import ToolRegistry
from copilot.application.agent.approval_service import ApprovalService, compute_param_hash
from copilot.application.audit.service import AuditLogService
from copilot.domain.auth.value_objects import SecurityContext
from copilot.domain.document.exceptions import DocumentError
from copilot.infrastructure.database.connection import async_session_factory
from copilot.infrastructure.monitoring.metrics import tool_executions_total

#: Type of the session/UoW factory seam. Returns an *open* ``AsyncSession``
#: whose lifecycle the executor owns (commit/rollback/close). Production wires
#: the real module-level ``async_session_factory``; tests inject a factory
#: yielding an in-memory SQLite ``AsyncSession`` so the audit write (and HIGH-
#: risk approval lookups) can be exercised without MySQL.
SessionFactory = Callable[[], AsyncSession]

logger = logging.getLogger(__name__)

#: The set of risk levels whose ``execute`` performs a durable write and
#: therefore requires the audit row to commit in the same transaction as the
#: write (audit failure must surface, not be swallowed).
_WRITE_RISK_LEVELS: frozenset[RiskLevel] = frozenset(
    {RiskLevel.MEDIUM, RiskLevel.HIGH}
)


def _audit_resource_id(parameters: dict[str, Any]) -> str | None:
    """Best-effort resource id for the audit row, drawn from tool parameters.

    Tools uniformly name their target resource ``document_id`` / ``gap_id`` /
    ``session_id``. We record whichever is present so the audit trail ties an
    actor to the specific resource they touched. Returns ``None`` when no
    identifiable resource is present (e.g. list/search tools).
    """
    for key in ("document_id", "gap_id", "session_id", "evaluation_id"):
        value = parameters.get(key)
        if value:
            return str(value)
    return None


def _retryable_of(err: DocumentError) -> bool:
    """Read the contract's ``retryable`` flag off a typed document error.

    The shared contract annotates each :class:`DocumentError` subclass with a
    ``retryable`` attribute (``StorageError``/``PublishError`` -> True; the
    validation/status errors -> False). The attribute is owned by the typed
    errors subtask; we read it defensively so this module keeps compiling
    whether or not that attribute has landed yet.
    """
    return bool(getattr(err, "retryable", False))


class ToolExecutor:
    """Execute tools with permission checks, HIGH-risk approval gating, and
    executor-owned transactional sessions."""

    def __init__(
        self,
        approval_service_factory: Any = None,
        *,
        session_factory: SessionFactory | None = None,
    ) -> None:
        # Optional seam to inject an ApprovalService (or factory) in tests.
        self._approval_service_factory = approval_service_factory
        # Injectable session/UoW factory seam. When ``None`` the executor falls
        # back to the real module-level ``async_session_factory`` so production
        # behavior is unchanged. Tests inject a factory yielding an in-memory
        # SQLite ``AsyncSession`` so the audit write + HIGH-risk approval lookups
        # can run without MySQL (closing requirement 6's testability gap
        # WITHOUT weakening the audit-write requirement).
        # Keep ``None`` as a deliberate late-binding sentinel. Besides making
        # dependency overrides predictable, this prevents a long-lived
        # executor from capturing a stale session factory during app startup.
        self._session_factory = session_factory

    def _new_session(self) -> AsyncSession:
        factory = self._session_factory or async_session_factory
        return factory()

    async def execute(
        self,
        tool_name: str,
        parameters: dict[str, Any],
        user_id: str | None = None,
        *,
        ctx: SecurityContext | None = None,
    ) -> ToolResult:
        from copilot.agent.tools import register_builtin_tools

        register_builtin_tools()
        tool = ToolRegistry.get(tool_name)
        if not tool:
            tool_executions_total.labels(tool_name=tool_name, status="not_found").inc()
            return ToolResult(success=False, error=f"Tool '{tool_name}' not found")

        # Resolve an authenticated SecurityContext. The executor NEVER invents
        # an ``mcp-user`` identity: if the caller did not pass ``ctx`` (or a
        # user_id to build a deny-by-default context from), execution is
        # refused outright. Missing identity == denied.
        if ctx is None:
            if not user_id:
                tool_executions_total.labels(
                    tool_name=tool_name, status="permission_denied"
                ).inc()
                return ToolResult(success=False, error="Permission denied")
            # No full SecurityContext available -- degrade to a deny-by-default
            # empty context so the permission/approval gates still run, but no
            # real identity is fabricated.
            ctx = SecurityContext(user_id=user_id, permissions=(), is_admin=False)
        spec: ToolSpec = tool.spec

        # (a) Required permission check -- refuse WITHOUT executing.
        if spec.required_permission is not None and not ctx.has_permission(
            spec.required_permission
        ):
            tool_executions_total.labels(
                tool_name=tool_name, status="permission_denied"
            ).inc()
            return ToolResult(success=False, error="Permission denied")

        # (b) HIGH-risk approval -- require a persisted explicit allow record.
        if spec.risk_level == RiskLevel.HIGH:
            approved = await self._check_approval(tool_name, parameters, ctx.user_id)
            if not approved:
                tool_executions_total.labels(
                    tool_name=tool_name, status="approval_required"
                ).inc()
                return ToolResult(
                    success=False,
                    error="Approval required",
                    metadata={"pending_approval": True, "tool_name": tool_name},
                )

        actor_id = ctx.user_id
        is_write = spec.risk_level in _WRITE_RISK_LEVELS
        resource_id = _audit_resource_id(parameters)

        # The executor owns ONE session for the whole tool invocation. The
        # audit row and the tool's write share this transaction; commit on
        # success, rollback on failure. The session is forwarded to the tool
        # as a keyword argument so the tool's service uses the executor's
        # session and never opens/commits its own. The session is sourced from
        # the injectable factory seam (real MySQL in production, in-memory
        # SQLite in tests) so the audit write is exercised in both.
        session = self._new_session()
        audit = AuditLogService(session)
        try:
            # Audit BEFORE the write, in the same transaction. For write
            # tools an audit failure MUST surface (a successful write with no
            # audit trail is a compliance defect), so we do not swallow it.
            try:
                await audit.record(
                    action=f"tool_execute:{tool_name}",
                    resource_type="tool",
                    user_id=actor_id,
                    resource_id=resource_id,
                )
            except Exception:
                if is_write:
                    # Surface audit failures for durable writes.
                    raise
                # Best-effort audit for read-only tools: log and continue so
                # a transient audit-store issue does not break reads.
                logger.warning(
                    "audit record failed for read tool %s (actor=%s); continuing",
                    tool_name,
                    actor_id,
                    exc_info=True,
                )

            # Forward ctx + the executor's session to the tool. Tools accept
            # these as keyword args and forward ctx to their service.
            result = await tool.execute(**parameters, ctx=ctx, session=session)

            if result.success:
                await session.commit()
            else:
                await session.rollback()
        except DocumentError as err:
            # Typed document failures -> structured ToolResult with retryability.
            await _safe_rollback(session)
            tool_executions_total.labels(tool_name=tool_name, status="error").inc()
            return ToolResult(
                success=False,
                error=str(err) or type(err).__name__,
                metadata={
                    "retryable": _retryable_of(err),
                    "error_type": type(err).__name__,
                },
            )
        except Exception as err:
            # Unexpected failure -> non-retryable, transaction rolled back.
            await _safe_rollback(session)
            tool_executions_total.labels(tool_name=tool_name, status="error").inc()
            return ToolResult(
                success=False,
                error=str(err) or type(err).__name__,
                metadata={"retryable": False, "error_type": type(err).__name__},
            )
        finally:
            await _safe_close(session)

        status = "success" if result.success else "error"
        tool_executions_total.labels(tool_name=tool_name, status=status).inc()
        return result

    async def _check_approval(
        self, tool_name: str, parameters: dict[str, Any], user_id: str
    ) -> bool:
        """Return True only when a persisted explicit ``allow`` verdict exists.

        Deny-by-default: no record (or any DB failure) -> ``False``. ``is_admin``
        does NOT bypass approval here -- callers must hold a persisted allow.
        """
        param_hash = compute_param_hash(parameters)
        if self._approval_service_factory is not None:
            factory = self._approval_service_factory
            service = factory if isinstance(factory, ApprovalService) else factory()
            decision = await service.get_decision(tool_name, user_id, param_hash)
            return bool(decision is not None and decision.verdict == "allow")

        # Approval lookup owns its short-lived read session. Returning an
        # ApprovalService that retains this session would leak a checked-out
        # SQLAlchemy connection on every HIGH-risk denial.
        try:
            session = self._new_session()
        except Exception:
            return False
        try:
            decision = await ApprovalService(session).get_decision(
                tool_name,
                user_id,
                param_hash,
            )
            return bool(decision is not None and decision.verdict == "allow")
        finally:
            await _safe_close(session)


async def _safe_rollback(session: AsyncSession) -> None:
    """Rollback without raising; a rollback failure must not mask the real error."""
    try:
        await session.rollback()
    except Exception:  # noqa: BLE001 - best-effort cleanup
        logger.debug("session rollback failed", exc_info=True)


async def _safe_close(session: AsyncSession) -> None:
    """Close the session without raising during cleanup."""
    try:
        await session.close()
    except Exception:  # noqa: BLE001 - best-effort cleanup
        logger.debug("session close failed", exc_info=True)


def get_executor() -> ToolExecutor:
    return ToolExecutor()
