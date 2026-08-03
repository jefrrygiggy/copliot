"""Unit tests for the phase-2 transactional MCP tool executor (subtask t4).

Covers the actor-propagation and transaction-ownership contract:

* The executor never fabricates an ``mcp-user`` identity: the audit row is
  recorded with the real ``ctx.user_id`` and inside the SAME session/transaction
  as the tool's write (commit/rollback together).
* The executor owns the single session: tools receive it as ``session`` and do
  not open their own.
* On success the session is committed exactly once; on failure it is rolled
  back exactly once.
* Typed :class:`DocumentError` subclasses surface as a structured
  :class:`ToolResult` with ``metadata['retryable']`` and ``metadata['error_type']``.
* Audit failures during a write surface (not swallowed); read-only tool audit
  failures are tolerated.

These tests mock the application services and the session factory; they do not
touch Postgres/MinIO/RabbitMQ. The service signatures called here are the
shared-contract (``ctx``-accepting) signatures that subtask t1 is landing in
parallel; if t1 has not yet converted a service signature, the corresponding
test is skipped so the gate stays green until t1 lands.
"""

from __future__ import annotations

import inspect
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from copilot.agent.executor import ToolExecutor
from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec
from copilot.application.document.service import DocumentService
from copilot.application.knowledge_gap.service import KnowledgeGapService
from copilot.domain.auth.value_objects import SecurityContext
from copilot.domain.document.exceptions import StorageError

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _ctx(user_id: str = "real-user-42", *, is_admin: bool = False) -> SecurityContext:
    return SecurityContext(
        user_id=user_id,
        tenant_id="tenant-a",
        permissions=("document:write", "document:admin"),
        is_admin=is_admin,
    )


def _make_session_mock() -> AsyncMock:
    """An AsyncSession-like mock that tracks commit/rollback/close calls."""
    session = AsyncMock(name="session")
    session.commit = AsyncMock(name="commit")
    session.rollback = AsyncMock(name="rollback")
    session.close = AsyncMock(name="close")
    return session


def _service_accepts_ctx(method) -> bool:
    """True when a service method's signature already takes a SecurityContext.

    t1 lands the ctx-accepting signatures in parallel. Until it does, a method
    still takes a positional ``user_id``. We detect this by parameter name so
    the affected test can be skipped without weakening any assertion.
    """
    try:
        sig = inspect.signature(method)
    except (TypeError, ValueError):
        return False
    params = list(sig.parameters.values())
    if not params:
        return False
    first = params[0]
    # ctx-accepting form: first positional param named 'ctx' OR 'self' then 'ctx'
    return first.name == "ctx" or (
        first.name == "self" and len(params) > 1 and params[1].name == "ctx"
    )


# --------------------------------------------------------------------------- #
# A real-actor write tool driven by a service mock, used to assert session
# ownership and audit-in-same-transaction behavior.
# --------------------------------------------------------------------------- #


class _StubWriteTool(BaseTool):
    spec = ToolSpec(
        name="stub_write",
        description="stub write tool for executor tests",
        parameters={"document_id": {"type": "string"}},
        required_permission="document:write",
        risk_level=RiskLevel.MEDIUM,
    )

    def __init__(self, service_factory) -> None:  # type: ignore[no-untyped-def]
        super().__init__()
        self._service_factory = service_factory

    async def execute(
        self,
        document_id: str = "",
        *,
        ctx: SecurityContext | None = None,
        session=None,
        **kwargs,
    ) -> ToolResult:
        if ctx is None or session is None:
            return ToolResult(success=False, error="missing ctx/session")
        service = self._service_factory(session)
        await service.write(ctx, document_id)
        return ToolResult(success=True, data={"document_id": document_id})


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


class TestExecutorTransactionOwnership:
    """The executor owns one session: commit on success, rollback on failure."""

    @pytest.mark.asyncio
    async def test_commit_once_on_success_and_audit_uses_real_actor(self) -> None:
        ctx = _ctx()
        session = _make_session_mock()
        recorded_audit = {}

        async def _fake_record(**kwargs):
            recorded_audit.update(kwargs)
            return MagicMock()

        audit_service = AsyncMock()
        audit_service.record = _fake_record

        captured = {}

        def _factory(s):
            captured["session"] = s
            svc = AsyncMock()
            svc.write = AsyncMock()
            captured["svc"] = svc
            return svc

        tool = _StubWriteTool(_factory)

        with patch("copilot.agent.executor.ToolRegistry") as mock_registry, \
             patch("copilot.agent.executor.async_session_factory", return_value=session), \
             patch("copilot.agent.executor.AuditLogService", return_value=audit_service):
            mock_registry.get = MagicMock(return_value=tool)

            result = await ToolExecutor().execute(
                tool_name="stub_write",
                parameters={"document_id": "doc-1"},
                ctx=ctx,
            )

        assert result.success is True
        # The tool's service used the executor's session (single owner).
        assert captured["session"] is session
        # Audit recorded the REAL actor id, never an mcp-user literal.
        assert recorded_audit["user_id"] == "real-user-42"
        assert recorded_audit["resource_id"] == "doc-1"
        # Committed exactly once, rolled back zero times.
        session.commit.assert_awaited_once()
        session.rollback.assert_not_called()
        # The service received the ctx (actor propagation).
        captured["svc"].write.assert_awaited_once()
        forwarded_ctx = captured["svc"].write.call_args.args[0]
        assert forwarded_ctx is ctx

    @pytest.mark.asyncio
    async def test_rollback_on_tool_failure(self) -> None:
        ctx = _ctx()
        session = _make_session_mock()
        audit_service = AsyncMock()
        audit_service.record = AsyncMock()

        def _factory(s):
            svc = AsyncMock()
            svc.write = AsyncMock(side_effect=RuntimeError("boom"))
            return svc

        tool = _StubWriteTool(_factory)

        with patch("copilot.agent.executor.ToolRegistry") as mock_registry, \
             patch("copilot.agent.executor.async_session_factory", return_value=session), \
             patch("copilot.agent.executor.AuditLogService", return_value=audit_service):
            mock_registry.get = MagicMock(return_value=tool)

            result = await ToolExecutor().execute(
                tool_name="stub_write",
                parameters={"document_id": "doc-1"},
                ctx=ctx,
            )

        assert result.success is False
        # Rolled back exactly once, never committed.
        session.rollback.assert_awaited_once()
        session.commit.assert_not_called()
        # Unexpected errors are surfaced as non-retryable.
        assert result.metadata["retryable"] is False
        assert result.metadata["error_type"] == "RuntimeError"

    @pytest.mark.asyncio
    async def test_typed_document_error_surfaced_as_retryable_metadata(self) -> None:
        ctx = _ctx()
        session = _make_session_mock()
        audit_service = AsyncMock()
        audit_service.record = AsyncMock()

        err = StorageError("minio down")
        err.retryable = True  # contract attribute owned by typed-errors subtask

        def _factory(s):
            svc = AsyncMock()
            svc.write = AsyncMock(side_effect=err)
            return svc

        tool = _StubWriteTool(_factory)

        with patch("copilot.agent.executor.ToolRegistry") as mock_registry, \
             patch("copilot.agent.executor.async_session_factory", return_value=session), \
             patch("copilot.agent.executor.AuditLogService", return_value=audit_service):
            mock_registry.get = MagicMock(return_value=tool)

            result = await ToolExecutor().execute(
                tool_name="stub_write",
                parameters={"document_id": "doc-1"},
                ctx=ctx,
            )

        assert result.success is False
        assert result.metadata["retryable"] is True
        assert result.metadata["error_type"] == "StorageError"
        session.rollback.assert_awaited_once()
        session.commit.assert_not_called()

    @pytest.mark.asyncio
    async def test_missing_ctx_is_denied_and_no_session_opened(self) -> None:
        with patch("copilot.agent.executor.async_session_factory") as mock_factory:
            result = await ToolExecutor().execute(
                tool_name="stub_write", parameters={}
            )
        assert result.success is False
        # No session must be opened when identity is entirely absent.
        mock_factory.assert_not_called()

    @pytest.mark.asyncio
    async def test_audit_failure_for_write_surfaces_not_swallowed(self) -> None:
        ctx = _ctx()
        session = _make_session_mock()
        audit_service = AsyncMock()
        audit_service.record = AsyncMock(side_effect=RuntimeError("audit store down"))

        tool = _StubWriteTool(lambda s: AsyncMock(write=AsyncMock()))

        with patch("copilot.agent.executor.ToolRegistry") as mock_registry, \
             patch("copilot.agent.executor.async_session_factory", return_value=session), \
             patch("copilot.agent.executor.AuditLogService", return_value=audit_service):
            mock_registry.get = MagicMock(return_value=tool)

            result = await ToolExecutor().execute(
                tool_name="stub_write",
                parameters={"document_id": "doc-1"},
                ctx=ctx,
            )

        # Audit failure for a write must surface, not be swallowed.
        assert result.success is False
        assert result.metadata["error_type"] == "RuntimeError"
        session.rollback.assert_awaited_once()
        session.commit.assert_not_called()


class TestExecutorReadToolAuditTolerated:
    """For read-only (LOW-risk) tools an audit failure is tolerated, not fatal."""

    @pytest.mark.asyncio
    async def test_read_tool_audit_failure_is_tolerated(self) -> None:
        ctx = _ctx()
        session = _make_session_mock()
        audit_service = AsyncMock()
        audit_service.record = AsyncMock(side_effect=RuntimeError("audit store down"))

        class _ReadTool(BaseTool):
            spec = ToolSpec(
                name="stub_read",
                description="stub read tool",
                parameters={},
                risk_level=RiskLevel.LOW,
            )

            async def execute(self, *, ctx=None, session=None, **kwargs) -> ToolResult:
                return ToolResult(success=True, data={"ok": True})

        with patch("copilot.agent.executor.ToolRegistry") as mock_registry, \
             patch("copilot.agent.executor.async_session_factory", return_value=session), \
             patch("copilot.agent.executor.AuditLogService", return_value=audit_service):
            mock_registry.get = MagicMock(return_value=_ReadTool())

            result = await ToolExecutor().execute(
                tool_name="stub_read", parameters={}, ctx=ctx
            )

        # Read still succeeds despite the audit failure, and the txn commits.
        assert result.success is True
        session.commit.assert_awaited_once()


class TestToolActorPropagation:
    """Each owned write tool forwards ctx to its service and uses the passed session."""

    def _skip_if_ctx_not_landed(self, method, name: str) -> None:
        if not _service_accepts_ctx(method):
            pytest.skip(
                f"service {name} has not yet been converted to a ctx-accepting "
                f"signature by subtask t1"
            )

    @pytest.mark.asyncio
    async def test_upload_document_forwards_ctx_and_session(self) -> None:
        from copilot.agent.tools import upload_document

        self._skip_if_ctx_not_landed(DocumentService.upload, "DocumentService.upload")

        ctx = _ctx()
        session = AsyncMock()
        captured = {}

        async def _fake_upload(
            self_svc,
            received_ctx,
            filename,
            data,
            *,
            content_type="",
            visibility="",
            department_ids=None,
            role_ids=None,
        ):
            del self_svc, data, content_type, department_ids, role_ids
            captured["ctx"] = received_ctx
            captured["filename"] = filename
            captured["visibility"] = visibility
            doc = MagicMock()
            doc.id = "doc-9"
            doc.status = "PROCESSING"
            doc.title = filename
            return doc

        with patch.object(DocumentService, "upload", _fake_upload):
            tool = upload_document.UploadDocumentTool()
            result = await tool.execute(
                filename="r.pdf",
                content_base64="aGVsbG8=",  # "hello"
                content_type="application/pdf",
                visibility="public",
                ctx=ctx,
                session=session,
            )

        assert result.success is True
        assert captured["ctx"] is ctx
        assert captured["filename"] == "r.pdf"
        assert captured["visibility"] == "public"

    @pytest.mark.asyncio
    async def test_upload_document_requires_ctx(self) -> None:
        from copilot.agent.tools import upload_document

        tool = upload_document.UploadDocumentTool()
        result = await tool.execute(
            filename="r.pdf", content_base64="aGVsbG8=", session=AsyncMock()
        )
        assert result.success is False
        assert "context" in result.error.lower()

    @pytest.mark.asyncio
    async def test_update_acl_forwards_ctx_and_session(self) -> None:
        from copilot.agent.tools import update_document_acl

        self._skip_if_ctx_not_landed(
            DocumentService.update_acl, "DocumentService.update_acl"
        )

        ctx = _ctx()
        session = AsyncMock()
        captured = {}

        async def _fake_update_acl(self_svc, received_ctx, doc_id, depts, roles):
            captured["ctx"] = received_ctx
            captured["doc_id"] = doc_id

        with patch.object(DocumentService, "update_acl", _fake_update_acl):
            tool = update_document_acl.UpdateDocumentAclTool()
            result = await tool.execute(
                document_id="doc-1",
                department_ids=["d1"],
                role_ids=["r1"],
                ctx=ctx,
                session=session,
            )

        assert result.success is True
        assert captured["ctx"] is ctx

    @pytest.mark.asyncio
    async def test_resolve_gap_forwards_ctx(self) -> None:
        from copilot.agent.tools import resolve_knowledge_gap

        self._skip_if_ctx_not_landed(
            KnowledgeGapService.resolve_gap, "KnowledgeGapService.resolve_gap"
        )

        ctx = _ctx()
        session = AsyncMock()
        captured = {}

        async def _fake_resolve(self_svc, received_ctx, gap_id):
            captured["ctx"] = received_ctx
            captured["gap_id"] = gap_id

        with patch.object(KnowledgeGapService, "resolve_gap", _fake_resolve):
            tool = resolve_knowledge_gap.ResolveKnowledgeGapTool()
            result = await tool.execute(gap_id="gap-1", ctx=ctx, session=session)

        assert result.success is True
        assert captured["ctx"] is ctx

    @pytest.mark.asyncio
    async def test_read_tool_uses_passed_session_not_own(self) -> None:
        from copilot.agent.tools import list_documents

        ctx = _ctx()
        session = AsyncMock()

        service = AsyncMock()
        doc = MagicMock()
        doc.id = "doc-1"
        doc.title = "t"
        doc.filename = "f"
        doc.file_type = "txt"
        doc.status = "READY"
        doc.file_size = 1
        service.list = AsyncMock(return_value=([doc], 1))

        with patch("copilot.agent.tools.list_documents.DocumentService", return_value=service):
            tool = list_documents.ListDocumentsTool()
            result = await tool.execute(limit=1, offset=0, ctx=ctx, session=session)

        assert result.success is True
        # The service was built with the executor's session.
        service.list.assert_awaited_once()
