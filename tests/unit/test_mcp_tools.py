"""Unit tests for MCP tools.

Phase-2 focus: verify each write tool forwards the authenticated
:class:`SecurityContext` (``ctx``) to its service as the REAL actor -- never
the hard-coded ``mcp-user`` literal -- and that the tool rejects execution
when ``ctx`` is ``None``. The tools are thin adapters that do not own a DB
session; the :class:`ToolExecutor` injects one.

These tests patch ``DocumentService`` at the tool module so they exercise the
tool's own wiring (ctx forwarding, base64 decode, required-field validation)
independently of the service implementation landing.
"""

from __future__ import annotations

import base64
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from copilot.agent.tools.base import RiskLevel
from copilot.agent.tools.registry import ToolRegistry
from copilot.domain.auth.value_objects import SecurityContext


@pytest.fixture(autouse=True)
def _clear_registry() -> None:
    """Each test starts with a clean registry."""
    ToolRegistry.clear()
    yield
    ToolRegistry.clear()


def _ctx(user_id: str = "real-user-42") -> SecurityContext:
    return SecurityContext(user_id=user_id, permissions=("document:write",))


class TestToolRegistry:
    def test_register_and_list(self) -> None:
        class FakeTool:
            spec = MagicMock()
            spec.name = "fake_tool"
            spec.description = "A fake tool"
            spec.parameters = {}
            spec.required_permission = None
            spec.risk_level = RiskLevel.LOW

        ToolRegistry.register(FakeTool())  # type: ignore[arg-type]
        tools = ToolRegistry.list_tools()
        assert len(tools) == 1
        assert tools[0]["name"] == "fake_tool"

    def test_get_existing_tool(self) -> None:
        class FakeTool:
            spec = MagicMock()
            spec.name = "fake_tool"
            spec.risk_level = RiskLevel.LOW

        tool = FakeTool()
        ToolRegistry.register(tool)  # type: ignore[arg-type]
        assert ToolRegistry.get("fake_tool") is tool

    def test_get_nonexistent_tool_returns_none(self) -> None:
        assert ToolRegistry.get("nonexistent") is None

    def test_list_empty_registry(self) -> None:
        assert ToolRegistry.list_tools() == []


class TestSearchDocumentsTool:
    async def test_success(self) -> None:
        from copilot.agent.tools import search_documents

        mock_doc = MagicMock()
        mock_doc.id = "doc-1"
        mock_doc.title = "Test Document"
        mock_doc.filename = "test.txt"
        mock_doc.status = "READY"

        mock_repo = AsyncMock()
        mock_repo.list_documents = AsyncMock(return_value=[mock_doc])

        with patch(
            "copilot.agent.tools.search_documents.DocumentRepository",
            return_value=mock_repo,
        ):
            tool = search_documents.SearchDocumentsTool()
            # The executor owns the session; pass a stub session.
            result = await tool.execute(query="test", limit=10, ctx=_ctx(), session=MagicMock())
            assert result.success
            assert result.data["total"] == 1

    def test_spec_registered(self) -> None:
        from copilot.agent.tools import search_documents

        tool = search_documents.SearchDocumentsTool()
        assert tool.spec.name == "search_documents"
        assert tool.spec.risk_level == RiskLevel.LOW

    async def test_missing_session_returns_error(self) -> None:
        from copilot.agent.tools import search_documents

        tool = search_documents.SearchDocumentsTool()
        result = await tool.execute(query="test", ctx=_ctx())
        assert not result.success
        assert "session" in (result.error or "").lower()


class TestAskKnowledgeTool:
    def test_spec(self) -> None:
        from copilot.agent.tools import ask_knowledge

        tool = ask_knowledge.AskKnowledgeTool()
        assert tool.spec.name == "ask_knowledge"
        assert tool.spec.risk_level == RiskLevel.LOW

    async def test_empty_question_returns_error(self) -> None:
        from copilot.agent.tools import ask_knowledge

        tool = ask_knowledge.AskKnowledgeTool()
        result = await tool.execute(question="")
        assert not result.success
        assert "required" in (result.error or "")


class TestListDocumentsTool:
    def test_spec(self) -> None:
        from copilot.agent.tools import list_documents

        tool = list_documents.ListDocumentsTool()
        assert tool.spec.name == "list_documents"

    async def test_missing_session_returns_error(self) -> None:
        from copilot.agent.tools import list_documents

        tool = list_documents.ListDocumentsTool()
        result = await tool.execute(ctx=_ctx())
        assert not result.success
        assert "session" in (result.error or "").lower()

    async def test_service_exception_propagates(self) -> None:
        from copilot.agent.tools import list_documents

        tool = list_documents.ListDocumentsTool()
        fake_service = MagicMock()
        fake_service.list = AsyncMock(side_effect=RuntimeError("DB down"))
        # The read-only tool does not swallow service exceptions; the
        # executor's transaction wrapper surfaces them as a ToolResult.
        with (
            patch.object(list_documents, "DocumentService", return_value=fake_service),
            pytest.raises(RuntimeError, match="DB down"),
        ):
            await tool.execute(ctx=_ctx(), session=MagicMock())

class TestGetDocumentDetailTool:
    def test_spec(self) -> None:
        from copilot.agent.tools import get_document_detail

        tool = get_document_detail.GetDocumentDetailTool()
        assert tool.spec.name == "get_document_detail"

    async def test_missing_id_returns_error(self) -> None:
        from copilot.agent.tools import get_document_detail

        tool = get_document_detail.GetDocumentDetailTool()
        result = await tool.execute(document_id="")
        assert not result.success


class TestUploadDocumentTool:
    """Phase 2: ctx propagation -- the upload tool forwards the REAL actor."""

    def test_spec(self) -> None:
        from copilot.agent.tools import upload_document

        tool = upload_document.UploadDocumentTool()
        assert tool.spec.name == "upload_document"
        assert tool.spec.risk_level == RiskLevel.MEDIUM

    async def test_invalid_base64_returns_error(self) -> None:
        from copilot.agent.tools import upload_document

        tool = upload_document.UploadDocumentTool()
        result = await tool.execute(
            filename="test.txt",
            content_base64="not-valid-base64!!!",
            ctx=_ctx(),
            session=MagicMock(),
        )
        assert not result.success
        assert "base64" in (result.error or "")

    async def test_missing_ctx_returns_error(self) -> None:
        """The tool MUST refuse when no SecurityContext is provided."""
        from copilot.agent.tools import upload_document

        tool = upload_document.UploadDocumentTool()
        result = await tool.execute(
            filename="test.txt", content_base64=base64.b64encode(b"x").decode()
        )
        assert not result.success
        assert "context" in (result.error or "").lower()

    async def test_missing_session_returns_error(self) -> None:
        """The tool MUST refuse when no executor-owned session is provided."""
        from copilot.agent.tools import upload_document

        tool = upload_document.UploadDocumentTool()
        result = await tool.execute(
            filename="test.txt",
            content_base64=base64.b64encode(b"x").decode(),
            ctx=_ctx(),
        )
        assert not result.success
        assert "session" in (result.error or "").lower()

    async def test_missing_filename_returns_error(self) -> None:
        from copilot.agent.tools import upload_document

        tool = upload_document.UploadDocumentTool()
        result = await tool.execute(
            filename="", content_base64=base64.b64encode(b"x").decode(), ctx=_ctx()
        )
        assert not result.success

    async def test_missing_visibility_returns_error(self) -> None:
        from copilot.agent.tools import upload_document

        tool = upload_document.UploadDocumentTool()
        result = await tool.execute(
            filename="test.txt",
            content_base64=base64.b64encode(b"x").decode(),
            ctx=_ctx(),
            session=MagicMock(),
        )
        assert not result.success
        assert "visibility" in (result.error or "")

    async def test_forwards_real_actor_not_mcp_user(self) -> None:
        """The tool forwards ctx.user_id (NOT 'mcp-user') to DocumentService.upload."""
        from copilot.agent.tools import upload_document

        fake_doc = MagicMock()
        fake_doc.id = "doc-1"
        fake_doc.status = "PROCESSING"
        fake_doc.title = "report.pdf"

        fake_service = MagicMock()
        fake_service.upload = AsyncMock(return_value=fake_doc)

        with patch.object(upload_document, "DocumentService", return_value=fake_service):
            tool = upload_document.UploadDocumentTool()
            data = b"%PDF-1.4 content"
            result = await tool.execute(
                filename="report.pdf",
                content_base64=base64.b64encode(data).decode(),
                content_type="application/pdf",
                visibility="public",
                ctx=_ctx(user_id="real-user-42"),
                session=MagicMock(),
            )

        assert result.success is True
        assert result.data["document_id"] == "doc-1"
        # upload was called with ctx as the FIRST positional arg (the actor),
        # never the literal 'mcp-user'.
        assert fake_service.upload.called
        call_args = fake_service.upload.call_args
        # ctx is positional arg 0.
        forwarded_ctx = call_args.args[0] if call_args.args else call_args.kwargs.get("ctx")
        assert isinstance(forwarded_ctx, SecurityContext)
        assert forwarded_ctx.user_id == "real-user-42"
        assert forwarded_ctx.user_id != "mcp-user"
        # Ensure 'mcp-user' was never passed as the actor anywhere.
        for a in call_args.args:
            assert a != "mcp-user"


class TestUpdateDocumentAclTool:
    """Phase 2: ctx propagation -- the ACL tool forwards the REAL actor."""

    def test_spec(self) -> None:
        from copilot.agent.tools import update_document_acl

        tool = update_document_acl.UpdateDocumentAclTool()
        assert tool.spec.name == "update_document_acl"
        assert tool.spec.risk_level == RiskLevel.HIGH

    async def test_missing_id_returns_error(self) -> None:
        from copilot.agent.tools import update_document_acl

        tool = update_document_acl.UpdateDocumentAclTool()
        result = await tool.execute(document_id="", ctx=_ctx(), session=MagicMock())
        assert not result.success

    async def test_missing_ctx_returns_error(self) -> None:
        from copilot.agent.tools import update_document_acl

        tool = update_document_acl.UpdateDocumentAclTool()
        result = await tool.execute(
            document_id="doc-1", department_ids=["d1"], session=MagicMock()
        )
        assert not result.success
        assert "context" in (result.error or "").lower()

    async def test_forwards_real_actor_not_mcp_user(self) -> None:
        from copilot.agent.tools import update_document_acl

        fake_service = MagicMock()
        fake_service.update_acl = AsyncMock()

        with patch.object(update_document_acl, "DocumentService", return_value=fake_service):
            tool = update_document_acl.UpdateDocumentAclTool()
            result = await tool.execute(
                document_id="doc-1",
                department_ids=["dept-1"],
                role_ids=["role-1"],
                ctx=_ctx(user_id="real-admin-7"),
                session=MagicMock(),
            )

        assert result.success is True
        assert fake_service.update_acl.called
        call_args = fake_service.update_acl.call_args
        forwarded_ctx = call_args.args[0] if call_args.args else call_args.kwargs.get("ctx")
        assert isinstance(forwarded_ctx, SecurityContext)
        assert forwarded_ctx.user_id == "real-admin-7"
        assert forwarded_ctx.user_id != "mcp-user"


class TestListKnowledgeGapsTool:
    def test_spec(self) -> None:
        from copilot.agent.tools import list_knowledge_gaps

        tool = list_knowledge_gaps.ListKnowledgeGapsTool()
        assert tool.spec.name == "list_knowledge_gaps"
        assert tool.spec.risk_level == RiskLevel.LOW


class TestResolveKnowledgeGapTool:
    def test_spec(self) -> None:
        from copilot.agent.tools import resolve_knowledge_gap

        tool = resolve_knowledge_gap.ResolveKnowledgeGapTool()
        assert tool.spec.name == "resolve_knowledge_gap"
        assert tool.spec.risk_level == RiskLevel.MEDIUM

    async def test_missing_id_returns_error(self) -> None:
        from copilot.agent.tools import resolve_knowledge_gap

        tool = resolve_knowledge_gap.ResolveKnowledgeGapTool()
        result = await tool.execute(gap_id="")
        assert not result.success


class TestRunEvaluationTool:
    def test_spec(self) -> None:
        from copilot.agent.tools import run_evaluation

        tool = run_evaluation.RunEvaluationTool()
        assert tool.spec.name == "run_evaluation"
        assert tool.spec.risk_level == RiskLevel.LOW


class TestActionExecutorNode:
    async def test_parse_action_handles_empty_tool_name(self) -> None:
        from copilot.rag.nodes.action_executor import ActionExecutorNode

        node = ActionExecutorNode()
        with patch.object(node, "llm") as mock_llm:
            mock_llm.ainvoke = AsyncMock(
                return_value=_mock_response('{"tool_name": "", "parameters": {}}')
            )
            action = await node._parse_action("random gibberish")
            assert action["tool_name"] == ""

    async def test_parse_action_handles_invalid_json(self) -> None:
        from copilot.rag.nodes.action_executor import ActionExecutorNode

        node = ActionExecutorNode()
        with patch.object(node, "llm") as mock_llm:
            mock_llm.ainvoke = AsyncMock(return_value=_mock_response("not json at all"))
            action = await node._parse_action("hello")
            assert action["tool_name"] == ""


def _mock_response(text: str):
    resp = MagicMock()
    resp.content = text
    return resp


class TestIntentAnalysisNode:
    async def test_action_required_intent_accepted(self) -> None:
        from copilot.rag.nodes.intent_analysis import IntentAnalysisNode

        node = IntentAnalysisNode()
        result = await node({"question": "列出所有文档", "user_id": "u1"})
        assert result["intent"] == "action_required"

    async def test_enterprise_question_defaults_to_knowledge(self) -> None:
        from copilot.rag.nodes.intent_analysis import IntentAnalysisNode

        node = IntentAnalysisNode()
        result = await node({"question": "something", "user_id": "u1"})
        assert result["intent"] == "knowledge"

    async def test_vague_question_is_ambiguous(self) -> None:
        from copilot.rag.nodes.intent_analysis import IntentAnalysisNode

        result = await IntentAnalysisNode()(
            {"question": "公司的那个什么，就是那个规定，你懂的吧？"}
        )
        assert result["intent"] == "ambiguous"

    async def test_greeting_is_chat(self) -> None:
        from copilot.rag.nodes.intent_analysis import IntentAnalysisNode

        result = await IntentAnalysisNode()({"question": "你好"})
        assert result["intent"] == "chat"
