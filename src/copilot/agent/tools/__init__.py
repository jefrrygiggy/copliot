"""Explicit bootstrap for the built-in Agent tool catalogue."""

from __future__ import annotations

from copilot.agent.tools.registry import ToolRegistry


def register_builtin_tools() -> None:
    """Register every built-in tool deterministically and idempotently.

    Agent execution must not depend on whether an MCP discovery endpoint was
    called earlier in the process. Import locally to avoid loading application
    services until bootstrap is actually requested.
    """
    from copilot.agent.tools.ask_knowledge import AskKnowledgeTool
    from copilot.agent.tools.get_document_detail import GetDocumentDetailTool
    from copilot.agent.tools.list_documents import ListDocumentsTool
    from copilot.agent.tools.list_knowledge_gaps import ListKnowledgeGapsTool
    from copilot.agent.tools.resolve_knowledge_gap import ResolveKnowledgeGapTool
    from copilot.agent.tools.run_evaluation import RunEvaluationTool
    from copilot.agent.tools.search_documents import SearchDocumentsTool
    from copilot.agent.tools.update_document_acl import UpdateDocumentAclTool
    from copilot.agent.tools.upload_document import UploadDocumentTool

    for tool_class in (
        SearchDocumentsTool,
        AskKnowledgeTool,
        ListDocumentsTool,
        GetDocumentDetailTool,
        UploadDocumentTool,
        UpdateDocumentAclTool,
        ListKnowledgeGapsTool,
        ResolveKnowledgeGapTool,
        RunEvaluationTool,
    ):
        ToolRegistry.register(tool_class())


__all__ = ["register_builtin_tools"]
