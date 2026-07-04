"""Integration tests for MCP, health, and middleware."""

import pytest
from httpx import AsyncClient


async def _register_and_login(client: AsyncClient, username: str = "mcpuser") -> str:
    await client.post(
        "/api/v1/auth/register",
        json={"username": username, "email": f"{username}@test.com", "password": "password123"},
    )
    login_resp = await client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": "password123"},
    )
    return login_resp.json()["access_token"]


class TestMCP:
    async def test_mcp_requires_auth(self, client: AsyncClient) -> None:
        response = await client.post(
            "/api/v1/mcp/",
            json={"tool_name": "test", "parameters": {}},
        )
        assert response.status_code in (401, 403)

    async def test_mcp_execute_tool(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "mcpexec")
        response = await client.post(
            "/api/v1/mcp/",
            json={"tool_name": "search_documents", "parameters": {"query": "test"}},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"

    async def test_mcp_list_tools(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "mcplist")
        response = await client.get(
            "/api/v1/mcp/tools",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "tools" in data
        assert isinstance(data["tools"], list)


class TestMCPToolExecution:
    """Test actual tool execution via the MCP HTTP endpoint."""

    async def test_list_documents(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "mcpdocs")
        response = await client.post(
            "/api/v1/mcp/",
            json={"tool": "list_documents", "parameters": {"limit": 10}},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "documents" in data["result"]

    async def test_list_knowledge_gaps(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "mcpgaps")
        response = await client.post(
            "/api/v1/mcp/",
            json={"tool": "list_knowledge_gaps", "parameters": {"limit": 5}},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "gaps" in data["result"]

    async def test_get_document_detail_missing_id(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "mcpdetail")
        response = await client.post(
            "/api/v1/mcp/",
            json={"tool": "get_document_detail", "parameters": {"document_id": ""}},
            headers={"Authorization": f"Bearer {token}"},
        )
        # Should return 200 with error status (tool-level validation failure)
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "error"

    async def test_unknown_tool_returns_error(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "mcpunknown")
        response = await client.post(
            "/api/v1/mcp/",
            json={"tool": "nonexistent_tool", "parameters": {}},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "error"

    async def test_list_tools_includes_all_nine(self, client: AsyncClient) -> None:
        """Verify all 9 tools are discoverable."""
        token = await _register_and_login(client, "mcplistall")
        response = await client.get(
            "/api/v1/mcp/tools",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        names = {t["name"] for t in data["tools"]}
        expected = {
            "search_documents",
            "ask_knowledge",
            "list_documents",
            "get_document_detail",
            "upload_document",
            "update_document_acl",
            "list_knowledge_gaps",
            "resolve_knowledge_gap",
            "run_evaluation",
        }
        assert expected <= names, f"Missing tools: {expected - names}"


class TestHealthAndMetrics:
    async def test_health(self, client: AsyncClient) -> None:
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        # Accept any status since external services may not be connected in test env
        assert data["status"] in ("ok", "degraded", "down")
        assert "components" in data

    async def test_metrics_endpoint(self, client: AsyncClient) -> None:
        response = await client.get("/metrics")
        # Either 200 (instrumentator installed) or 404 (not installed)
        assert response.status_code in (200, 404)


class TestMiddleware:
    async def test_logging_middleware_does_not_break(self, client: AsyncClient) -> None:
        """Ensure middleware processes requests without errors."""
        response = await client.get("/health")
        assert response.status_code == 200
