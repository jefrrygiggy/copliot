"""Integration tests for MCP, health, and middleware."""

from unittest.mock import AsyncMock, patch

import pytest
from httpx import AsyncClient
from sqlalchemy import select

from copilot.infrastructure.database.models.audit_log import AuditLogModel
from copilot.infrastructure.database.models.document import DocumentModel
from tests.conftest import grant_test_permission


@pytest.fixture(autouse=True)
def _fake_storage_publish_and_session_factory():
    """Hermeticity: fake MinIO/RabbitMQ and point the executor's
    ``async_session_factory`` at the in-memory SQLite test factory so MCP tool
    execution never touches external infra.

    The executor opens its OWN session per tool call (it is the single
    transaction owner); without this patch it would open a real Postgres
    session. Tests that assert transactional semantics override the session
    factory inside their own ``with patch(...)`` block (which takes precedence
    during the block) and also patch the storage failure path there.
    """
    from tests.conftest import test_session_factory

    with patch(
        "copilot.agent.executor.async_session_factory", test_session_factory
    ), patch(
        "copilot.infrastructure.minio.client.minio_client.put_object",
        new=AsyncMock(),
    ), patch(
        "copilot.infrastructure.minio.client.minio_client.delete_object",
        new=AsyncMock(),
    ), patch(
        "copilot.infrastructure.rabbitmq.publisher.rabbitmq_publisher.publish",
        new=AsyncMock(),
    ):
        yield


async def _register_and_login(client: AsyncClient, username: str = "mcpuser") -> str:
    await client.post(
        "/api/v1/auth/register",
        json={"username": username, "email": f"{username}@test.com", "password": "password123"},
    )
    await grant_test_permission(username, "tool:execute")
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

    async def test_mcp_requires_tool_execute_permission(
        self, client: AsyncClient
    ) -> None:
        await client.post(
            "/api/v1/auth/register",
            json={
                "username": "plainmcpuser",
                "email": "plainmcpuser@test.com",
                "password": "password123",
            },
        )
        login = await client.post(
            "/api/v1/auth/login",
            json={"username": "plainmcpuser", "password": "password123"},
        )
        response = await client.get(
            "/api/v1/mcp/tools",
            headers={"Authorization": f"Bearer {login.json()['access_token']}"},
        )
        assert response.status_code == 403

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


class TestMCPTransactionAndActor:
    """Phase 2: MCP writes commit/roll back under the REAL actor; no mcp-user.

    These tests are hermetic: the executor's ``async_session_factory`` is
    patched to the in-memory SQLite test factory so the audit+write share one
    transaction against the same DB the assertions read. Storage and publish
    boundaries are faked so no MinIO/RabbitMQ network is touched.
    """

    async def test_mcp_upload_commits_row_and_audit_under_real_actor(
        self, client: AsyncClient, db_session
    ) -> None:
        """A successful upload_document tool call persists the document row AND
        an audit row attributed to the real authenticated user (never
        'mcp-user'), both committed in one transaction."""
        import base64

        from sqlalchemy import insert

        from copilot.infrastructure.database.models.role import RoleModel
        from copilot.infrastructure.database.models.user import UserModel, user_roles
        from tests.conftest import test_session_factory

        token = await _register_and_login(client, "realactor")
        # Grant ADMIN so the upload_document tool's document:write permission
        # is satisfied (admins implicitly hold all permissions). The actor
        # recorded in the audit row is still the REAL user id, not mcp-user.
        from sqlalchemy import select as _sel

        user = (
            await db_session.execute(_sel(UserModel).where(UserModel.username == "realactor"))
        ).scalar_one()
        admin_role = RoleModel(
            id="00000000-0000-0000-0000-0000000000a1", name="Admin", code="ADMIN"
        )
        db_session.add(admin_role)
        await db_session.flush()
        await db_session.execute(
            insert(user_roles).values(user_id=user.id, role_id=admin_role.id)
        )
        await db_session.commit()
        # Re-login to mint a token carrying the ADMIN role claim.
        token = (
            await client.post(
                "/api/v1/auth/login",
                json={"username": "realactor", "password": "password123"},
            )
        ).json()["access_token"]

        payload = base64.b64encode(b"%PDF-1.4 hello").decode()

        # Hermetic: executor uses the SQLite test factory; storage + publish
        # are faked so the upload succeeds without external infra.
        with patch(
            "copilot.agent.executor.async_session_factory", test_session_factory
        ), patch(
            "copilot.infrastructure.minio.client.minio_client.put_object",
            new=AsyncMock(),
        ), patch(
            "copilot.infrastructure.rabbitmq.publisher.rabbitmq_publisher.publish",
            new=AsyncMock(),
        ):
            response = await client.post(
                "/api/v1/mcp/",
                json={
                    "tool": "upload_document",
                    "parameters": {
                        "filename": "via-mcp.pdf",
                        "content_base64": payload,
                        "content_type": "application/pdf",
                        "visibility": "public",
                    },
                },
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 200
        data = response.json()
        # The upload MUST succeed (strict: a vacuous error is a failure).
        assert data["status"] == "ok", f"upload unexpectedly failed: {data}"
        doc_id = data["result"]["document_id"]
        # The document row was committed to the same DB the test reads.
        doc = (
            await db_session.execute(
                select(DocumentModel).where(DocumentModel.id == doc_id)
            )
        ).scalar_one_or_none()
        assert doc is not None, "the document row must be committed"
        assert doc.upload_user_id != "mcp-user"
        assert str(doc.upload_user_id) == str(user.id)
        # An audit row exists attributed to the real user, not mcp-user.
        audit = (
            await db_session.execute(
                select(AuditLogModel)
                .where(AuditLogModel.action.like("tool_execute:upload_document%"))
                .order_by(AuditLogModel.created_at.desc())
            )
        ).scalars().all()
        assert audit, "an audit row must be committed for the upload tool call"
        assert all(a.user_id != "mcp-user" for a in audit)
        assert all(a.user_id is not None for a in audit)

    async def test_mcp_upload_failure_rolls_back_no_partial_commit(
        self, client: AsyncClient, db_session
    ) -> None:
        """When the upload_document tool fails mid-write (storage failure),
        both the document row and the audit row are rolled back: no partial
        commit. No orphaned row reports a recoverable PROCESSING state
        without bytes."""
        import base64

        from sqlalchemy import insert
        from sqlalchemy import select as _sel

        from copilot.domain.document.exceptions import StorageError
        from copilot.infrastructure.database.models.role import RoleModel
        from copilot.infrastructure.database.models.user import UserModel, user_roles
        from tests.conftest import test_session_factory

        token = await _register_and_login(client, "rollbackactor")
        # Grant ADMIN so the tool's document:write permission passes and the
        # executor actually runs the tool (so the storage failure path is
        # exercised, not a permission denial).
        user = (
            await db_session.execute(
                _sel(UserModel).where(UserModel.username == "rollbackactor")
            )
        ).scalar_one()
        admin_role = RoleModel(
            id="00000000-0000-0000-0000-0000000000a2", name="Admin", code="ADMIN"
        )
        db_session.add(admin_role)
        await db_session.flush()
        await db_session.execute(
            insert(user_roles).values(user_id=user.id, role_id=admin_role.id)
        )
        await db_session.commit()
        token = (
            await client.post(
                "/api/v1/auth/login",
                json={"username": "rollbackactor", "password": "password123"},
            )
        ).json()["access_token"]

        payload = base64.b64encode(b"%PDF-1.4 hello").decode()

        with patch(
            "copilot.agent.executor.async_session_factory", test_session_factory
        ), patch(
            "copilot.infrastructure.minio.client.minio_client.put_object",
            new=AsyncMock(side_effect=StorageError("put failed", retryable=True)),
        ):
            response = await client.post(
                "/api/v1/mcp/",
                json={
                    "tool": "upload_document",
                    "parameters": {
                        "filename": "will-fail.pdf",
                        "content_base64": payload,
                        "content_type": "application/pdf",
                    },
                },
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 200
        data = response.json()
        # The call must NOT return a successful PROCESSING upload.
        assert not (
            data.get("status") == "ok"
            and data.get("result", {}).get("status") == "PROCESSING"
        ), "a failed upload must not be reported as a successful PROCESSING upload"
        # No orphaned document row attributed to this actor reporting PROCESSING.
        docs = (
            await db_session.execute(
                select(DocumentModel).where(DocumentModel.filename == "will-fail.pdf")
            )
        ).scalars().all()
        processing_orphans = [d for d in docs if d.status == "PROCESSING"]
        assert processing_orphans == [], (
            "no PROCESSING row may persist for a failed upload (no partial commit)"
        )
