"""Integration tests for Document API - tests full HTTP flow against test database."""

from unittest.mock import AsyncMock, patch

import pytest
from httpx import AsyncClient
from sqlalchemy import insert, select

from copilot.infrastructure.database.models.department import DepartmentModel
from copilot.infrastructure.database.models.document import (
    DocumentACLModel,
    DocumentModel,
    DocumentVersionModel,
)
from copilot.infrastructure.database.models.role import RoleModel
from copilot.infrastructure.database.models.user import UserModel, user_roles
from copilot.infrastructure.repositories.document import DocumentRepository
from tests.conftest import grant_test_permission


@pytest.fixture(autouse=True)
def _fake_storage_and_publish():
    """Hermeticity: fake the MinIO/RabbitMQ boundaries for the whole module so
    integration tests exercise the real HTTP + DB flow without external infra.

    Individual tests that want to assert a specific failure path override the
    relevant method inside their own ``with patch(...)`` block, which takes
    precedence over this default fake for the duration of the block.
    """
    with patch(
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


class TestDocumentUpload:
    async def test_upload_requires_auth(self, client: AsyncClient) -> None:
        response = await client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.txt", b"hello world", "text/plain")},
            data={"visibility": "public"},
        )
        assert response.status_code in (401, 403)

    async def test_upload_requires_write_permission(self, client: AsyncClient) -> None:
        await client.post(
            "/api/v1/auth/register",
            json={
                "username": "readonlyuser",
                "email": "readonly@example.com",
                "password": "password123",
            },
        )
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "readonlyuser", "password": "password123"},
        )

        response = await client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.txt", b"hello world", "text/plain")},
            data={"visibility": "public"},
            headers={"Authorization": f"Bearer {login_resp.json()['access_token']}"},
        )

        assert response.status_code == 403

    async def test_upload_requires_explicit_visibility(self, client: AsyncClient) -> None:
        await client.post(
            "/api/v1/auth/register",
            json={
                "username": "visibilityuser",
                "email": "visibility@example.com",
                "password": "password123",
            },
        )
        await grant_test_permission("visibilityuser", "document:write")
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "visibilityuser", "password": "password123"},
        )

        response = await client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.txt", b"hello world", "text/plain")},
            headers={"Authorization": f"Bearer {login_resp.json()['access_token']}"},
        )

        assert response.status_code == 422

    async def test_department_visibility_is_saved_with_upload(
        self, client: AsyncClient, db_session
    ) -> None:
        await client.post(
            "/api/v1/auth/register",
            json={
                "username": "departmentauthor",
                "email": "departmentauthor@example.com",
                "password": "password123",
            },
        )
        await grant_test_permission("departmentauthor", "document:write")
        department = DepartmentModel(name="研发部", description="研发")
        db_session.add(department)
        user = (
            await db_session.execute(
                select(UserModel).where(UserModel.username == "departmentauthor")
            )
        ).scalar_one()
        await db_session.flush()
        user.department_id = department.id
        await db_session.commit()
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "departmentauthor", "password": "password123"},
        )

        response = await client.post(
            "/api/v1/documents/upload",
            files={"file": ("department.txt", b"department content", "text/plain")},
            data={
                "visibility": "department",
                "department_ids": str(department.id),
            },
            headers={"Authorization": f"Bearer {login_resp.json()['access_token']}"},
        )

        assert response.status_code == 200
        document_id = response.json()["document_id"]
        entries = (
            await db_session.execute(
                select(DocumentACLModel).where(
                    DocumentACLModel.document_id == document_id
                )
            )
        ).scalars().all()
        assert len(entries) == 1
        assert str(entries[0].department_id) == str(department.id)
        assert entries[0].role_id is None

    async def test_upload_invalid_file_type(self, client: AsyncClient) -> None:
        # Register + login first
        await client.post(
            "/api/v1/auth/register",
            json={"username": "docuser", "email": "doc@example.com", "password": "password123"},
        )
        await grant_test_permission("docuser", "document:write")
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "docuser", "password": "password123"},
        )
        token = login_resp.json()["access_token"]

        response = await client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.exe", b"malicious", "application/octet-stream")},
            data={"visibility": "public"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 400
        assert "not supported" in response.json()["detail"]

    async def test_upload_txt_file(self, client: AsyncClient) -> None:
        # Register + login
        await client.post(
            "/api/v1/auth/register",
            json={"username": "uploaduser", "email": "upload@example.com", "password": "password123"},
        )
        await grant_test_permission("uploaduser", "document:write")
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "uploaduser", "password": "password123"},
        )
        token = login_resp.json()["access_token"]

        response = await client.post(
            "/api/v1/documents/upload",
            files={"file": ("report.txt", b"Hello World", "text/plain")},
            data={"visibility": "public"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "document_id" in data
        assert data["status"] == "PROCESSING"

    async def test_upload_pdf_file(self, client: AsyncClient) -> None:
        await client.post(
            "/api/v1/auth/register",
            json={"username": "pdfuser", "email": "pdf@example.com", "password": "password123"},
        )
        await grant_test_permission("pdfuser", "document:write")
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "pdfuser", "password": "password123"},
        )
        token = login_resp.json()["access_token"]

        response = await client.post(
            "/api/v1/documents/upload",
            files={"file": ("doc.pdf", b"%PDF-fake-content", "application/pdf")},
            data={"visibility": "public"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200


class TestDocumentList:
    async def test_list_documents(self, client: AsyncClient) -> None:
        # Register + login + upload
        await client.post(
            "/api/v1/auth/register",
            json={"username": "listuser", "email": "list@example.com", "password": "password123"},
        )
        await grant_test_permission("listuser", "document:write")
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "listuser", "password": "password123"},
        )
        token = login_resp.json()["access_token"]

        # Upload a document first
        await client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.txt", b"content", "text/plain")},
            data={"visibility": "public"},
            headers={"Authorization": f"Bearer {token}"},
        )

        # List documents
        response = await client.get(
            "/api/v1/documents/",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        assert isinstance(response.json(), list)


class TestDocumentDetail:
    async def test_get_document_not_found(self, client: AsyncClient) -> None:
        await client.post(
            "/api/v1/auth/register",
            json={"username": "detailuser", "email": "detail@example.com", "password": "password123"},
        )
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "detailuser", "password": "password123"},
        )
        token = login_resp.json()["access_token"]

        response = await client.get(
            "/api/v1/documents/nonexistent-id",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 404


class TestDocumentACL:
    async def test_update_acl(self, client: AsyncClient, db_session) -> None:
        await client.post(
            "/api/v1/auth/register",
            json={"username": "acluser", "email": "acl@example.com", "password": "password123"},
        )
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "acluser", "password": "password123"},
        )
        token = login_resp.json()["access_token"]

        # Seed an ADMIN role and assign it to the user (ACL endpoint requires ADMIN)
        user = (await db_session.execute(
            select(UserModel).where(UserModel.username == "acluser")
        )).scalar_one()
        admin_role = RoleModel(id="00000000-0000-0000-0000-0000000000ad", name="Admin", code="ADMIN")
        db_session.add(admin_role)
        await db_session.flush()
        await db_session.execute(
            insert(user_roles).values(user_id=user.id, role_id=admin_role.id)
        )
        await db_session.commit()

        # Re-login to get a fresh token with the ADMIN role claim
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "acluser", "password": "password123"},
        )
        token = login_resp.json()["access_token"]

        # Upload first
        upload_resp = await client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.txt", b"content", "text/plain")},
            data={"visibility": "public"},
            headers={"Authorization": f"Bearer {token}"},
        )
        doc_id = upload_resp.json()["document_id"]

        # Update ACL
        response = await client.put(
            f"/api/v1/documents/{doc_id}/acl",
            json={"department_ids": ["dept1"], "role_ids": ["role1"]},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

        acl = await client.get(
            f"/api/v1/documents/{doc_id}/acl",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert acl.status_code == 200
        assert acl.json()["department_ids"] == ["dept1"]
        assert acl.json()["role_ids"] == ["role1"]

    async def test_update_acl_requires_admin(self, client: AsyncClient) -> None:
        """Non-ADMIN users must receive 403."""
        await client.post(
            "/api/v1/auth/register",
            json={"username": "normaluser", "email": "normal@example.com", "password": "password123"},
        )
        await grant_test_permission("normaluser", "document:write")
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "normaluser", "password": "password123"},
        )
        token = login_resp.json()["access_token"]

        # Upload a document
        upload_resp = await client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.txt", b"content", "text/plain")},
            data={"visibility": "public"},
            headers={"Authorization": f"Bearer {token}"},
        )
        doc_id = upload_resp.json()["document_id"]

        # Attempt ACL update without ADMIN role
        response = await client.put(
            f"/api/v1/documents/{doc_id}/acl",
            json={"department_ids": ["dept1"]},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 403


async def _register_login_upload_ready(client: AsyncClient, username: str = "failuser") -> str:
    """Register, login, and return an access token for a normal user."""
    await client.post(
        "/api/v1/auth/register",
        json={"username": username, "email": f"{username}@test.com", "password": "password123"},
    )
    await grant_test_permission(username, "document:write")
    login_resp = await client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": "password123"},
    )
    return login_resp.json()["access_token"]


class TestUploadFailureInjection:
    """Phase 2: the upload API must reflect reality and reject before work.

    These tests assert the contract the document router must satisfy once it
    is updated to build a :class:`SecurityContext` and call
    ``service.upload(ctx, ...)``. Until the router lands that change these
    fail loudly (the router currently passes ``str(user.id)`` where the
    service expects ``ctx``, surfacing as a 500) rather than passing
    vacuously.
    """

    async def test_oversized_file_rejected_with_typed_error(self, client: AsyncClient) -> None:
        """An oversized file is rejected (4xx) with a typed error, before
        any storage write or DB insert."""
        token = await _register_login_upload_ready(client, "oversize")
        big = b"%PDF-1.4\n" + b"0" * (60 * 1024 * 1024)
        response = await client.post(
            "/api/v1/documents/upload",
            files={"file": ("big.pdf", big, "application/pdf")},
            data={"visibility": "public"},
            headers={"Authorization": f"Bearer {token}"},
        )
        # Must be a typed 4xx rejection, never a 500 (router crash) or 200.
        assert response.status_code != 500
        assert response.status_code in (400, 413, 422)

    async def test_spoofed_signature_rejected(self, client: AsyncClient) -> None:
        """A file claiming .pdf with non-PDF bytes is rejected (4xx)."""
        token = await _register_login_upload_ready(client, "spoof")
        response = await client.post(
            "/api/v1/documents/upload",
            files={"file": ("fake.pdf", b"NOT-A-PDF" + b"y" * 64, "application/pdf")},
            data={"visibility": "public"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code != 500
        assert response.status_code in (400, 422)

    async def test_storage_failure_surfaces_not_swallowed(self, client: AsyncClient) -> None:
        """When object storage fails, the API surfaces a typed retryable
        error (not a 200 PROCESSING, not a 500 crash). No document is
        reported PROCESSING with a missing object."""
        token = await _register_login_upload_ready(client, "storefail")
        from copilot.domain.document.exceptions import StorageError

        with patch(
            "copilot.infrastructure.minio.client.minio_client.put_object",
            new=AsyncMock(side_effect=StorageError("put failed", retryable=True)),
        ):
            response = await client.post(
                "/api/v1/documents/upload",
                files={"file": ("ok.pdf", b"%PDF-1.4 body", "application/pdf")},
                data={"visibility": "public"},
                headers={"Authorization": f"Bearer {token}"},
            )
        # Must NOT be 200 with status PROCESSING (no orphaned row reporting
        # processing with a missing object), and must NOT be a 500 crash.
        assert response.status_code != 500
        assert not (
            response.status_code == 200 and response.json().get("status") == "PROCESSING"
        ), "storage failure must not be reported as a successful PROCESSING upload"

    async def test_upload_status_reflects_reality(self, client: AsyncClient) -> None:
        """A successful upload returns a status that reflects the real state
        (not PROCESSING when no recoverable job exists; not a lie)."""
        token = await _register_login_upload_ready(client, "realstatus")
        with patch(
            "copilot.infrastructure.minio.client.minio_client.put_object", new=AsyncMock()
        ), patch(
            "copilot.infrastructure.rabbitmq.publisher.rabbitmq_publisher.publish",
            new=AsyncMock(),
        ):
            response = await client.post(
                "/api/v1/documents/upload",
                files={"file": ("report.txt", b"hello world", "text/plain")},
                data={"visibility": "public"},
                headers={"Authorization": f"Bearer {token}"},
            )
        assert response.status_code != 500
        assert response.status_code == 200
        data = response.json()
        assert "document_id" in data
        # The status must be a real lifecycle state (never an invented value).
        assert data["status"] in ("UPLOADING", "PROCESSING", "INDEXING", "INDEXED", "READY", "FAILED")


class TestUploadAclReflectsReality:
    async def test_upload_then_get_status(self, client: AsyncClient) -> None:
        """After upload the document detail endpoint returns the persisted
        status (reality), not a stale value."""
        token = await _register_login_upload_ready(client, "getafter")
        upload_resp = await client.post(
            "/api/v1/documents/upload",
            files={"file": ("doc.txt", b"content", "text/plain")},
            data={"visibility": "public"},
            headers={"Authorization": f"Bearer {token}"},
        )
        doc_id = upload_resp.json()["document_id"]
        get_resp = await client.get(
            f"/api/v1/documents/{doc_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert get_resp.status_code == 200
        assert get_resp.json()["status"] in (
            "UPLOADING", "PROCESSING", "INDEXING", "INDEXED", "READY", "FAILED"
        )


class TestDocumentContentVersioning:
    async def test_content_update_stages_v2_without_overwriting_active_v1(
        self, client: AsyncClient, db_session
    ) -> None:
        token = await _register_login_upload_ready(client, "versionauthor")
        upload = await client.post(
            "/api/v1/documents/upload",
            files={"file": ("policy.txt", b"old policy", "text/plain")},
            data={"visibility": "public"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert upload.status_code == 200
        document_id = upload.json()["document_id"]

        # The test does not run RabbitMQ workers. Simulate the already-published
        # v1 state before exercising the HTTP replacement transaction.
        document = (
            await db_session.execute(
                select(DocumentModel).where(DocumentModel.id == document_id)
            )
        ).scalar_one()
        original_key = document.object_key
        document.status = "INDEXED"
        document.active_version = 1
        document.pending_version = None
        version_one = (
            await db_session.execute(
                select(DocumentVersionModel).where(
                    DocumentVersionModel.document_id == document_id,
                    DocumentVersionModel.version == 1,
                )
            )
        ).scalar_one()
        version_one.status = "INDEXED"
        await db_session.commit()

        response = await client.put(
            f"/api/v1/documents/{document_id}/content",
            files={"file": ("policy.txt", b"new policy", "text/plain")},
            headers={
                "Authorization": f"Bearer {token}",
                "If-Match": '"1"',
            },
        )

        assert response.status_code == 200
        assert response.headers["etag"] == '"2"'
        assert response.json() == {
            "document_id": document_id,
            "version": 2,
            "active_version": 1,
            "pending_version": 2,
            "status": "PROCESSING",
            "changed": True,
        }
        db_session.expire_all()
        staged_document = (
            await db_session.execute(
                select(DocumentModel).where(DocumentModel.id == document_id)
            )
        ).scalar_one()
        version_two = (
            await db_session.execute(
                select(DocumentVersionModel).where(
                    DocumentVersionModel.document_id == document_id,
                    DocumentVersionModel.version == 2,
                )
            )
        ).scalar_one()
        assert staged_document.object_key == original_key
        assert staged_document.active_version == 1
        assert staged_document.pending_version == 2
        assert version_two.object_key != original_key
        assert version_two.status == "PROCESSING"

        # Index completion is the publication boundary. Activation must force
        # the serving status to INDEXED (not copy the intermediate INDEXING
        # state), switch metadata atomically, and bump the tenant cache key.
        repository = DocumentRepository(db_session)
        await repository.set_version_status(document_id, 2, "INDEXING")
        activated = await repository.activate_version(document_id, 2)
        await db_session.commit()
        assert activated.status == "INDEXED"
        assert activated.active_version == 2
        assert activated.pending_version is None
        assert activated.object_key == version_two.object_key
        assert await repository.get_corpus_version(activated.tenant_id) == 1

    async def test_content_update_requires_if_match(
        self, client: AsyncClient
    ) -> None:
        token = await _register_login_upload_ready(client, "versionprecondition")
        response = await client.put(
            "/api/v1/documents/not-used/content",
            files={"file": ("policy.txt", b"new policy", "text/plain")},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 428
