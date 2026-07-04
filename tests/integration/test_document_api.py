"""Integration tests for Document API — tests full HTTP flow against test database."""

import pytest
from httpx import AsyncClient
from sqlalchemy import insert

from copilot.infrastructure.database.models.base import Base
from copilot.infrastructure.database.models.role import RoleModel
from copilot.infrastructure.database.models.user import user_roles


class TestDocumentUpload:
    async def test_upload_requires_auth(self, client: AsyncClient) -> None:
        response = await client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.txt", b"hello world", "text/plain")},
        )
        assert response.status_code in (401, 403)

    async def test_upload_invalid_file_type(self, client: AsyncClient) -> None:
        # Register + login first
        await client.post(
            "/api/v1/auth/register",
            json={"username": "docuser", "email": "doc@example.com", "password": "password123"},
        )
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "docuser", "password": "password123"},
        )
        token = login_resp.json()["access_token"]

        response = await client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.exe", b"malicious", "application/octet-stream")},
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
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "uploaduser", "password": "password123"},
        )
        token = login_resp.json()["access_token"]

        response = await client.post(
            "/api/v1/documents/upload",
            files={"file": ("report.txt", b"Hello World", "text/plain")},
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
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "pdfuser", "password": "password123"},
        )
        token = login_resp.json()["access_token"]

        response = await client.post(
            "/api/v1/documents/upload",
            files={"file": ("doc.pdf", b"%PDF-fake-content", "application/pdf")},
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
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "listuser", "password": "password123"},
        )
        token = login_resp.json()["access_token"]

        # Upload a document first
        await client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.txt", b"content", "text/plain")},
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
        from copilot.infrastructure.database.models.user import UserModel
        from sqlalchemy import select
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

    async def test_update_acl_requires_admin(self, client: AsyncClient) -> None:
        """Non-ADMIN users must receive 403."""
        await client.post(
            "/api/v1/auth/register",
            json={"username": "normaluser", "email": "normal@example.com", "password": "password123"},
        )
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "normaluser", "password": "password123"},
        )
        token = login_resp.json()["access_token"]

        # Upload a document
        upload_resp = await client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.txt", b"content", "text/plain")},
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
