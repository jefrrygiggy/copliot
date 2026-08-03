"""Cross-user / cross-tenant document isolation security tests (requirement 3).

Locks the contract that the document read APIs never leak a document owned by
another tenant / user to a non-admin:

  * (a) a non-admin cannot ``GET /api/v1/documents/{other_tenant_doc_id}`` ->
    ``DocumentNotFoundError`` -> 404 (existence is NOT leaked, never 403).
  * (b) ``GET /api/v1/documents`` for a non-admin returns only documents in
    their own tenant that they may see (own uploads / accessible set); a
    cross-tenant document never appears in the listing.
  * (c) an admin sees across tenants (the admin path skips the tenant filter).

These are API-integration tests over the real FastAPI app. They build their
own in-memory SQLite engine + session factory (mirroring
``tests/security/test_auth_boundary.py``) and override ``get_uow`` /
``get_security_context`` so no Postgres / Redis / MinIO is required. The
``SecurityContext`` is injected directly (rather than derived from a seeded
role graph) so the tenant under test is explicit and stable regardless of the
global ``DEFAULT_TENANT_ID`` setting.

Exercises S3: ``DocumentService.get_for_principal`` / ``list_for_principal``
tenant scoping plus the document router's 404 mapping.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any
from uuid import uuid4

import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from copilot.dependencies import get_uow
from copilot.domain.auth.value_objects import SecurityContext
from copilot.domain.document.entities import DocumentStatus
from copilot.infrastructure.database.models.base import Base
from copilot.infrastructure.database.models.document import DocumentModel
from copilot.infrastructure.database.unit_of_work import SqlAlchemyUnitOfWork
from copilot.interfaces.users.router import get_security_context
from copilot.main import app

# Dedicated in-memory engine so document seeding never collides with the
# shared autouse schema fixture in tests/conftest.py.
_ENGINE = create_async_engine("sqlite+aiosqlite://")
_SESSION = async_sessionmaker(_ENGINE, class_=AsyncSession, expire_on_commit=False)


def _ctx(
    user_id: str = "user-a",
    *,
    tenant_id: str = "tenant-A",
    is_admin: bool = False,
    accessible: tuple[str, ...] = (),
) -> SecurityContext:
    return SecurityContext(
        user_id=user_id,
        tenant_id=tenant_id,
        is_admin=is_admin,
        accessible_document_ids=accessible,
    )


async def _seed_document(
    session: AsyncSession,
    *,
    tenant_id: str,
    upload_user_id: str,
    document_hash: str,
    status: str = DocumentStatus.READY.value,
) -> str:
    """Insert a document row directly and return its id."""
    doc_id = str(uuid4())
    session.add(
        DocumentModel(
            id=doc_id,
            title=f"doc-{document_hash}",
            filename=f"{document_hash}.pdf",
            object_key=f"{tenant_id}/{upload_user_id}/k/{document_hash}.pdf",
            file_size=1,
            file_type="pdf",
            document_hash=document_hash,
            upload_user_id=upload_user_id,
            tenant_id=tenant_id,
            status=status,
            version=1,
            retry_count=0,
        )
    )
    await session.flush()
    return doc_id


@pytest_asyncio.fixture
async def schema() -> AsyncGenerator[None, None]:
    async with _ENGINE.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with _ENGINE.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


def _install_overrides(ctx: SecurityContext) -> None:
    """Wire the app's get_uow + get_security_context to the test engine/ctx."""

    async def _override_uow() -> Any:
        async with SqlAlchemyUnitOfWork(_SESSION) as uow:
            yield uow

    async def _override_ctx() -> SecurityContext:
        return ctx

    app.dependency_overrides[get_uow] = _override_uow
    app.dependency_overrides[get_security_context] = _override_ctx


def _clear_overrides() -> None:
    app.dependency_overrides.pop(get_uow, None)
    app.dependency_overrides.pop(get_security_context, None)


class TestCrossTenantDocumentAccess:
    """A non-admin must not read or list a document owned by another tenant."""

    async def test_cross_tenant_get_returns_404(self, schema: None) -> None:
        async with _SESSION() as db:
            other_doc_id = await _seed_document(
                db,
                tenant_id="tenant-B",
                upload_user_id="user-b",
                document_hash="b-doc",
            )
            await db.commit()

        # Non-admin viewer in tenant-A (even with the foreign doc id in their
        # accessible set, simulating an ACL leak) must still get a 404:
        # existence is never leaked.
        ctx = _ctx(
            user_id="user-a",
            tenant_id="tenant-A",
            accessible=(other_doc_id,),
        )
        _install_overrides(ctx)
        try:
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                resp = await ac.get(f"/api/v1/documents/{other_doc_id}")
            assert resp.status_code == 404
            # 403 would leak existence; assert it is not forbidden.
            assert resp.status_code != 403
        finally:
            _clear_overrides()

    async def test_same_tenant_owner_get_returns_200(self, schema: None) -> None:
        async with _SESSION() as db:
            own_doc_id = await _seed_document(
                db,
                tenant_id="tenant-A",
                upload_user_id="user-a",
                document_hash="a-doc",
            )
            await db.commit()

        # Non-admin uploader can read their own same-tenant document.
        ctx = _ctx(user_id="user-a", tenant_id="tenant-A")
        _install_overrides(ctx)
        try:
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                resp = await ac.get(f"/api/v1/documents/{own_doc_id}")
            assert resp.status_code == 200
            assert resp.json()["id"] == own_doc_id
        finally:
            _clear_overrides()

    async def test_cross_tenant_doc_not_in_listing(self, schema: None) -> None:
        async with _SESSION() as db:
            own = await _seed_document(
                db,
                tenant_id="tenant-A",
                upload_user_id="user-a",
                document_hash="own-a",
            )
            foreign = await _seed_document(
                db,
                tenant_id="tenant-B",
                upload_user_id="user-a",  # same uploader, different tenant
                document_hash="foreign-b",
            )
            await db.commit()

        # Non-admin in tenant-A: sees their own tenant-A doc, never the
        # tenant-B doc (even though they uploaded it).
        ctx = _ctx(user_id="user-a", tenant_id="tenant-A")
        _install_overrides(ctx)
        try:
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                resp = await ac.get("/api/v1/documents?limit=50")
            assert resp.status_code == 200
            ids = {d["id"] for d in resp.json()}
            assert own in ids
            assert foreign not in ids
        finally:
            _clear_overrides()

    async def test_missing_document_get_returns_404(self, schema: None) -> None:
        # A genuinely missing id returns the same 404 as a cross-tenant one
        # (existence never leaked). Locks consistency between "missing" and
        # "exists but inaccessible".
        ctx = _ctx(user_id="user-a", tenant_id="tenant-A")
        _install_overrides(ctx)
        try:
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                resp = await ac.get(f"/api/v1/documents/{uuid4()}")
            assert resp.status_code == 404
        finally:
            _clear_overrides()


class TestAdminSeesAcrossTenants:
    """Admins (``ctx.is_admin``) bypass the tenant filter and see all docs."""

    async def test_admin_reads_cross_tenant_doc(self, schema: None) -> None:
        async with _SESSION() as db:
            foreign_doc_id = await _seed_document(
                db,
                tenant_id="tenant-B",
                upload_user_id="user-b",
                document_hash="admin-b",
            )
            await db.commit()

        # Admin viewer in tenant-A can read a tenant-B document.
        admin = _ctx(user_id="admin", tenant_id="tenant-A", is_admin=True)
        _install_overrides(admin)
        try:
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                resp = await ac.get(f"/api/v1/documents/{foreign_doc_id}")
            assert resp.status_code == 200
            assert resp.json()["id"] == foreign_doc_id
        finally:
            _clear_overrides()

    async def test_admin_listing_includes_all_tenants(self, schema: None) -> None:
        async with _SESSION() as db:
            await _seed_document(
                db,
                tenant_id="tenant-A",
                upload_user_id="user-a",
                document_hash="a",
            )
            await _seed_document(
                db,
                tenant_id="tenant-B",
                upload_user_id="user-b",
                document_hash="b",
            )
            await db.commit()

        admin = _ctx(user_id="admin", tenant_id="tenant-A", is_admin=True)
        _install_overrides(admin)
        try:
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                resp = await ac.get("/api/v1/documents?limit=50")
            assert resp.status_code == 200
            # Admin sees both tenants' documents.
            assert len(resp.json()) == 2
        finally:
            _clear_overrides()
