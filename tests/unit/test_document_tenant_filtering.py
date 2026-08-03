"""Phase 1 / subtask S3 regression tests: document tenant filtering.

Closes the requirement-3 gap that the audit identified:

* ``DocumentModel.tenant_id`` existed but was never populated on upload and
  never read.
* ``DocumentDTO`` had no ``tenant_id`` field.
* ``DocumentRepository.list_documents`` / ``list_documents_by_ids`` /
  ``count_documents`` / ``get_accessible_doc_ids`` did NOT filter by tenant.

These tests assert the closed contract:

* upload persists ``ctx.tenant_id`` on the row.
* ``DocumentDTO`` carries ``tenant_id`` (default ``"default"`` for backward
  compatibility).
* ``list_documents`` / ``list_documents_by_ids`` / ``count_documents`` /
  ``get_accessible_doc_ids`` / ``find_by_hash`` are tenant-scoped when
  ``tenant_id`` is provided, and a no-op (unfiltered) when ``None`` (admin /
  legacy callers).
* ``DocumentService.list_for_principal`` / ``get_for_principal`` scope
  non-admin reads by ``ctx.tenant_id``; a cross-tenant document returns a
  consistent 404 (``DocumentNotFoundError``), never 403. Admins see all
  tenants.
* ``DocumentService.retry`` keeps the admin-only call signature (ctx optional)
  and applies tenant defense-in-depth when a non-admin ctx is supplied.

Self-contained: builds its own in-memory SQLite engine so it does not depend
on the shared app conftest or its pytest cache. External infra (MinIO /
RabbitMQ) is replaced by injected fakes.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from copilot.application.document.dto import DocumentDTO
from copilot.application.document.service import DocumentService
from copilot.domain.auth.value_objects import SecurityContext
from copilot.domain.document.entities import DocumentStatus
from copilot.domain.document.exceptions import DocumentNotFoundError
from copilot.infrastructure.database.models.base import Base
from copilot.infrastructure.database.models.document import (
    DocumentACLModel,
    DocumentModel,
)
from copilot.infrastructure.database.models.user import UserModel
from copilot.infrastructure.repositories.document import DocumentRepository

_PDF = b"%PDF-1.4 body"


class _FakeStorage:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    async def put_object(self, object_key, stream, length, content_type) -> None:
        data = stream.read(length) if hasattr(stream, "read") else bytes(stream)
        self.objects[object_key] = bytes(data)

    async def get_object(self, object_key) -> bytes:
        return self.objects[object_key]

    async def delete_object(self, object_key) -> None:
        self.objects.pop(object_key, None)

    async def head_object(self, object_key) -> dict:
        return {"exists": object_key in self.objects, "size": 0}


class _FakePublisher:
    def __init__(self) -> None:
        self.published: list[tuple[str, dict]] = []

    async def publish(self, routing_key, message) -> None:
        self.published.append((routing_key, message))


_ENGINE = create_async_engine("sqlite+aiosqlite://")
_SESSION = async_sessionmaker(_ENGINE, class_=AsyncSession, expire_on_commit=False)


@pytest_asyncio.fixture
async def session() -> Any:
    async with _ENGINE.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    async with _SESSION() as s:
        yield s
    async with _ENGINE.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


@pytest_asyncio.fixture
async def repo(session: AsyncSession) -> DocumentRepository:
    return DocumentRepository(session)


def _ctx(user_id: str = "user-1", *, tenant_id: str = "tenant-A", is_admin: bool = False) -> SecurityContext:
    return SecurityContext(user_id=user_id, tenant_id=tenant_id, is_admin=is_admin)


async def _seed_doc(
    repo: DocumentRepository,
    *,
    tenant_id: str = "tenant-A",
    upload_user_id: str = "user-1",
    document_hash: str = "h",
    status: str = DocumentStatus.READY.value,
) -> DocumentDTO:
    dto = DocumentDTO(
        id=str(uuid4()),
        title="t.pdf",
        filename="t.pdf",
        object_key=f"{tenant_id}/{upload_user_id}/k/t.pdf",
        file_size=1,
        file_type="pdf",
        document_hash=document_hash,
        upload_user_id=upload_user_id,
        tenant_id=tenant_id,
        status=status,
        version=1,
        retry_count=0,
    )
    created = await repo.create(dto)
    return created


# --------------------------------------------------------------------------- #
# DTO backward compatibility
# --------------------------------------------------------------------------- #


class TestDTOBackwardCompat:
    def test_tenant_id_defaults_to_default(self) -> None:
        d = DocumentDTO(
            id="1",
            title="t",
            filename="f",
            object_key="k",
            file_size=1,
            file_type="pdf",
            document_hash="h",
            upload_user_id="u",
            status="READY",
        )
        # default keeps legacy callers (which never set tenant_id) working.
        assert d.tenant_id == "default"

    def test_tenant_id_is_settable(self) -> None:
        d = DocumentDTO(
            id="1",
            title="t",
            filename="f",
            object_key="k",
            file_size=1,
            file_type="pdf",
            document_hash="h",
            upload_user_id="u",
            status="READY",
            tenant_id="tenant-A",
        )
        assert d.tenant_id == "tenant-A"


# --------------------------------------------------------------------------- #
# Repository: tenant filtering
# --------------------------------------------------------------------------- #


class TestRepositoryTenantFilter:
    async def test_create_persists_tenant_id(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        created = await _seed_doc(repo, tenant_id="tenant-A")
        await session.flush()
        # _to_dto maps model.tenant_id -> dto.tenant_id
        assert created.tenant_id == "tenant-A"
        # re-read confirms the column was persisted
        got = await repo.get_by_id(created.id)
        assert got is not None
        assert got.tenant_id == "tenant-A"

    async def test_create_defaults_tenant_when_none(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        # A DTO that explicitly omits tenant_id (default 'default') is persisted
        # with 'default' on the row (model column default).
        dto = DocumentDTO(
            id=str(uuid4()),
            title="t",
            filename="t.pdf",
            object_key="k",
            file_size=1,
            file_type="pdf",
            document_hash="h",
            upload_user_id="u",
            status=DocumentStatus.READY.value,
        )
        created = await repo.create(dto)
        await session.flush()
        assert created.tenant_id == "default"

    async def test_to_dto_maps_tenant_with_default_for_none(self) -> None:
        # A legacy row whose tenant_id column is NULL maps to 'default'.
        model = DocumentModel(
            id=str(uuid4()),
            title="t",
            filename="t.pdf",
            object_key="k",
            file_size=1,
            file_type="pdf",
            document_hash="h",
            upload_user_id="u",
            status="READY",
        )
        model.tenant_id = None
        from copilot.infrastructure.repositories.document import _to_dto

        dto = _to_dto(model)
        assert dto.tenant_id == "default"

    async def test_list_documents_filters_by_tenant(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        await _seed_doc(repo, tenant_id="tenant-A", document_hash="a")
        await _seed_doc(repo, tenant_id="tenant-B", document_hash="b")
        await session.flush()

        tenant_a = await repo.list_documents(0, 50, tenant_id="tenant-A")
        tenant_b = await repo.list_documents(0, 50, tenant_id="tenant-B")
        unfiltered = await repo.list_documents(0, 50, tenant_id=None)

        assert {d.tenant_id for d in tenant_a} == {"tenant-A"}
        assert {d.tenant_id for d in tenant_b} == {"tenant-B"}
        # None => no filter (admin / legacy) sees both tenants
        assert len(unfiltered) == 2

    async def test_count_documents_filters_by_tenant(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        await _seed_doc(repo, tenant_id="tenant-A", document_hash="a")
        await _seed_doc(repo, tenant_id="tenant-A", document_hash="a2")
        await _seed_doc(repo, tenant_id="tenant-B", document_hash="b")
        await session.flush()

        assert await repo.count_documents(tenant_id="tenant-A") == 2
        assert await repo.count_documents(tenant_id="tenant-B") == 1
        assert await repo.count_documents(tenant_id=None) == 3

    async def test_list_documents_by_ids_filters_by_tenant(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        a = await _seed_doc(repo, tenant_id="tenant-A", document_hash="a")
        b = await _seed_doc(repo, tenant_id="tenant-B", document_hash="b")
        await session.flush()

        # cross-tenant ids passed in, but tenant filter keeps only tenant-A's
        got = await repo.list_documents_by_ids([a.id, b.id], tenant_id="tenant-A")
        assert {d.id for d in got} == {a.id}
        # None => no filter
        all_got = await repo.list_documents_by_ids([a.id, b.id], tenant_id=None)
        assert {d.id for d in all_got} == {a.id, b.id}

    async def test_find_by_hash_filters_by_tenant(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        # Same user + hash in two tenants: tenant filter must select the right
        # row (defense in depth even though find_by_hash is already user-scoped).
        a = await _seed_doc(
            repo, tenant_id="tenant-A", upload_user_id="user-1", document_hash="dup"
        )
        b = await _seed_doc(
            repo, tenant_id="tenant-B", upload_user_id="user-1", document_hash="dup"
        )
        await session.flush()
        assert a.id != b.id

        found_a = await repo.find_by_hash("user-1", "dup", tenant_id="tenant-A")
        assert found_a is not None and found_a.id == a.id
        found_b = await repo.find_by_hash("user-1", "dup", tenant_id="tenant-B")
        assert found_b is not None and found_b.id == b.id
        # None => no tenant filter (legacy behavior): returns the first match.
        found_any = await repo.find_by_hash("user-1", "dup", tenant_id=None)
        assert found_any is not None

    async def test_get_accessible_doc_ids_filters_acl_leg_by_tenant(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        # tenant-A: a doc with an ACL entry for dept-1
        a = await _seed_doc(repo, tenant_id="tenant-A", document_hash="a")
        # tenant-B: a doc with an ACL entry for dept-1 (same dept, other tenant)
        b = await _seed_doc(repo, tenant_id="tenant-B", document_hash="b")
        await session.flush()
        session.add_all(
            [
                DocumentACLModel(
                    id=str(uuid4()), document_id=a.id, department_id="dept-1"
                ),
                DocumentACLModel(
                    id=str(uuid4()), document_id=b.id, department_id="dept-1"
                ),
            ]
        )
        await session.flush()

        tenant_a_ids = await repo.get_accessible_doc_ids(
            "dept-1", [], include_public=False, tenant_id="tenant-A"
        )
        tenant_b_ids = await repo.get_accessible_doc_ids(
            "dept-1", [], include_public=False, tenant_id="tenant-B"
        )
        unfiltered_ids = await repo.get_accessible_doc_ids(
            "dept-1", [], include_public=False, tenant_id=None
        )
        assert tenant_a_ids == [a.id]
        assert tenant_b_ids == [b.id]
        assert set(unfiltered_ids) == {a.id, b.id}

    async def test_get_accessible_doc_ids_filters_public_leg_by_tenant(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        # Two public docs (no ACL entries), one per tenant.
        a = await _seed_doc(repo, tenant_id="tenant-A", document_hash="a")
        b = await _seed_doc(repo, tenant_id="tenant-B", document_hash="b")
        await session.flush()

        # No department/role conditions -> only the public leg runs.
        tenant_a_ids = await repo.get_accessible_doc_ids(
            None, [], include_public=True, tenant_id="tenant-A"
        )
        tenant_b_ids = await repo.get_accessible_doc_ids(
            None, [], include_public=True, tenant_id="tenant-B"
        )
        assert tenant_a_ids == [a.id]
        assert tenant_b_ids == [b.id]

    async def test_get_accessible_doc_ids_supports_direct_user_acl(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        doc = await _seed_doc(
            repo,
            tenant_id="tenant-A",
            document_hash="user-private",
        )
        session.add(
            UserModel(
                id="employee-42",
                username="employee-42",
                email="employee-42@example.com",
                password_hash="x",
                status=1,
            )
        )
        await session.flush()
        session.add(
            DocumentACLModel(
                id=str(uuid4()),
                document_id=doc.id,
                user_id="employee-42",
            )
        )
        await session.flush()

        allowed = await repo.get_accessible_doc_ids(
            None,
            [],
            include_public=False,
            tenant_id="tenant-A",
            user_id="employee-42",
        )
        denied = await repo.get_accessible_doc_ids(
            None,
            [],
            include_public=False,
            tenant_id="tenant-A",
            user_id="employee-99",
        )
        assert allowed == [doc.id]
        assert denied == []


# --------------------------------------------------------------------------- #
# DocumentService: tenant scoping on reads
# --------------------------------------------------------------------------- #


def _service(session: AsyncSession) -> DocumentService:
    return DocumentService(
        session, storage=_FakeStorage(), publisher=_FakePublisher()
    )


class TestServiceUploadPersistsTenant:
    async def test_upload_persists_ctx_tenant_id(
        self, session: AsyncSession
    ) -> None:
        svc = _service(session)
        ctx = _ctx(user_id="user-1", tenant_id="tenant-A")
        doc = await svc.upload(ctx, "report.pdf", _PDF, "application/pdf")
        await session.flush()
        assert doc.tenant_id == "tenant-A"
        # object_key carries the tenant (existing behavior, unchanged)
        assert doc.object_key.startswith("tenant-A/user-1/")
        # row persisted with the tenant
        repo = DocumentRepository(session)
        got = await repo.get_by_id(doc.id)
        assert got is not None and got.tenant_id == "tenant-A"

    async def test_reupload_keeps_tenant(
        self, session: AsyncSession
    ) -> None:
        svc = _service(session)
        ctx = _ctx(user_id="user-1", tenant_id="tenant-A")
        first = await svc.upload(ctx, "report.pdf", _PDF, "application/pdf")
        await session.flush()
        second = await svc.upload(ctx, "report.pdf", _PDF, "application/pdf")
        await session.flush()
        assert second.tenant_id == "tenant-A"
        assert second.id == first.id


class TestServiceListForPrincipalTenantScope:
    async def test_non_admin_sees_only_own_tenant(
        self, session: AsyncSession, repo: DocumentRepository
    ) -> None:
        # Seed two docs owned by the SAME user but in DIFFERENT tenants.
        await _seed_doc(
            repo, tenant_id="tenant-A", upload_user_id="user-1", document_hash="a"
        )
        await _seed_doc(
            repo, tenant_id="tenant-B", upload_user_id="user-1", document_hash="b"
        )
        await session.flush()

        svc = _service(session)
        ctx_a = _ctx(user_id="user-1", tenant_id="tenant-A")
        docs, total = await svc.list_for_principal(ctx=ctx_a)
        # tenant-B doc must not leak even though user-1 owns it.
        assert total == 1
        assert all(d.tenant_id == "tenant-A" for d in docs)

    async def test_admin_sees_all_tenants(
        self, session: AsyncSession, repo: DocumentRepository
    ) -> None:
        await _seed_doc(repo, tenant_id="tenant-A", document_hash="a")
        await _seed_doc(repo, tenant_id="tenant-B", document_hash="b")
        await session.flush()

        svc = _service(session)
        admin = SecurityContext(user_id="admin", tenant_id="tenant-A", is_admin=True)
        docs, total = await svc.list_for_principal(ctx=admin)
        assert total == 2
        assert {d.tenant_id for d in docs} == {"tenant-A", "tenant-B"}


class TestServiceGetForPrincipalTenantScope:
    async def test_cross_tenant_returns_404_not_403(
        self, session: AsyncSession, repo: DocumentRepository
    ) -> None:
        # tenant-A doc owned by user-1; viewer in tenant-B has the doc id in
        # their accessible set (simulating an ACL leak across tenants) yet must
        # still be denied with a 404 (existence not leaked).
        a = await _seed_doc(
            repo, tenant_id="tenant-A", upload_user_id="user-1", document_hash="a"
        )
        await session.flush()
        svc = _service(session)
        cross = SecurityContext(
            user_id="user-2",
            tenant_id="tenant-B",
            accessible_document_ids=(a.id,),
        )
        with pytest.raises(DocumentNotFoundError):
            await svc.get_for_principal(a.id, ctx=cross)

    async def test_same_tenant_owner_can_see(
        self, session: AsyncSession, repo: DocumentRepository
    ) -> None:
        a = await _seed_doc(
            repo, tenant_id="tenant-A", upload_user_id="user-1", document_hash="a"
        )
        await session.flush()
        svc = _service(session)
        ctx = _ctx(user_id="user-1", tenant_id="tenant-A")
        got = await svc.get_for_principal(a.id, ctx=ctx)
        assert got.id == a.id

    async def test_admin_sees_cross_tenant(
        self, session: AsyncSession, repo: DocumentRepository
    ) -> None:
        a = await _seed_doc(
            repo, tenant_id="tenant-A", upload_user_id="user-1", document_hash="a"
        )
        await session.flush()
        svc = _service(session)
        admin = SecurityContext(
            user_id="admin", tenant_id="tenant-B", is_admin=True
        )
        got = await svc.get_for_principal(a.id, ctx=admin)
        assert got.id == a.id


class TestServiceRetryTenantDefense:
    async def test_retry_admin_only_signature_intact(
        self, session: AsyncSession, repo: DocumentRepository
    ) -> None:
        # The router calls retry(document_id) with no ctx; that signature MUST
        # keep working (admin-all when ctx is None).
        a = await _seed_doc(
            repo,
            tenant_id="tenant-A",
            upload_user_id="user-1",
            document_hash="a",
            status=DocumentStatus.FAILED.value,
        )
        await session.flush()
        svc = _service(session)
        # No ctx passed -> works (admin path).
        updated = await svc.retry(a.id)
        assert updated.status == DocumentStatus.PROCESSING.value
        assert updated.retry_count == 1

    async def test_retry_non_admin_cross_tenant_returns_404(
        self, session: AsyncSession, repo: DocumentRepository
    ) -> None:
        a = await _seed_doc(
            repo,
            tenant_id="tenant-A",
            upload_user_id="user-1",
            document_hash="a",
            status=DocumentStatus.FAILED.value,
        )
        await session.flush()
        svc = _service(session)
        cross = SecurityContext(user_id="user-2", tenant_id="tenant-B")
        with pytest.raises(DocumentNotFoundError):
            await svc.retry(a.id, ctx=cross)

    async def test_retry_non_admin_same_tenant_allowed(
        self, session: AsyncSession, repo: DocumentRepository
    ) -> None:
        a = await _seed_doc(
            repo,
            tenant_id="tenant-A",
            upload_user_id="user-1",
            document_hash="a",
            status=DocumentStatus.FAILED.value,
        )
        await session.flush()
        svc = _service(session)
        same = SecurityContext(user_id="user-2", tenant_id="tenant-A")
        updated = await svc.retry(a.id, ctx=same)
        assert updated.status == DocumentStatus.PROCESSING.value
