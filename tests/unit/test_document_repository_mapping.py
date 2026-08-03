"""Unit tests for the DocumentRepository ORM->DTO boundary mapping and the
``update_document`` port method (owned by phase-5 subtask t2).

Self-contained: builds its own in-memory SQLite engine so it does not depend on
the shared app conftest or its pytest cache. Verifies that:

* every port method on ``DocumentRepository`` returns :class:`DocumentDTO`
  (never an ORM ``DocumentModel``) - the application boundary contract.
* :meth:`DocumentRepository._to_dto` normalises ``id`` / ``created_at`` to
  ``str`` and defaults ``retry_count``/``version`` sanely.
* :meth:`DocumentRepository.update_document` persists the mutable DTO fields
  unconditionally (the re-upload / retry path) and raises
  :class:`DocumentNotFoundError` when no row matches the id.
* :meth:`DocumentRepository.update_acl` accepts the plain-descriptor dicts
  the application service produces (so the service imports no ORM models).
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from copilot.application.document.dto import DocumentDTO
from copilot.domain.document.entities import DocumentStatus
from copilot.domain.document.exceptions import DocumentNotFoundError
from copilot.infrastructure.database.models.base import Base
from copilot.infrastructure.database.models.document import DocumentACLModel
from copilot.infrastructure.repositories.document import DocumentRepository, _to_dto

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


async def _seed(
    repo: DocumentRepository,
    session: AsyncSession,
    *,
    status: str = DocumentStatus.UPLOADING.value,
    version: int = 1,
    retry_count: int | None = 0,
    document_hash: str = "h",
    upload_user_id: str = "user-1",
) -> DocumentDTO:
    dto = DocumentDTO(
        id=str(uuid4()),
        title="t.pdf",
        filename="t.pdf",
        object_key="default/user-1/k/t.pdf",
        file_size=42,
        file_type="pdf",
        document_hash=document_hash,
        upload_user_id=upload_user_id,
        status=status,
        version=version,
        retry_count=retry_count,
    )
    created = await repo.create(dto)
    await session.flush()
    return created


class TestToDtoMapping:
    async def test_create_returns_dto_not_orm(self, repo: DocumentRepository) -> None:
        dto = DocumentDTO(
            id=str(uuid4()),
            title="t",
            filename="t.pdf",
            object_key="k",
            file_size=1,
            file_type="pdf",
            document_hash="h",
            upload_user_id="u",
            status=DocumentStatus.UPLOADING.value,
        )
        out = await repo.create(dto)
        assert isinstance(out, DocumentDTO)
        assert out.id == dto.id
        assert out.status == DocumentStatus.UPLOADING.value
        # retry_count defaults to 0 when the DTO carries None.
        assert out.retry_count == 0

    async def test_get_by_id_returns_dto_or_none(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        created = await _seed(repo, session)
        got = await repo.get_by_id(created.id)
        assert isinstance(got, DocumentDTO)
        assert got.id == created.id
        assert await repo.get_by_id(str(uuid4())) is None

    async def test_find_by_hash_excludes_deleted_and_maps_dto(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        await _seed(
            repo, session, status=DocumentStatus.DELETED.value, document_hash="dup"
        )
        assert await repo.find_by_hash("user-1", "dup") is None
        active = await _seed(
            repo, session, status=DocumentStatus.READY.value, document_hash="dup2"
        )
        found = await repo.find_by_hash("user-1", "dup2")
        assert isinstance(found, DocumentDTO)
        assert found.id == active.id

    async def test_list_and_count_return_dtos(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        await _seed(repo, session, document_hash="a")
        await _seed(repo, session, document_hash="b")
        docs = await repo.list_documents(0, 10)
        assert docs and all(isinstance(d, DocumentDTO) for d in docs)
        assert await repo.count_documents() == 2
        by_ids = await repo.list_documents_by_ids([docs[0].id])
        assert len(by_ids) == 1 and isinstance(by_ids[0], DocumentDTO)

    async def test_list_count_and_id_lookup_exclude_soft_deleted_documents(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        active = await _seed(
            repo, session, status=DocumentStatus.READY.value, document_hash="active"
        )
        deleted = await _seed(
            repo,
            session,
            status=DocumentStatus.DELETED.value,
            document_hash="deleted",
        )

        listed = await repo.list_documents(0, 10)
        assert [item.id for item in listed] == [active.id]
        assert await repo.count_documents() == 1
        assert await repo.list_documents_by_ids([active.id, deleted.id]) == [active]

    def test_to_dto_normalizes_id_and_created_at(self) -> None:
        # Construct an ORM row directly (no DB) to assert the pure mapper.
        from datetime import datetime

        from copilot.infrastructure.database.models.document import DocumentModel

        model = DocumentModel(
            id=str(uuid4()),
            title="t",
            filename="t.pdf",
            object_key="k",
            file_size=7,
            file_type="pdf",
            document_hash="h",
            upload_user_id="u",
            status="READY",
            version=3,
            retry_count=2,
        )
        model.created_at = datetime(2026, 1, 2, 3, 4, 5)
        dto = _to_dto(model)
        assert isinstance(dto, DocumentDTO)
        assert isinstance(dto.id, str)
        assert dto.version == 3
        assert dto.retry_count == 2
        assert dto.created_at == "2026-01-02T03:04:05"


class TestUpdateDocument:
    async def test_update_document_persists_fields_unconditionally(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        # READY -> PROCESSING is illegal via the guard, but update_document
        # intentionally bypasses it (re-upload / retry path).
        created = await _seed(repo, session, status=DocumentStatus.READY.value, version=1)
        updated = DocumentDTO(
            id=created.id,
            title="renamed.pdf",
            filename="renamed.pdf",
            object_key=created.object_key,
            file_size=99,
            file_type="pdf",
            document_hash=created.document_hash,
            upload_user_id=created.upload_user_id,
            status=DocumentStatus.PROCESSING.value,
            version=2,
            retry_count=1,
        )
        out = await repo.update_document(updated)
        await session.flush()
        assert isinstance(out, DocumentDTO)
        assert out.status == DocumentStatus.PROCESSING.value
        assert out.version == 2
        assert out.retry_count == 1
        assert out.title == "renamed.pdf"
        # re-read confirms persistence
        refreshed = await repo.get_by_id(created.id)
        assert refreshed is not None
        assert refreshed.version == 2
        assert refreshed.status == DocumentStatus.PROCESSING.value

    async def test_update_document_not_found_raises(
        self, repo: DocumentRepository
    ) -> None:
        ghost = DocumentDTO(
            id=str(uuid4()),
            title="g",
            filename="g.pdf",
            object_key="k",
            file_size=1,
            file_type="pdf",
            document_hash="h",
            upload_user_id="u",
            status=DocumentStatus.PROCESSING.value,
        )
        with pytest.raises(DocumentNotFoundError):
            await repo.update_document(ghost)


class TestUpdateAclFromDescriptors:
    async def test_update_acl_accepts_plain_dicts(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        from sqlalchemy import select

        created = await _seed(repo, session)
        await session.flush()
        entries = [
            {"id": str(uuid4()), "document_id": created.id, "department_id": "dept-1"},
            {"id": str(uuid4()), "document_id": created.id, "role_id": "role-1"},
        ]
        await repo.update_acl(created.id, entries)
        await session.flush()
        result = await session.execute(
            select(DocumentACLModel).where(DocumentACLModel.document_id == created.id)
        )
        rows = list(result.scalars().all())
        assert len(rows) == 2
        assert {r.department_id for r in rows} == {"dept-1", None}
        assert {r.role_id for r in rows} == {None, "role-1"}

    async def test_update_acl_replaces_existing(
        self, repo: DocumentRepository, session: AsyncSession
    ) -> None:
        from sqlalchemy import select

        created = await _seed(repo, session)
        await session.flush()
        await repo.update_acl(
            created.id,
            [{"id": str(uuid4()), "document_id": created.id, "department_id": "d-old"}],
        )
        await session.flush()
        await repo.update_acl(
            created.id,
            [{"id": str(uuid4()), "document_id": created.id, "role_id": "r-new"}],
        )
        await session.flush()
        result = await session.execute(
            select(DocumentACLModel).where(DocumentACLModel.document_id == created.id)
        )
        rows = list(result.scalars().all())
        assert len(rows) == 1
        assert rows[0].role_id == "r-new"
