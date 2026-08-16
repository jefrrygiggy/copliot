from __future__ import annotations

import hashlib
from dataclasses import replace
from typing import Any

import pytest

from copilot.application.document.dto import DocumentDTO, DocumentVersionDTO
from copilot.application.document.service import DocumentService
from copilot.domain.auth.value_objects import SecurityContext
from copilot.domain.document.exceptions import (
    DocumentNotFoundError,
    DocumentVersionConflictError,
)


class _Repo:
    def __init__(self, document: DocumentDTO) -> None:
        self.document = document
        self.staged: list[DocumentVersionDTO] = []
        self.fail_stage = False

    async def get_by_id(self, document_id: str) -> DocumentDTO | None:
        return self.document if document_id == self.document.id else None

    async def stage_content_update(
        self,
        document_id: str,
        expected_version: int,
        version: DocumentVersionDTO,
    ) -> DocumentDTO:
        if self.fail_stage or expected_version != self.document.version:
            raise DocumentVersionConflictError(
                expected_version=expected_version,
                actual_version=self.document.version,
            )
        self.staged.append(version)
        self.document = replace(
            self.document,
            version=version.version,
            pending_version=version.version,
        )
        return self.document


class _Uow:
    def __init__(self, repo: _Repo) -> None:
        self.document_repo = repo


class _Storage:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.deleted: list[str] = []

    async def put_object(
        self, object_key: str, stream: Any, length: int, content_type: str
    ) -> None:
        del content_type
        self.objects[object_key] = stream.read(length)

    async def delete_object(self, object_key: str) -> None:
        self.deleted.append(object_key)
        self.objects.pop(object_key, None)


class _Publisher:
    def __init__(self) -> None:
        self.messages: list[tuple[str, dict[str, Any]]] = []

    async def publish(self, routing_key: str, message: dict[str, Any]) -> None:
        self.messages.append((routing_key, message))


def _document() -> DocumentDTO:
    return DocumentDTO(
        id="doc-1",
        title="Policy",
        filename="policy.txt",
        object_key="tenant-1/user-1/doc-1/v1/policy.txt",
        file_size=3,
        file_type="txt",
        document_hash=hashlib.sha256(b"old").hexdigest(),
        upload_user_id="user-1",
        tenant_id="tenant-1",
        status="READY",
        version=1,
        active_version=1,
        pending_version=None,
    )


def _context(*, user_id: str = "user-1", tenant_id: str = "tenant-1") -> SecurityContext:
    return SecurityContext(user_id=user_id, tenant_id=tenant_id)


async def test_replace_content_stages_side_by_side_version() -> None:
    repo = _Repo(_document())
    storage = _Storage()
    publisher = _Publisher()
    service = DocumentService(_Uow(repo), storage=storage, publisher=publisher)

    result, changed = await service.replace_content(
        _context(),
        "doc-1",
        expected_version=1,
        filename="policy.txt",
        data=b"new policy",
        content_type="text/plain",
    )

    assert changed is True
    assert result.active_version == 1
    assert result.pending_version == 2
    assert result.version == 2
    assert len(repo.staged) == 1
    snapshot = repo.staged[0]
    assert snapshot.version == 2
    assert "/v2/" in snapshot.object_key
    assert storage.objects[snapshot.object_key] == b"new policy"
    assert publisher.messages == [
        (
            "document.parse",
            {
                "document_id": "doc-1",
                "object_key": snapshot.object_key,
                "file_type": "txt",
            },
        )
    ]


async def test_replace_content_same_active_hash_is_idempotent_noop() -> None:
    doc = _document()
    doc = replace(doc, document_hash=hashlib.sha256(b"same").hexdigest())
    repo = _Repo(doc)
    storage = _Storage()
    publisher = _Publisher()
    service = DocumentService(_Uow(repo), storage=storage, publisher=publisher)

    result, changed = await service.replace_content(
        _context(),
        "doc-1",
        expected_version=1,
        filename="policy.txt",
        data=b"same",
        content_type="text/plain",
    )

    assert result == doc
    assert changed is False
    assert repo.staged == []
    assert storage.objects == {}
    assert publisher.messages == []


async def test_replace_content_rejects_stale_etag_before_storage_write() -> None:
    repo = _Repo(_document())
    storage = _Storage()
    service = DocumentService(_Uow(repo), storage=storage, publisher=_Publisher())

    with pytest.raises(DocumentVersionConflictError):
        await service.replace_content(
            _context(),
            "doc-1",
            expected_version=9,
            filename="policy.txt",
            data=b"new",
            content_type="text/plain",
        )

    assert storage.objects == {}


async def test_replace_content_requires_owner_or_admin() -> None:
    repo = _Repo(_document())
    storage = _Storage()
    service = DocumentService(_Uow(repo), storage=storage, publisher=_Publisher())

    with pytest.raises(DocumentNotFoundError):
        await service.replace_content(
            _context(user_id="other"),
            "doc-1",
            expected_version=1,
            filename="policy.txt",
            data=b"new",
            content_type="text/plain",
        )

    assert storage.objects == {}


async def test_replace_content_cleans_attempt_object_when_cas_loses() -> None:
    repo = _Repo(_document())
    repo.fail_stage = True
    storage = _Storage()
    service = DocumentService(_Uow(repo), storage=storage, publisher=_Publisher())

    with pytest.raises(DocumentVersionConflictError):
        await service.replace_content(
            _context(),
            "doc-1",
            expected_version=1,
            filename="policy.txt",
            data=b"new",
            content_type="text/plain",
        )

    assert storage.objects == {}
    assert len(storage.deleted) == 1
