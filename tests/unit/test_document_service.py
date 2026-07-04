"""Unit tests for DocumentService — tests business logic with mocked repository."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from copilot.application.document.service import ALLOWED_FILE_TYPES, DocumentService
from copilot.domain.document.exceptions import DocumentNotFoundError, InvalidFileTypeError
from copilot.infrastructure.database.models.document import DocumentModel


@pytest.fixture
def mock_session() -> AsyncMock:
    return AsyncMock()


@pytest.fixture
def service(mock_session: AsyncMock) -> DocumentService:
    return DocumentService(mock_session)


@pytest.fixture
def sample_document() -> DocumentModel:
    return DocumentModel(
        id=str(uuid4()),
        title="test.pdf",
        filename="test.pdf",
        object_key="user123/uuid/test.pdf",
        file_size=1024,
        file_type="pdf",
        document_hash="abc123",
        upload_user_id="user123",
        status="READY",
    )


class TestUpload:
    @patch("copilot.infrastructure.minio.client.MinioClient.upload", new_callable=AsyncMock)
    @patch("copilot.infrastructure.rabbitmq.publisher.RabbitMQPublisher.publish", new_callable=AsyncMock)
    async def test_upload_success(self, mock_publish: AsyncMock, mock_upload: AsyncMock, service: DocumentService) -> None:
        doc_id = str(uuid4())
        service.repo.create = AsyncMock(
            return_value=DocumentModel(
                id=doc_id, title="test.pdf", filename="test.pdf", status="PROCESSING"
            )
        )
        service.repo.update_status = AsyncMock()
        service.repo.find_by_hash = AsyncMock(return_value=None)

        doc = await service.upload("test.pdf", b"content", "user123")
        assert doc.title == "test.pdf"
        service.repo.create.assert_called_once()

    async def test_upload_invalid_file_type(self, service: DocumentService) -> None:
        with pytest.raises(InvalidFileTypeError, match="not supported"):
            await service.upload("test.exe", b"content", "user123")

    async def test_upload_no_extension(self, service: DocumentService) -> None:
        with pytest.raises(InvalidFileTypeError):
            await service.upload("noext", b"content", "user123")

    def test_allowed_file_types(self) -> None:
        assert "pdf" in ALLOWED_FILE_TYPES
        assert "docx" in ALLOWED_FILE_TYPES
        assert "txt" in ALLOWED_FILE_TYPES
        assert "md" in ALLOWED_FILE_TYPES
        assert "xlsx" in ALLOWED_FILE_TYPES
        assert "pptx" in ALLOWED_FILE_TYPES


class TestGet:
    async def test_get_success(self, service: DocumentService, sample_document: DocumentModel) -> None:
        service.repo.get_by_id = AsyncMock(return_value=sample_document)
        doc = await service.get(sample_document.id)
        assert doc.title == "test.pdf"

    async def test_get_not_found(self, service: DocumentService) -> None:
        service.repo.get_by_id = AsyncMock(return_value=None)
        with pytest.raises(DocumentNotFoundError):
            await service.get("nonexistent-id")


class TestList:
    async def test_list_returns_docs_and_count(self, service: DocumentService, sample_document: DocumentModel) -> None:
        service.repo.list_documents = AsyncMock(return_value=[sample_document])
        service.repo.count_documents = AsyncMock(return_value=1)

        docs, total = await service.list()
        assert len(docs) == 1
        assert total == 1


class TestDelete:
    @patch("copilot.infrastructure.minio.client.MinioClient.delete", new_callable=AsyncMock)
    async def test_delete_success(self, mock_delete: AsyncMock, service: DocumentService, sample_document: DocumentModel) -> None:
        service.repo.get_by_id = AsyncMock(return_value=sample_document)
        service.repo.delete = AsyncMock()

        await service.delete(sample_document.id)
        service.repo.delete.assert_called_once_with(sample_document.id)

    async def test_delete_not_found(self, service: DocumentService) -> None:
        service.repo.get_by_id = AsyncMock(return_value=None)
        with pytest.raises(DocumentNotFoundError):
            await service.delete("nonexistent-id")


class TestUpdateACL:
    async def test_update_acl(self, service: DocumentService, sample_document: DocumentModel) -> None:
        service.repo.get_by_id = AsyncMock(return_value=sample_document)
        service.repo.update_acl = AsyncMock()

        await service.update_acl(sample_document.id, ["dept1"], ["role1"])
        service.repo.update_acl.assert_called_once()
        acl_entries = service.repo.update_acl.call_args[0][1]
        assert len(acl_entries) == 2

    async def test_update_acl_empty(self, service: DocumentService, sample_document: DocumentModel) -> None:
        service.repo.get_by_id = AsyncMock(return_value=sample_document)
        service.repo.update_acl = AsyncMock()

        await service.update_acl(sample_document.id, [], [])
        acl_entries = service.repo.update_acl.call_args[0][1]
        assert len(acl_entries) == 0
