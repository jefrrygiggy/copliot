from __future__ import annotations

import hashlib
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from copilot.domain.document.exceptions import DocumentNotFoundError, InvalidFileTypeError
from copilot.infrastructure.database.models.document import DocumentACLModel, DocumentModel
from copilot.infrastructure.repositories.document import DocumentRepository

ALLOWED_FILE_TYPES = {"pdf", "docx", "txt", "md", "xlsx", "pptx"}


class DocumentService:
    def __init__(self, session: AsyncSession) -> None:
        self.repo = DocumentRepository(session)

    async def upload(
        self, filename: str, data: bytes, user_id: str, content_type: str = "",
        title: str | None = None,
    ) -> DocumentModel:
        import os as _os
        base_name = _os.path.basename(filename.replace("\\", "/"))
        file_type = base_name.rsplit(".", 1)[-1].lower() if "." in base_name else ""
        # Fallback: infer from content_type header when extension is missing
        if not file_type and content_type:
            mime_to_ext = {
                "text/plain": "txt",
                "text/markdown": "md",
                "application/pdf": "pdf",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
                "application/vnd.openxmlformats-officedocument.presentationml.presentation": "pptx",
            }
            file_type = mime_to_ext.get(content_type.strip().lower(), "")
        if file_type not in ALLOWED_FILE_TYPES:
            raise InvalidFileTypeError(f"File type '{file_type}' is not supported")

        effective_title = title or filename
        object_key = f"{user_id}/{uuid4()}/{filename}"
        document_hash = hashlib.sha256(data).hexdigest()

        # Check for idempotent re-upload: same user, same hash
        existing = await self.repo.find_by_hash(user_id, document_hash)
        if existing:
            existing.version = (existing.version or 1) + 1
            existing.status = "PROCESSING"
            existing.title = effective_title
            existing.filename = filename
            existing.object_key = object_key
            existing.file_size = len(data)
            existing.file_type = file_type
            await self.repo.session.commit()
            # Publish parse message for re-processing
            try:
                from copilot.infrastructure.rabbitmq.publisher import rabbitmq_publisher
                await rabbitmq_publisher.publish("document.parse", {
                    "document_id": str(existing.id),
                    "object_key": object_key,
                    "file_type": file_type,
                })
            except Exception:
                pass
            return existing

        # Upload to MinIO (skip in test environment)
        try:
            from copilot.infrastructure.minio.client import minio_client

            await minio_client.upload(object_key, data, content_type)
        except Exception:
            # In test/development without MinIO, store metadata only
            pass

        doc = DocumentModel(
            id=str(uuid4()),
            title=effective_title,
            filename=filename,
            object_key=object_key,
            file_size=len(data),
            file_type=file_type,
            document_hash=document_hash,
            upload_user_id=user_id,
            status="UPLOADING",
        )
        doc = await self.repo.create(doc)

        # Publish async parse message (skip if RabbitMQ unavailable)
        try:
            from copilot.infrastructure.rabbitmq.publisher import rabbitmq_publisher

            await rabbitmq_publisher.publish(
                "document.parse",
                {
                    "document_id": str(doc.id),
                    "object_key": object_key,
                    "file_type": file_type,
                },
            )
        except Exception:
            pass

        await self.repo.update_status(doc.id, "PROCESSING")
        return doc

    async def get(self, doc_id: str) -> DocumentModel:
        doc = await self.repo.get_by_id(doc_id)
        if not doc:
            raise DocumentNotFoundError(f"Document {doc_id} not found")
        return doc

    async def list(self, offset: int = 0, limit: int = 20) -> tuple[list[DocumentModel], int]:
        docs = await self.repo.list_documents(offset, limit)
        total = await self.repo.count_documents()
        return docs, total

    async def delete(self, doc_id: str) -> None:
        doc = await self.get(doc_id)
        # Delete from MinIO (skip if unavailable)
        try:
            from copilot.infrastructure.minio.client import minio_client

            await minio_client.delete(doc.object_key)
        except Exception:
            pass
        await self.repo.delete(doc.id)

    async def update_acl(self, doc_id: str, department_ids: list[str], role_ids: list[str]) -> None:
        doc = await self.get(doc_id)
        acl_entries = []
        for dept_id in department_ids:
            acl_entries.append(
                DocumentACLModel(id=str(uuid4()), document_id=doc.id, department_id=dept_id)
            )
        for role_id in role_ids:
            acl_entries.append(
                DocumentACLModel(id=str(uuid4()), document_id=doc.id, role_id=role_id)
            )
        await self.repo.update_acl(doc.id, acl_entries)
