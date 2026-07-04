from sqlalchemy import delete, exists, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from copilot.infrastructure.database.models.document import DocumentACLModel, DocumentChunkModel, DocumentModel


class DocumentRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, doc: DocumentModel) -> DocumentModel:
        self.session.add(doc)
        await self.session.flush()
        return doc

    async def get_by_id(self, doc_id: str) -> DocumentModel | None:
        result = await self.session.execute(
            select(DocumentModel).where(DocumentModel.id == doc_id)
        )
        return result.scalar_one_or_none()

    async def find_by_hash(self, user_id: str, document_hash: str) -> DocumentModel | None:
        result = await self.session.execute(
            select(DocumentModel).where(
                DocumentModel.upload_user_id == user_id,
                DocumentModel.document_hash == document_hash,
                DocumentModel.status != "DELETED",
            ).limit(1)
        )
        return result.scalar_one_or_none()

    async def get_by_id_with_acl(self, doc_id: str) -> DocumentModel | None:
        result = await self.session.execute(
            select(DocumentModel)
            .options(selectinload(DocumentModel.acl_entries))
            .where(DocumentModel.id == doc_id)
        )
        return result.scalar_one_or_none()

    async def list_documents(self, offset: int = 0, limit: int = 20) -> list[DocumentModel]:
        result = await self.session.execute(
            select(DocumentModel)
            .order_by(DocumentModel.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def count_documents(self) -> int:
        from sqlalchemy import func

        result = await self.session.execute(select(func.count()).select_from(DocumentModel))
        return result.scalar_one()

    async def update_status(self, doc_id: str, status: str) -> None:
        await self.session.execute(
            update(DocumentModel).where(DocumentModel.id == doc_id).values(status=status)
        )

    async def delete(self, doc_id: str) -> None:
        doc = await self.get_by_id(doc_id)
        if doc:
            await self.session.delete(doc)

    async def add_chunks(self, chunks: list[DocumentChunkModel]) -> None:
        self.session.add_all(chunks)
        await self.session.flush()

    async def get_chunks(self, doc_id: str) -> list[DocumentChunkModel]:
        result = await self.session.execute(
            select(DocumentChunkModel)
            .where(DocumentChunkModel.document_id == doc_id)
            .order_by(DocumentChunkModel.chunk_index)
        )
        return list(result.scalars().all())

    async def delete_chunks(self, doc_id: str) -> None:
        await self.session.execute(
            delete(DocumentChunkModel).where(DocumentChunkModel.document_id == doc_id)
        )

    async def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[DocumentChunkModel]:
        if not chunk_ids:
            return []
        result = await self.session.execute(
            select(DocumentChunkModel).where(DocumentChunkModel.id.in_(chunk_ids))
        )
        chunks = list(result.scalars().all())
        order = {chunk_id: idx for idx, chunk_id in enumerate(chunk_ids)}
        return sorted(chunks, key=lambda chunk: order.get(str(chunk.id), len(order)))

    async def update_acl(self, doc_id: str, acl_entries: list[DocumentACLModel]) -> None:
        await self.session.execute(
            delete(DocumentACLModel).where(DocumentACLModel.document_id == doc_id)
        )
        self.session.add_all(acl_entries)
        await self.session.flush()

    async def get_accessible_doc_ids(
        self, department_id: str | None, role_ids: list[str], include_public: bool = True
    ) -> list[str]:
        """Get document IDs accessible by a user.

        A document is accessible when it has an ACL entry matching the user's
        department/role. Documents without ACL entries are treated as public by
        default so freshly uploaded docs remain searchable until ACLs are set.
        """
        conditions = []
        if department_id:
            conditions.append(DocumentACLModel.department_id == department_id)
        if role_ids:
            conditions.append(DocumentACLModel.role_id.in_(role_ids))

        statements = []
        if conditions:
            statements.append(select(DocumentACLModel.document_id).where(or_(*conditions)))
        if include_public:
            statements.append(
                select(DocumentModel.id).where(
                    ~exists().where(DocumentACLModel.document_id == DocumentModel.id)
                )
            )
        if not statements:
            return []

        doc_ids: set[str] = set()
        for statement in statements:
            result = await self.session.execute(statement)
            doc_ids.update(str(row[0]) for row in result.all())
        return list(doc_ids)
