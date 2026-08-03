"""SQLAlchemy implementation of :class:`DocumentRepositoryPort`.

This is the infrastructure boundary that owns ORM<->DTO mapping. Application
services and routers never see :class:`DocumentModel`; every method on the
application port surface returns a :class:`DocumentDTO` mapped here via
:meth:`_to_dto`.

The chunk / BM25-corpus methods (``add_chunks``, ``get_chunks``,
``list_documents_with_chunks_for_bm25``, ``get_by_id_with_acl``, ...) are NOT
part of the application port: they are used only by infrastructure consumers
(the RabbitMQ parse/embed/index consumers and the BM25 retriever leg) which
legitimately operate on ORM objects inside the infrastructure layer. They keep
returning ORM models. Only the methods declared on
:class:`copilot.application.ports.DocumentRepositoryPort` return DTOs.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import delete, exists, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from copilot.application.document.dto import DocumentACLDTO, DocumentDTO
from copilot.domain.document.entities import (
    DocumentStatus,
    allowed_previous_statuses,
    is_document_transition_allowed,
)
from copilot.domain.document.exceptions import DocumentNotFoundError, DocumentStatusError
from copilot.infrastructure.database.models.document import (
    DocumentACLModel,
    DocumentChunkModel,
    DocumentModel,
)

# Mutable ORM-model columns a DocumentDTO carries. Centralised so the create
# and update paths agree on which fields are persisted from the DTO.
_DTO_FIELDS: tuple[str, ...] = (
    "title",
    "filename",
    "object_key",
    "file_size",
    "file_type",
    "document_hash",
    "upload_user_id",
    "tenant_id",
    "status",
    "version",
    "retry_count",
)


def _to_dto(model: DocumentModel) -> DocumentDTO:
    """Map an ORM :class:`DocumentModel` to a frozen :class:`DocumentDTO`.

    The boundary mapping happens here (never in the service). ``id`` and
    ``created_at`` are normalised to ``str`` so the DTO is JSON-serialisable and
    hashable regardless of whether SQLAlchemy returns a ``uuid.UUID`` or a
    ``datetime`` for the String/DateTime columns.
    """
    created_at = model.created_at
    return DocumentDTO(
        id=str(model.id),
        title=model.title,
        filename=model.filename,
        object_key=model.object_key,
        file_size=int(model.file_size or 0),
        file_type=model.file_type,
        document_hash=model.document_hash,
        upload_user_id=str(model.upload_user_id) if model.upload_user_id is not None else "",
        tenant_id=model.tenant_id or "default",
        status=model.status,
        version=int(model.version or 1),
        retry_count=int(model.retry_count) if model.retry_count is not None else None,
        created_at=created_at.isoformat() if isinstance(created_at, datetime) else (
            str(created_at) if created_at is not None else None
        ),
    )


class DocumentRepository:
    """Concrete :class:`DocumentRepositoryPort` adapter backed by SQLAlchemy.

    Constructed with an :class:`AsyncSession`; the session owns flush/commit
    (this repository only ``flush``\\ es, never commits). All port methods map
    ORM -> :class:`DocumentDTO` at the boundary.
    """

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    # ------------------------------------------------------------------
    # Port surface (return DocumentDTO)
    # ------------------------------------------------------------------
    async def create(self, doc: DocumentDTO) -> DocumentDTO:
        """Insert a new document row from a DTO and return the mapped DTO.

        The DTO's ``id`` is used when present (so the service's injected
        :class:`IDGeneratorPort` controls identity); otherwise SQLAlchemy's
        column default assigns one. ``retry_count`` defaults to 0 when unset.
        """
        model = DocumentModel(
            id=doc.id,
            title=doc.title,
            filename=doc.filename,
            object_key=doc.object_key,
            file_size=doc.file_size,
            file_type=doc.file_type,
            document_hash=doc.document_hash,
            upload_user_id=doc.upload_user_id or None,
            tenant_id=doc.tenant_id or "default",
            status=doc.status,
            version=doc.version,
            retry_count=doc.retry_count if doc.retry_count is not None else 0,
        )
        self.session.add(model)
        await self.session.flush()
        return _to_dto(model)

    async def update_document(self, doc: DocumentDTO) -> DocumentDTO:
        """Persist the mutable fields of ``doc`` (an unconditional UPDATE by id).

        Used by the re-upload / retry paths which intentionally bypass the
        status transition guard (a re-upload resets a READY/FAILED row straight
        to ``PROCESSING``). Raises :class:`DocumentNotFoundError` when no row
        matches ``doc.id`` so the caller does not silently no-op.
        """
        values: dict[str, object] = {field: getattr(doc, field) for field in _DTO_FIELDS}
        result = await self.session.execute(
            update(DocumentModel).where(DocumentModel.id == doc.id).values(**values)
        )
        rowcount = getattr(result, "rowcount", None) or 0
        if rowcount == 0:
            raise DocumentNotFoundError(f"Document {doc.id} not found")
        refreshed = await self.get_by_id(doc.id)
        # get_by_id re-raises DocumentNotFoundError when missing; the rowcount
        # guard above already covered the not-found case, so this is defensive.
        assert refreshed is not None
        return refreshed

    async def get_by_id(self, doc_id: str) -> DocumentDTO | None:
        result = await self.session.execute(
            select(DocumentModel).where(DocumentModel.id == doc_id)
        )
        model = result.scalar_one_or_none()
        return _to_dto(model) if model is not None else None

    async def find_by_hash(
        self, user_id: str, document_hash: str, *, tenant_id: str | None = None
    ) -> DocumentDTO | None:
        clauses: list[Any] = [
            DocumentModel.upload_user_id == user_id,
            DocumentModel.document_hash == document_hash,
            DocumentModel.status != DocumentStatus.DELETED.value,
        ]
        if tenant_id is not None:
            clauses.append(DocumentModel.tenant_id == tenant_id)
        result = await self.session.execute(
            select(DocumentModel).where(*clauses).limit(1)
        )
        model = result.scalar_one_or_none()
        return _to_dto(model) if model is not None else None

    async def list_documents(
        self, offset: int = 0, limit: int = 20, *, tenant_id: str | None = None
    ) -> list[DocumentDTO]:
        stmt = (
            select(DocumentModel)
            .where(DocumentModel.status != DocumentStatus.DELETED.value)
            .order_by(DocumentModel.created_at.desc())
        )
        if tenant_id is not None:
            stmt = stmt.where(DocumentModel.tenant_id == tenant_id)
        result = await self.session.execute(stmt.offset(offset).limit(limit))
        return [_to_dto(m) for m in result.scalars().all()]

    async def list_documents_by_ids(
        self, doc_ids: list[str], *, tenant_id: str | None = None
    ) -> list[DocumentDTO]:
        """Return documents matching the given ids (no ACL filtering here)."""
        if not doc_ids:
            return []
        stmt = select(DocumentModel).where(
            DocumentModel.id.in_(doc_ids),
            DocumentModel.status != DocumentStatus.DELETED.value,
        )
        if tenant_id is not None:
            stmt = stmt.where(DocumentModel.tenant_id == tenant_id)
        result = await self.session.execute(stmt)
        return [_to_dto(m) for m in result.scalars().all()]

    async def count_documents(self, *, tenant_id: str | None = None) -> int:
        from sqlalchemy import func

        stmt = (
            select(func.count())
            .select_from(DocumentModel)
            .where(DocumentModel.status != DocumentStatus.DELETED.value)
        )
        if tenant_id is not None:
            stmt = stmt.where(DocumentModel.tenant_id == tenant_id)
        result = await self.session.execute(stmt)
        return result.scalar_one()

    async def update_status(self, doc_id: str, status: str) -> None:
        """Unconditional status write. Kept for legacy callers / consumers.

        Prefer :meth:`update_status_transitioned` for any state machine
        mutation owned by the upload pipeline: it guards against illegal
        and stale transitions atomically.
        """
        await self.session.execute(
            update(DocumentModel).where(DocumentModel.id == doc_id).values(status=status)
        )

    async def update_status_transitioned(
        self, doc_id: str, target: DocumentStatus
    ) -> None:
        """Atomically transition a document to ``target`` if allowed.

        Builds a conditional ``UPDATE ... WHERE status IN (<allowed prevs>)``
        so a concurrent illegal/stale transition (or an already-advanced row)
        affects zero rows. When no row matches we distinguish "not found"
        from "illegal transition" so the caller gets the right typed error:

        * row missing -> ``DocumentNotFoundError`` semantics (caller maps 404)
        * row present but transition illegal -> ``DocumentStatusError``

        The guard is enforced *twice* (pure check in Python + WHERE clause in
        SQL): the Python check is the source of the typed error and the
        explicit allowed-prevs list; the SQL clause closes the race between
        a concurrent consumer flipping the same row.
        """
        # Pure domain check first so an illegal transition is reported with
        # the exact (current, attempted) pair rather than a generic mismatch.
        existing = await self.get_by_id(doc_id)
        if existing is None:
            raise DocumentNotFoundError(f"Document {doc_id} not found")

        current_status = (
            DocumentStatus(existing.status) if existing.status else DocumentStatus.UPLOADING
        )
        if not is_document_transition_allowed(current_status, target):
            raise DocumentStatusError(
                current=current_status.value,
                attempted=target.value,
            )

        allowed_prevs = [s.value for s in allowed_previous_statuses(target)]
        result = await self.session.execute(
            update(DocumentModel)
            .where(
                DocumentModel.id == doc_id,
                DocumentModel.status.in_(allowed_prevs),
            )
            .values(status=target.value)
        )
        # rowcount == 0 means a concurrent transition beat us (the row's
        # status changed between our read and write). Surface it as an
        # illegal/stale transition so the caller does not silently no-op.
        rowcount = getattr(result, "rowcount", None) or 0
        if rowcount == 0:
            refreshed = await self.get_by_id(doc_id)
            actual = (
                refreshed.status
                if refreshed is not None
                else current_status.value
            )
            raise DocumentStatusError(current=str(actual), attempted=target.value)

    async def delete(self, doc_id: str) -> None:
        """Soft-delete: transition the row to ``DELETED``.

        ``DELETED`` is the terminal state in the status machine; a hard row
        removal would orphan foreign keys (chunks / ACL / Milvus vectors) and
        bypass the transition guard. ``find_by_hash`` excludes ``DELETED`` so a
        re-upload of the same content after delete creates a fresh row.
        """
        await self.update_status_transitioned(doc_id, DocumentStatus.DELETED)

    async def update_acl(
        self,
        doc_id: str,
        acl_entries: list[DocumentACLModel] | list[dict[str, str]],
    ) -> None:
        """Replace the ACL entries for a document. Flushes, never commits.

        ``acl_entries`` may be either:

        * ORM :class:`DocumentACLModel` rows (legacy/infrastructure callers), or
        * plain descriptor dicts ``{"id", "document_id", "department_id"?,
          "role_id"?}`` produced by the application service (which must not
          import ORM models). Dicts are mapped to ``DocumentACLModel`` rows
          here at the boundary.

        ACLs have no application DTO on the port surface (``list[Any]``), so
        the dict shape is the application->infrastructure contract for ACLs.
        """
        await self.session.execute(
            delete(DocumentACLModel).where(DocumentACLModel.document_id == doc_id)
        )
        models: list[DocumentACLModel] = []
        for entry in acl_entries:
            if isinstance(entry, DocumentACLModel):
                models.append(entry)
                continue
            # Plain dict descriptor from the application service.
            models.append(
                DocumentACLModel(
                    id=entry["id"],
                    document_id=entry.get("document_id", doc_id),
                    department_id=entry.get("department_id"),
                    role_id=entry.get("role_id"),
                    user_id=entry.get("user_id"),
                )
            )
        self.session.add_all(models)
        await self.session.flush()

    async def get_acl(self, doc_id: str) -> list[DocumentACLDTO]:
        result = await self.session.execute(
            select(DocumentACLModel).where(DocumentACLModel.document_id == doc_id)
        )
        return [
            DocumentACLDTO(
                id=str(item.id),
                document_id=str(item.document_id),
                department_id=str(item.department_id) if item.department_id else None,
                role_id=str(item.role_id) if item.role_id else None,
                user_id=str(item.user_id) if item.user_id else None,
            )
            for item in result.scalars().all()
        ]

    async def get_accessible_doc_ids(
        self,
        department_id: str | None,
        role_ids: list[str],
        include_public: bool = True,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
    ) -> list[str]:
        """Get document IDs accessible by a user.

        A document is accessible when it has an ACL entry matching the user's
        department/role. Documents without ACL entries are treated as public by
        default so freshly uploaded docs remain searchable until ACLs are set.

        When ``tenant_id`` is provided the accessible set is additionally scoped
        to that tenant on BOTH the ACL-matched leg and the public (no-ACL) leg,
        so a non-admin principal only ever sees documents within their tenant.
        ``tenant_id is None`` (admin / legacy caller) disables the tenant
        filter and returns the unfiltered accessible set.
        """
        conditions: list[Any] = []
        if department_id:
            conditions.append(DocumentACLModel.department_id == department_id)
        if role_ids:
            conditions.append(DocumentACLModel.role_id.in_(role_ids))
        if user_id:
            conditions.append(DocumentACLModel.user_id == user_id)

        statements: list[Any] = []
        if conditions:
            acl_stmt = select(DocumentACLModel.document_id).where(or_(*conditions))
            document_scope = select(DocumentModel.id).where(
                DocumentModel.status != DocumentStatus.DELETED.value
            )
            if tenant_id is not None:
                document_scope = document_scope.where(
                    DocumentModel.tenant_id == tenant_id
                )
            acl_stmt = acl_stmt.where(
                DocumentACLModel.document_id.in_(document_scope)
            )
            statements.append(acl_stmt)
        if include_public:
            public_stmt = select(DocumentModel.id).where(
                ~exists().where(DocumentACLModel.document_id == DocumentModel.id),
                DocumentModel.status != DocumentStatus.DELETED.value,
            )
            if tenant_id is not None:
                public_stmt = public_stmt.where(DocumentModel.tenant_id == tenant_id)
            statements.append(public_stmt)
        if not statements:
            return []

        doc_ids: set[str] = set()
        for statement in statements:
            result = await self.session.execute(statement)
            doc_ids.update(str(row[0]) for row in result.all())
        return list(doc_ids)

    # ------------------------------------------------------------------
    # Infrastructure-only surface (NOT on the application port).
    # Used by RabbitMQ consumers and the BM25 retriever leg, which legitimately
    # operate on ORM objects inside the infrastructure layer.
    # ------------------------------------------------------------------
    async def get_by_id_with_acl(self, doc_id: str) -> DocumentModel | None:
        result = await self.session.execute(
            select(DocumentModel)
            .options(selectinload(DocumentModel.acl_entries))
            .where(DocumentModel.id == doc_id)
        )
        return result.scalar_one_or_none()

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

    async def list_documents_with_chunks_for_bm25(
        self, document_ids: list[str] | None
    ) -> list[DocumentModel]:
        """Load documents (with chunks + ACL) for the in-process BM25 corpus.

        This is the BM25 leg of hybrid retrieval: the chunk *text* lives in
        MySQL (the write source of truth, written before Milvus indexing),
        so BM25 scores over the DB corpus instead of a separate ES index.

        ACL pre-filter: ``document_ids`` is the accessible set, pushed down as a
        SQL ``IN`` (same semantics as the Milvus ``IN`` filter on the dense leg
        and the former ES ``terms`` filter) - NOT a post-fetch filter. ``None``
        means admin / no filter (all documents). Each ``DocumentModel`` has
        ``.chunks`` and ``.acl_entries`` eagerly loaded (``selectinload``) so the
        caller can build ``TextNode``\\ s without N+1 queries.

        Note: this is a small-corpus design (see docs/QUANT_EVAL.md). For a
        large corpus the per-request BM25 fit would need caching or a dedicated
        backend - that is a future scale concern, not introduced here.
        """
        stmt = (
            select(DocumentModel)
            .where(DocumentModel.status != DocumentStatus.DELETED.value)
            .options(
                selectinload(DocumentModel.chunks),
                selectinload(DocumentModel.acl_entries),
            )
        )
        if document_ids is not None:
            # IN([]) is always-false -> returns [] (the [] accessible set means
            # the user sees nothing; aretrieve also short-circuits this earlier).
            stmt = stmt.where(DocumentModel.id.in_(document_ids))
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_corpus_fingerprint(self) -> tuple[int, str]:
        """Lightweight ``(chunk_count, max_document_updated_at)`` change-detector.

        Used by the in-process BM25 cache to decide whether the cached
        ``BM25Okapi`` (fit on the ACL-filtered tokenized corpus) is still valid.
        Any ingest / status transition / metadata update on the corpus changes
        this pair, so a stable pair means the cached model can be reused and a
        changed pair forces a reload + refit.

        ``document_chunks`` carries no ``updated_at`` (it is not a
        ``TimestampMixin`` table), so chunk count is paired with
        ``max(documents.updated_at)`` - the document row's timestamp advances on
        every status / version transition that accompanies chunk writes, and a
        new chunk set always coincides with a document status change
        (UPLOADING -> PARSED -> INDEXED). Full-table aggregation avoids scaling
        with the accessible id IN-list size.
        """
        from sqlalchemy import func

        count_row = (
            await self.session.execute(select(func.count(DocumentChunkModel.id)))
        ).one()
        max_row = (
            await self.session.execute(select(func.max(DocumentModel.updated_at)))
        ).one()
        return int(count_row[0] or 0), (
            max_row[0].isoformat() if max_row[0] is not None else ""
        )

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
