"""Regression: the transactional outbox row and the document state commit
atomically (phase-3 mandatory test #1).

Contract (OUTBOX STATE MACHINE):

    A PENDING outbox row is written in the SAME DB transaction as the domain
    change (document create / re-upload / status transition). The outbox
    dispatcher NEVER publishes inside the consumer's own committed transaction.

What this test proves
---------------------
* On commit, BOTH the document row and the outbox event persist (no dual-write
  gap: the event is not lost when the document is committed). The outbox row
  is PENDING with the contract envelope fields.
* On rollback, NEITHER persists (no orphan outbox row for a rolled-back
  document write).
* The concrete ``OutboxRepository`` satisfies the application port
  ``OutboxRepositoryPort`` (runtime_checkable isinstance).
* ``record_processed_event`` is idempotent: the same event_id is recorded
  exactly once (returns False on the duplicate).

Hermeticity
-----------
Uses the shared in-memory SQLite conftest (``tests/conftest.py``) which creates
all registered tables via ``Base.metadata.create_all`` (the OutboxModel /
ProcessedEventModel are registered by sibling t1). No live Postgres / broker.
"""

from __future__ import annotations

from io import BytesIO

from sqlalchemy import select

from copilot.application.document.dto import DocumentDTO
from copilot.application.document.service import DocumentService
from copilot.application.ports import OutboxRepositoryPort
from copilot.domain.auth.value_objects import SecurityContext
from copilot.domain.document.entities import DocumentStatus
from copilot.domain.document.outbox import OutboxStatus
from copilot.infrastructure.database.models.outbox import (
    OutboxModel,
    ProcessedEventModel,
)
from copilot.infrastructure.database.models.user import UserModel
from copilot.infrastructure.database.session_unit_of_work import SessionUnitOfWork
from copilot.infrastructure.repositories.document import DocumentRepository
from copilot.infrastructure.repositories.outbox import OutboxRepository
from tests.unit.fakes_pipeline import make_event


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _upload_dto(doc_id: str = "d-atomic-1") -> DocumentDTO:
    return DocumentDTO(
        id=doc_id,
        title="Atomic Outbox Doc",
        filename="atomic.txt",
        object_key="docs/atomic.txt",
        file_size=11,
        file_type="txt",
        document_hash="hash-atomic",
        upload_user_id="",
        status=DocumentStatus.UPLOADING.value,
        version=1,
        retry_count=0,
        created_at=None,
    )


# ---------------------------------------------------------------------------
# Port conformance
# ---------------------------------------------------------------------------
class TestOutboxRepositoryPortConformance:
    async def test_outbox_repository_implements_port(self, db_session) -> None:
        repo = OutboxRepository(db_session)
        assert isinstance(repo, OutboxRepositoryPort)


# ---------------------------------------------------------------------------
# Atomicity: commit persists BOTH document + outbox row
# ---------------------------------------------------------------------------
class TestOutboxDocumentAtomicCommit:
    async def test_document_service_upload_appends_initial_parse_event(
        self, db_session
    ) -> None:
        class Storage:
            def __init__(self) -> None:
                self.objects: dict[str, bytes] = {}

            async def put_object(
                self, key: str, stream: BytesIO, length: int, content_type: str
            ) -> None:
                self.objects[key] = stream.read(length)

            async def delete_object(self, key: str) -> None:
                self.objects.pop(key, None)

        user = UserModel(
            id="outbox-upload-user",
            username="outbox-upload-user",
            email="outbox-upload@example.com",
            password_hash="x",
            status=1,
        )
        db_session.add(user)
        await db_session.flush()

        service = DocumentService(
            SessionUnitOfWork(db_session),
            storage=Storage(),
        )
        doc = await service.upload(
            SecurityContext(user_id=str(user.id), tenant_id="tenant-outbox"),
            "policy.txt",
            b"reliable knowledge",
            content_type="text/plain",
            visibility="public",
        )

        row = (
            await db_session.execute(
                select(OutboxModel).where(OutboxModel.document_id == doc.id)
            )
        ).scalar_one()
        assert row.event_type == "document.parse"
        assert row.document_version == 1
        assert row.status == OutboxStatus.PENDING.value
        assert doc.status == DocumentStatus.PROCESSING.value

    async def test_commit_persists_document_and_outbox_row(self, db_session) -> None:
        """A document write + outbox append in one transaction: commit keeps both."""
        doc_repo = DocumentRepository(db_session)
        outbox_repo = OutboxRepository(db_session)
        event = make_event(
            document_id="d-atomic-1",
            document_version=1,
            event_type="document.parse",
            event_id="ev-atomic-1",
        )

        # SAME transaction: write document + append outbox event, then commit.
        await doc_repo.create(_upload_dto())
        await outbox_repo.append(event)
        await db_session.commit()

        # Document persisted.
        doc = await doc_repo.get_by_id("d-atomic-1")
        assert doc is not None
        assert doc.status == DocumentStatus.UPLOADING.value
        assert doc.version == 1

        # Outbox row persisted in the same transaction, PENDING, with the
        # contract envelope fields.
        row = (
            await db_session.execute(
                select(OutboxModel).where(OutboxModel.event_id == event.event_id)
            )
        ).scalar_one_or_none()
        assert row is not None, "outbox row lost on commit (dual-write gap)"
        assert row.status == OutboxStatus.PENDING.value
        assert row.document_id == "d-atomic-1"
        assert row.document_version == 1
        assert row.event_type == "document.parse"
        assert row.routing_key == "document.parse"
        assert row.correlation_id == event.correlation_id
        assert row.attempts == 0
        # payload is the full canonical envelope, JSON-serialized.
        assert event.event_id in (row.payload or "")

    async def test_outbox_row_carryes_full_envelope(self, db_session) -> None:
        """The persisted row's payload round-trips through DocumentEvent.from_dict
        so the dispatcher can rebuild the exact envelope."""
        import json

        doc_repo = DocumentRepository(db_session)
        outbox_repo = OutboxRepository(db_session)
        event = make_event(
            document_id="d-env",
            document_version=3,
            event_type="document.embed",
            payload={"chunk_ids": ["c1", "c2"]},
            event_id="ev-env-1",
        )
        await doc_repo.create(_upload_dto("d-env"))
        await outbox_repo.append(event)
        await db_session.commit()

        row = (
            await db_session.execute(
                select(OutboxModel).where(OutboxModel.event_id == "ev-env-1")
            )
        ).scalar_one()
        rebuilt = type(event).from_dict(json.loads(row.payload))
        assert rebuilt.event_id == event.event_id
        assert rebuilt.document_version == 3
        assert rebuilt.payload == {"chunk_ids": ["c1", "c2"]}


# ---------------------------------------------------------------------------
# Atomicity: rollback keeps NEITHER
# ---------------------------------------------------------------------------
class TestOutboxDocumentAtomicRollback:
    async def test_rollback_discards_document_and_outbox_row(self, db_session) -> None:
        """A failed transaction leaves no document AND no outbox row."""
        doc_repo = DocumentRepository(db_session)
        outbox_repo = OutboxRepository(db_session)
        event = make_event(
            document_id="d-atomic-rollback",
            document_version=1,
            event_type="document.parse",
            event_id="ev-atomic-rollback",
        )

        # Write both inside one transaction, then ROLLBACK (simulate a crash
        # before commit). Neither should persist.
        await doc_repo.create(_upload_dto("d-atomic-rollback"))
        await outbox_repo.append(event)
        await db_session.rollback()

        doc = await doc_repo.get_by_id("d-atomic-rollback")
        assert doc is None, "document persisted despite rollback"

        row = (
            await db_session.execute(
                select(OutboxModel).where(OutboxModel.event_id == event.event_id)
            )
        ).scalar_one_or_none()
        assert row is None, "outbox row persisted despite rollback (orphan event)"


# ---------------------------------------------------------------------------
# Consumer-side dedup fence (record_processed_event UNIQUE(event_id))
# ---------------------------------------------------------------------------
class TestProcessedEventDedup:
    async def test_record_processed_event_is_idempotent(self, db_session) -> None:
        """The processed_events UNIQUE(event_id) PK makes a second
        record_processed_event for the same event_id return False (no-op)."""
        outbox_repo = OutboxRepository(db_session)
        event_id = "ev-dedup-1"

        first = await outbox_repo.record_processed_event(
            event_id, "d-dedup", "document.parse"
        )
        second = await outbox_repo.record_processed_event(
            event_id, "d-dedup", "document.parse"
        )
        await db_session.commit()

        assert first is True, "first record must return True (newly recorded)"
        assert second is False, "duplicate must return False (no-op)"

        # Exactly one processed_events row for this event_id.
        rows = (
            await db_session.execute(
                select(ProcessedEventModel).where(
                    ProcessedEventModel.event_id == event_id
                )
            )
        ).scalars().all()
        assert len(rows) == 1, (
            f"expected exactly one processed_events row, got {len(rows)}"
        )

    async def test_distinct_event_ids_each_record_once(self, db_session) -> None:
        outbox_repo = OutboxRepository(db_session)
        for i in range(3):
            await outbox_repo.record_processed_event(
                f"ev-dist-{i}", "d-dist", "document.parse"
            )
        await db_session.commit()
        rows = (
            await db_session.execute(select(ProcessedEventModel))
        ).scalars().all()
        assert len(rows) == 3
