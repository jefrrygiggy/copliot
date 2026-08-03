"""Knowledge-gap regression consumer triggered after remediation indexing."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from copilot.application.knowledge_gap.service import KnowledgeGapService
from copilot.config import settings
from copilot.domain.knowledge_gap.exceptions import GapWorkflowError
from copilot.infrastructure.database.connection import async_session_factory
from copilot.infrastructure.rabbitmq.worker_runtime import (
    ConsumerRunner,
    build_outbox_repo,
    parse_envelope,
)

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import async_sessionmaker

logger = logging.getLogger(__name__)


class KnowledgeGapReevaluationConsumer:
    """Idempotently rerun one failed question after its repaired document indexes."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[Any] | None = None,
        outbox_repo_factory: Any = None,
        service_factory: Any = None,
        connection_factory: Any = None,
        runner: ConsumerRunner | None = None,
    ) -> None:
        self._session_factory = session_factory or async_session_factory
        self._outbox_repo_factory = outbox_repo_factory or build_outbox_repo
        self._service_factory = service_factory or KnowledgeGapService
        self._connection_factory = connection_factory
        self._runner = runner

    async def start(self) -> None:
        runner = self._runner or ConsumerRunner(
            queue_name="knowledge_gap.reverify",
            handler=self._on_message,
            connection_factory=self._connection_factory,
            prefetch_count=int(getattr(settings, "RABBITMQ_PREFETCH_COUNT", 1)),
        )
        self._runner = runner
        await runner.run()

    def request_stop(self) -> None:
        if self._runner is not None:
            self._runner.request_stop()

    async def _on_message(self, envelope: dict[str, Any]) -> None:
        event = parse_envelope(envelope)
        payload = event.get("payload") or {}
        gap_id = str(payload.get("gap_id") or "")
        requested_by = str(payload.get("requested_by") or "")
        document_id = str(event["document_id"])
        document_version = int(event["document_version"])
        event_id = str(event["event_id"])
        if not gap_id or not requested_by:
            raise ValueError("knowledge-gap event requires gap_id and requested_by")

        async with self._session_factory() as session:
            outbox = self._outbox_repo_factory(session)
            service = self._service_factory(session)
            newly_recorded = await outbox.record_processed_event(
                event_id,
                document_id,
                "knowledge_gap.reverify",
            )
            if not newly_recorded:
                await session.commit()
                return
            if await outbox.is_stale_event(document_id, document_version):
                gap = await service.get_gap(gap_id)
                if (
                    gap.status not in {"ARCHIVED", "RESOLVED"}
                    and gap.remediation_document_id == document_id
                    and int(gap.remediation_document_version or 0) == document_version
                ):
                    await service.repo.fail_reevaluation(
                        gap,
                        "The remediation document was superseded before regression",
                    )
                await session.commit()
                return

            try:
                await service.automatically_verify_remediation(
                    gap_id=gap_id,
                    document_id=document_id,
                    document_version=document_version,
                    requested_by=requested_by,
                )
            except GapWorkflowError as exc:
                gap = await service.get_gap(gap_id)
                await service.repo.fail_reevaluation(gap, str(exc))
                logger.warning("gap %s regression rejected: %s", gap_id, exc)
            await session.commit()


__all__ = ["KnowledgeGapReevaluationConsumer"]
