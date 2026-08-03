from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from uuid import UUID


class DocumentStatus(StrEnum):
    """Lifecycle of a document from upload through deletion.

    ``StrEnum`` so members are plain ``str`` values (``DocumentStatus.UPLOADING
    == "UPLOADING"``) and serialise as the bare value, matching the contract's
    ``Enum(str)`` requirement while satisfying the modern ruff ``UP042`` rule.
    The DB column stays ``VARCHAR(50)``; code reads/writes members via
    ``.value``. Allowed transitions are enforced by
    :func:`is_document_transition_allowed` (a pure domain guard, no
    infrastructure dependency).
    """

    UPLOADING = "UPLOADING"
    PROCESSING = "PROCESSING"
    INDEXING = "INDEXING"
    INDEXED = "INDEXED"
    READY = "READY"
    FAILED = "FAILED"
    DELETED = "DELETED"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


class DocumentVisibility(StrEnum):
    """Visibility selected when a document enters the knowledge base."""

    PUBLIC = "public"
    DEPARTMENT = "department"
    ROLE = "role"
    USER = "user"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


# Transition table: ``{source: frozenset(allowed_targets)}``.
# Any state may transition to ``DELETED`` (handled separately). ``FAILED``
# may return to ``PROCESSING`` only via an explicit retry.
_ALLOWED_TRANSITIONS: dict[DocumentStatus, frozenset[DocumentStatus]] = {
    DocumentStatus.UPLOADING: frozenset({DocumentStatus.PROCESSING, DocumentStatus.FAILED}),
    DocumentStatus.PROCESSING: frozenset({DocumentStatus.INDEXING, DocumentStatus.FAILED}),
    DocumentStatus.INDEXING: frozenset({DocumentStatus.INDEXED, DocumentStatus.FAILED}),
    DocumentStatus.INDEXED: frozenset({DocumentStatus.READY, DocumentStatus.FAILED}),
    DocumentStatus.FAILED: frozenset({DocumentStatus.PROCESSING}),
    DocumentStatus.READY: frozenset({DocumentStatus.FAILED}),
    DocumentStatus.DELETED: frozenset(),
}


def is_document_transition_allowed(
    current: DocumentStatus, target: DocumentStatus
) -> bool:
    """Pure guard for document status transitions.

    Implements exactly the transitions specified in the phase-2 contract:

    * ``UPLOADING -> PROCESSING | FAILED``
    * ``PROCESSING -> INDEXING | FAILED``
    * ``INDEXING -> INDEXED | FAILED``
    * ``INDEXED -> READY | FAILED``
    * ``FAILED -> PROCESSING`` (retry only)
    * ``READY -> FAILED``
    * ``any -> DELETED``
    * ``DELETED`` is terminal (no further transitions).

    ``current`` and ``target`` may be passed as :class:`DocumentStatus` members
    or as their string ``.value``\\ s; the helper normalises both.
    """
    current_status = _coerce_status(current)
    target_status = _coerce_status(target)

    if target_status is DocumentStatus.DELETED:
        # Any non-deleted state may be deleted; DELETED is terminal.
        return current_status is not DocumentStatus.DELETED

    allowed = _ALLOWED_TRANSITIONS.get(current_status, frozenset())
    return target_status in allowed


def _coerce_status(value: DocumentStatus | str) -> DocumentStatus:
    if isinstance(value, DocumentStatus):
        return value
    # Accept the raw enum value string ("UPLOADING", ...).
    try:
        return DocumentStatus(value)
    except ValueError as exc:  # pragma: no cover - defensive
        raise ValueError(f"Unknown document status: {value!r}") from exc


def allowed_previous_statuses(target: DocumentStatus) -> list[DocumentStatus]:
    """Return the source statuses from which ``target`` is reachable.

    Used by the repository to build a conditional ``UPDATE ... WHERE status IN
    (...)`` clause that atomically guards against illegal/stale transitions.

    ``DELETED`` is reachable from any non-terminal (i.e. any non-DELETED)
    state per :func:`is_document_transition_allowed`, so it returns every
    status except ``DELETED`` itself.
    """
    target_status = _coerce_status(target)
    if target_status is DocumentStatus.DELETED:
        return [s for s in DocumentStatus if s is not DocumentStatus.DELETED]
    return [
        source
        for source, targets in _ALLOWED_TRANSITIONS.items()
        if target_status in targets
    ]


@dataclass
class Document:
    id: UUID
    tenant_id: UUID | None = None
    title: str = ""
    filename: str = ""
    object_key: str = ""
    file_size: int = 0
    file_type: str = ""
    document_hash: str = ""
    upload_user_id: UUID | None = None
    status: str = "UPLOADING"  # UPLOADING, PROCESSING, READY, FAILED
    created_at: datetime | None = None


@dataclass
class DocumentChunk:
    id: UUID
    document_id: UUID
    chunk_index: int = 0
    chunk_text: str = ""
    chunk_type: str = "child"
    parent_chunk_id: str | None = None
    chunk_strategy: str = "fixed_window"
    chunk_hash: str = ""
    created_at: datetime | None = None


@dataclass
class DocumentACL:
    id: UUID
    document_id: UUID
    department_id: UUID | None = None
    role_id: UUID | None = None
    user_id: UUID | None = None
