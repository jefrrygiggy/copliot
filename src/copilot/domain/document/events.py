"""Domain-owned event envelope for the document processing pipeline.

The event contract describes a business fact and is shared by application
ports and infrastructure adapters. Keeping it in the domain prevents the
application layer from depending on RabbitMQ-specific modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

EVENT_TYPE_PARSE = "document.parse"
EVENT_TYPE_EMBED = "document.embed"
EVENT_TYPE_INDEX = "document.index"
EVENT_TYPE_GAP_REEVALUATE = "knowledge_gap.reverify"

_VALID_EVENT_TYPES: frozenset[str] = frozenset(
    {
        EVENT_TYPE_PARSE,
        EVENT_TYPE_EMBED,
        EVENT_TYPE_INDEX,
        EVENT_TYPE_GAP_REEVALUATE,
    }
)


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True, slots=True)
class DocumentEvent:
    """Versioned, JSON-serializable document pipeline event."""

    document_id: str
    document_version: int
    event_type: str
    payload: dict[str, Any]
    correlation_id: str
    occurred_at: str = field(default_factory=_utcnow_iso)
    event_id: str = field(default_factory=lambda: str(uuid4()))

    def __post_init__(self) -> None:
        if self.event_type not in _VALID_EVENT_TYPES:
            raise ValueError(f"Invalid event_type {self.event_type!r}; expected one of {sorted(_VALID_EVENT_TYPES)}")
        if not self.document_id:
            raise ValueError("document_id is required")
        if self.document_version < 1:
            raise ValueError("document_version must be >= 1")
        if not self.correlation_id:
            raise ValueError("correlation_id is required")

    @property
    def routing_key(self) -> str:
        return self.event_type

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "document_id": self.document_id,
            "document_version": self.document_version,
            "event_type": self.event_type,
            "occurred_at": self.occurred_at,
            "correlation_id": self.correlation_id,
            "payload": self.payload,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DocumentEvent:
        try:
            return cls(
                document_id=str(data["document_id"]),
                document_version=int(data["document_version"]),
                event_type=str(data["event_type"]),
                payload=dict(data.get("payload") or {}),
                correlation_id=str(data["correlation_id"]),
                occurred_at=str(data.get("occurred_at") or _utcnow_iso()),
                event_id=str(data.get("event_id") or uuid4()),
            )
        except KeyError as exc:
            raise ValueError(f"Malformed event envelope: missing field {exc}") from exc


def parse_event(
    *,
    document_id: str,
    document_version: int,
    correlation_id: str,
    object_key: str,
    file_type: str,
    event_id: str | None = None,
    occurred_at: str | None = None,
) -> DocumentEvent:
    return _build(
        event_type=EVENT_TYPE_PARSE,
        document_id=document_id,
        document_version=document_version,
        correlation_id=correlation_id,
        payload={"object_key": object_key, "file_type": file_type},
        event_id=event_id,
        occurred_at=occurred_at,
    )


def embed_event(
    *,
    document_id: str,
    document_version: int,
    correlation_id: str,
    chunk_ids: list[str],
    event_id: str | None = None,
    occurred_at: str | None = None,
) -> DocumentEvent:
    return _build(
        event_type=EVENT_TYPE_EMBED,
        document_id=document_id,
        document_version=document_version,
        correlation_id=correlation_id,
        payload={"chunk_ids": list(chunk_ids)},
        event_id=event_id,
        occurred_at=occurred_at,
    )


def index_event(
    *,
    document_id: str,
    document_version: int,
    correlation_id: str,
    chunk_ids: list[str],
    event_id: str | None = None,
    occurred_at: str | None = None,
) -> DocumentEvent:
    return _build(
        event_type=EVENT_TYPE_INDEX,
        document_id=document_id,
        document_version=document_version,
        correlation_id=correlation_id,
        payload={"chunk_ids": list(chunk_ids)},
        event_id=event_id,
        occurred_at=occurred_at,
    )


def gap_reevaluation_event(
    *,
    document_id: str,
    document_version: int,
    correlation_id: str,
    gap_id: str,
    requested_by: str,
    event_id: str | None = None,
    occurred_at: str | None = None,
) -> DocumentEvent:
    return _build(
        event_type=EVENT_TYPE_GAP_REEVALUATE,
        document_id=document_id,
        document_version=document_version,
        correlation_id=correlation_id,
        payload={"gap_id": gap_id, "requested_by": requested_by},
        event_id=event_id,
        occurred_at=occurred_at,
    )


def _build(
    *,
    event_type: str,
    document_id: str,
    document_version: int,
    correlation_id: str,
    payload: dict[str, Any],
    event_id: str | None,
    occurred_at: str | None,
) -> DocumentEvent:
    kwargs: dict[str, Any] = {
        "document_id": document_id,
        "document_version": document_version,
        "event_type": event_type,
        "payload": payload,
        "correlation_id": correlation_id,
    }
    if event_id is not None:
        kwargs["event_id"] = event_id
    if occurred_at is not None:
        kwargs["occurred_at"] = occurred_at
    return DocumentEvent(**kwargs)


__all__ = [
    "EVENT_TYPE_PARSE",
    "EVENT_TYPE_EMBED",
    "EVENT_TYPE_INDEX",
    "EVENT_TYPE_GAP_REEVALUATE",
    "DocumentEvent",
    "parse_event",
    "embed_event",
    "index_event",
    "gap_reevaluation_event",
]
