"""Transactional-outbox domain types.

This module is the domain home for the outbox state machine and the
``StaleEventError`` raised when a consumer detects a redelivery carrying a
``document_version`` older than the document's current version. It depends on
nothing in infrastructure (only on the existing
:class:`copilot.domain.document.exceptions.DocumentError` base).

Outbox state machine
--------------------
A PENDING row is written in the SAME DB transaction as the domain change
(document create / re-upload / status transition). The outbox dispatcher (a
separate worker) polls PENDING rows, publishes the event envelope, and on
broker-ack marks DISPATCHED with ``attempts++`` and ``last_attempted_at``. On
``PublishError`` it applies bounded exponential backoff and leaves the row
PENDING up to ``MAX_DISPATCH_ATTEMPTS``, after which it marks FAILED (terminal).
A COMPLETED event is one whose downstream effect is confirmed.

Note: the outbox ``FAILED`` state is a SEPARATE ``OutboxStatus`` and is NOT a
:class:`copilot.domain.document.entities.DocumentStatus`. The document status
machine and the outbox status machine are independent.
"""

from __future__ import annotations

from enum import StrEnum

from copilot.domain.document.exceptions import DocumentError


class OutboxStatus(StrEnum):
    """Lifecycle of an outbox row from creation through dispatch.

    ``StrEnum`` so members are plain ``str`` values (``OutboxStatus.PENDING
    == "PENDING"``), matching the contract's ``Enum(str)`` requirement while
    satisfying the modern ruff ``UP042`` rule. The DB column stays
    ``VARCHAR(20)``; code reads/writes members via ``.value``.

    Transitions:

    * ``PENDING -> DISPATCHED``  : broker confirmed publish (attempts++).
    * ``PENDING -> FAILED``      : exhausted ``MAX_DISPATCH_ATTEMPTS`` (terminal).
    * ``DISPATCHED -> COMPLETED``: downstream effect confirmed (optional ack-back).
    """

    PENDING = "PENDING"
    DISPATCHED = "DISPATCHED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


class StaleEventError(DocumentError):
    """A redelivered event carries an obsolete ``document_version``.

    Raised when a consumer detects ``event.document_version`` is strictly less
    than the document's current ``version`` at handle time. A stale event is
    NOT re-processed: the consumer acks the message and logs a warning without
    mutating state (per the dedup contract a stale redelivery is a no-op for
    the consumer; this error is the typed signal the worker logs).

    Non-retryable: re-delivering the same stale version will never become fresh.
    """

    retryable = False

    def __init__(
        self,
        message: str = "",
        *,
        document_id: str | None = None,
        event_version: int | None = None,
        current_version: int | None = None,
    ) -> None:
        super().__init__(message)
        self.document_id: str | None = document_id
        self.event_version: int | None = event_version
        self.current_version: int | None = current_version

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return self.message or (
            f"Stale event for document {self.document_id}: "
            f"event_version={self.event_version} < current_version={self.current_version}"
        )


__all__ = ["OutboxStatus", "StaleEventError"]
