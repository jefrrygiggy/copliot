"""Abstract publish port.

The :class:`PublishPort` decouples write-oriented application services from the
concrete RabbitMQ publisher. The application layer depends on this port; the
concrete aio-pika adapter lives in
:mod:`copilot.infrastructure.rabbitmq.publisher`.

Contract guarantees:

* ``publish`` is ``async`` and raises
  :class:`copilot.domain.document.exceptions.PublishError` (retryable) on ANY
  failure: connection, channel, or exchange publish. Failures are NEVER
  swallowed with a bare ``except: pass``; the transaction owner decides the
  outcome (mark the document FAILED with a retryable error so the retry path
  republishes without re-uploading bytes).
* Connect-on-publish is permitted, but a connect failure surfaces as
  :class:`PublishError` rather than being hidden behind silent retry loops.

The ``PublishError`` exception gains ``retryable`` and ``cause`` fields from the
document-exceptions subtask. Because that subtask may land independently, the
port tolerates both the enriched constructor and the plain form; see
:func:`_publish_error` below.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


def _publish_error(message: str, *, cause: Exception | None) -> Any:
    """Build a :class:`PublishError` tolerating an absent ``cause``/``retryable``.

    Mirrors :func:`copilot.infrastructure.storage.ports._storage_error`:

    1. enriched form -> ``PublishError(message, retryable=True, cause=cause)``
    2. plain form -> ``PublishError(message)`` with ``cause`` chained via
       ``__cause__``
    3. fallback -> ``RuntimeError`` if the class is not yet defined (the
       failure is NEVER swallowed)

    In all cases the original ``cause`` is chained so ``raise ... from e``
    tracebacks survive.
    """
    try:
        from copilot.domain.document.exceptions import PublishError
    except ImportError:  # pragma: no cover - defensive until exceptions subtask lands
        err: Any = RuntimeError(message)
        if cause is not None:
            err.__cause__ = cause
        return err

    try:
        err = PublishError(message, retryable=True, cause=cause)
    except TypeError:  # plain constructor (pre-enrichment)
        err = PublishError(message)
        if cause is not None:
            err.__cause__ = cause
    return err


class PublishPort(ABC):
    """Abstract async message-publish port.

    ``publish`` raises
    :class:`copilot.domain.document.exceptions.PublishError` (retryable) on any
    failure. Implementations MUST NOT bare-``except: pass`` over publish errors.
    """

    @abstractmethod
    async def publish(self, routing_key: str, message: dict[str, Any]) -> None:
        """Publish ``message`` (JSON-serializable dict) under ``routing_key``.

        Raises :class:`PublishError` (retryable=True) on connection, channel,
        or exchange-publish failures. The caller (router or tool executor)
        owns the transaction outcome.
        """
        raise NotImplementedError


__all__ = ["PublishPort", "_publish_error", "DocumentEvent"]

# Re-export the canonical event-envelope type so the application ports home
# (copilot.application.ports) can depend on ONE envelope shape without reaching
# past this module into copilot.infrastructure.messaging.events directly. The
# dependency-direction guard permits application/ports.py to import only from
# the authoritative infrastructure port modules (storage.ports / messaging.ports);
# routing DocumentEvent through here keeps that boundary intact while the
# OutboxRepositoryPort signature still references the canonical envelope.
from copilot.domain.document.events import DocumentEvent  # noqa: E402
