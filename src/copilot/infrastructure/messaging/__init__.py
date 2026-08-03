"""Messaging infrastructure adapters.

Owns the :class:`~copilot.infrastructure.messaging.ports.PublishPort`
abstraction and its concrete RabbitMQ adapter. Application services depend on
the port so publish failures surface as typed
:class:`~copilot.domain.document.exceptions.PublishError` and can be injected
in tests.
"""

from __future__ import annotations

from copilot.infrastructure.messaging.ports import PublishPort

__all__ = ["PublishPort"]
