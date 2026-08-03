"""Object storage infrastructure adapters.

This package owns the :class:`~copilot.infrastructure.storage.ports.StoragePort`
abstraction and its concrete MinIO adapter. Application services depend on the
port (not the concrete client) so storage failures can be injected in tests
and so synchronous MinIO SDK calls are kept off the event loop.
"""

from __future__ import annotations

from copilot.infrastructure.storage.ports import StoragePort

__all__ = ["StoragePort"]
