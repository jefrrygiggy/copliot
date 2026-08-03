"""Worker entrypoints package.

Owns the separate background-worker processes that are NOT the web process:

* :mod:`copilot.workers.consumer_worker` - ``python -m copilot.workers.consumer_worker``
  starts the parse/embed/index consumers (via the shared ``ConsumerRunner`` from
  the broker-hardening subtask) with signal-based graceful shutdown.
* :mod:`copilot.workers.dispatcher_worker` - ``python -m copilot.workers.dispatcher_worker``
  runs the outbox dispatcher (poll PENDING -> publish with confirms ->
  DISPATCHED / FAILED with bounded backoff).

The web process (``copilot.main``) is NOT the sole owner of background jobs;
``ENABLE_RABBITMQ_CONSUMERS`` in the web process is DEPRECATED in favour of
these dedicated worker services (synthesis wires docker-compose + Makefile).

These modules import sibling-owned code lazily so that a ``--dry-run`` /
``--check`` invocation can validate the topology/import surface without any
live network dependency, and so the hermetic worker-lifecycle tests can inject
fakes through the ``run(stop_event)`` seam.
"""

from __future__ import annotations

__all__: list[str] = []
