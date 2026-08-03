"""In-process readiness / liveness signal for worker processes.

This is intentionally NOT a FastAPI router and does NOT live under
``copilot/interfaces/``. Worker readiness is an in-process concern owned by the
worker subtask; a ``/health`` HTTP probe wired against this flag is the
synthesis agent's compose concern (a tiny sidecar or a shared health router
may read ``ReadyFlag``), never a new shared router added to ``main.py``.

Workers set ``ready=True`` after their first successful poll/consume cycle and
``clear()`` it during shutdown so a load balancer / orchestrator stops sending
traffic (or, for the dispatcher, so compose readiness flips false while the
process drains).

The signal is thread-safe enough for asyncio: ``ReadyFlag`` only flips an
``asyncio.Event`` and a plain bool. The bool is exposed via ``__bool__`` so
``if ready_flag:`` works in synchronous health checks; the ``asyncio.Event`` is
awaitable inside the worker loop for backpressure-aware readiness.
"""

from __future__ import annotations

import asyncio
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Self


class ReadyFlag:
    """Lightweight readiness flag shared between a worker loop and a probe.

    ``True`` means "this worker has completed at least one successful cycle
    and is currently able to make progress". ``False`` means "starting up,
    draining, or shutting down - do not consider this instance live".
    """

    __slots__ = ("_ready", "_event", "_lock", "_alive")

    def __init__(self) -> None:
        self._ready: bool = False
        # asyncio.Event is bound to a running loop on first set/wait; workers
        # always run inside one, so this is safe. Probes that only read the bool
        # never touch the event.
        self._event: asyncio.Event = asyncio.Event()
        self._lock: threading.Lock = threading.Lock()
        self._alive: bool = True

    # -- readiness -----------------------------------------------------------

    def set(self) -> None:
        """Mark the worker as ready (first successful cycle completed)."""
        with self._lock:
            self._ready = True
        self._event.set()

    def clear(self) -> None:
        """Mark the worker as not-ready (startup / draining / shutdown)."""
        with self._lock:
            self._ready = False
        self._event.clear()

    def __bool__(self) -> bool:
        """Truthiness == readiness, so ``if ready_flag:`` works in probes."""
        return self._ready

    @property
    def is_ready(self) -> bool:
        """Explicit readiness accessor for non-``__bool__`` call sites."""
        return self._ready

    async def wait_ready(self) -> None:
        """Await readiness. Used by the worker loop to gate drain behaviour."""
        await self._event.wait()

    # -- liveness ------------------------------------------------------------
    # Liveness is separate from readiness: a process is alive while its loop
    # runs and dead once shutdown completes. A kube-style liveness probe flips
    # to "not alive" only after the worker has exited its run loop.

    def mark_dead(self) -> None:
        """Signal that the worker loop has exited (final state)."""
        with self._lock:
            self._alive = False
            self._ready = False
        self._event.clear()

    @property
    def is_alive(self) -> bool:
        """Whether the worker process/loop is still running."""
        return self._alive

    # -- lifecycle convenience ---------------------------------------------

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.mark_dead()


__all__ = ["ReadyFlag"]
