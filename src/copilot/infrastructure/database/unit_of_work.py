"""SQLAlchemy :class:`~copilot.application.ports.UnitOfWork` adapter.

Infrastructure-side realization of the application-layer UnitOfWork protocol.
It wraps a single :class:`~sqlalchemy.ext.asyncio.AsyncSession`, constructs
the three repositories on ``__aenter__`` (so they share one transaction),
and delegates ``commit``/``rollback`` to the session.

This adapter is the ONLY place that owns transaction semantics for the
application services. Routers receive a UnitOfWork (via the ``get_uow``
FastAPI dependency, wired by synthesis in ``copilot.dependencies``) and pass
it to services; they MUST NOT call ``db.commit()``/``db.rollback()``.

Wiring this adapter into ``dependencies.get_uow`` is owned by the synthesis
agent - this module only defines the adapter.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from copilot.application.ports import (
    AuthRepositoryPort,
    ChatRepositoryPort,
    DocumentRepositoryPort,
    OutboxRepositoryPort,
)

# This adapter structurally satisfies the application-layer ``UnitOfWork``
# Protocol (verified in tests/unit/test_application_ports.py). We import the
# repo port protocols here only for the property return annotations; the
# UnitOfWork protocol itself is referenced by the test suite's isinstance
# check rather than imported, to avoid an unused-import finding.


class SqlAlchemyUnitOfWork:
    """UnitOfWork backed by a SQLAlchemy ``AsyncSession``.

    Parameters
    ----------
    session_factory:
        An ``async_sessionmaker`` yielding ``AsyncSession`` instances. The
        UOW opens a session in ``__aenter__`` and closes it in ``__aexit__``
        so the session lifecycle is bounded by the ``async with uow:`` block.
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory
        # Populated in __aenter__; remain None until the UOW is entered so a
        # mistakenly used UOW fails loudly instead of silently no-op'ing.
        self._session: AsyncSession | None = None
        self._auth_repo: AuthRepositoryPort | None = None
        self._chat_repo: ChatRepositoryPort | None = None
        self._document_repo: DocumentRepositoryPort | None = None
        self._outbox_repo: OutboxRepositoryPort | None = None

    # -- repository accessors ----------------------------------------------
    @property
    def auth_repo(self) -> AuthRepositoryPort:
        repo = self._auth_repo
        if repo is None:  # pragma: no cover - guard for misuse outside `async with`
            raise RuntimeError("UnitOfWork used outside of `async with` block")
        return repo

    @property
    def chat_repo(self) -> ChatRepositoryPort:
        repo = self._chat_repo
        if repo is None:  # pragma: no cover - guard for misuse outside `async with`
            raise RuntimeError("UnitOfWork used outside of `async with` block")
        return repo

    @property
    def document_repo(self) -> DocumentRepositoryPort:
        repo = self._document_repo
        if repo is None:  # pragma: no cover - guard for misuse outside `async with`
            raise RuntimeError("UnitOfWork used outside of `async with` block")
        return repo

    @property
    def outbox_repo(self) -> OutboxRepositoryPort:
        repo = self._outbox_repo
        if repo is None:
            raise RuntimeError("UnitOfWork used outside of `async with` block")
        return repo

    @property
    def session(self) -> AsyncSession:
        """The underlying session (infrastructure escape hatch, not for services)."""
        session = self._session
        if session is None:  # pragma: no cover - guard for misuse outside `async with`
            raise RuntimeError("UnitOfWork used outside of `async with` block")
        return session

    # -- async context manager ---------------------------------------------
    async def __aenter__(self) -> SqlAlchemyUnitOfWork:
        # Import the concrete repos lazily so this module does not pull the
        # full ORM graph at import time (and so a unit test importing only
        # the ports is never forced to load SQLAlchemy repositories).
        from copilot.infrastructure.repositories.auth import AuthRepository
        from copilot.infrastructure.repositories.chat import ChatRepository
        from copilot.infrastructure.repositories.document import DocumentRepository
        from copilot.infrastructure.repositories.outbox import OutboxRepository

        self._session = self._session_factory()
        session = self._session
        # The concrete repositories currently return ORM models; once t2/t3/t4
        # add their ORM->DTO mappers they will fully satisfy the port return
        # types. Today they are structurally compatible with the port method
        # signatures the UOW exposes; the document repo's write methods take
        # DTOs/Any so its assignment needs an ignore until the mapper lands.
        self._auth_repo = AuthRepository(session)
        self._chat_repo = ChatRepository(session)
        self._document_repo = DocumentRepository(session)  # type: ignore[assignment]
        self._outbox_repo = OutboxRepository(session)
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if exc_type is not None:
                # An exception escaped the `async with` body: roll back so
                # partial work never commits. The original exception is
                # re-raised by the context manager protocol automatically.
                await self.rollback()
            # NOTE: we intentionally do NOT auto-commit on a clean exit here.
            # The application services/routers decide when to commit via an
            # explicit ``await uow.commit()`` so transaction boundaries are
            # explicit and streaming endpoints can commit after the stream.
        finally:
            session = self._session
            self._session = None
            self._auth_repo = None
            self._chat_repo = None
            self._document_repo = None
            self._outbox_repo = None
            if session is not None:
                await session.close()

    # -- transaction control ----------------------------------------------
    async def commit(self) -> None:
        session = self._session
        if session is None:  # pragma: no cover - guard for misuse outside `async with`
            raise RuntimeError("UnitOfWork used outside of `async with` block")
        await session.commit()

    async def rollback(self) -> None:
        session = self._session
        if session is None:  # pragma: no cover - guard for misuse outside `async with`
            raise RuntimeError("UnitOfWork used outside of `async with` block")
        await session.rollback()
