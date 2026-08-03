"""UnitOfWork adapter bound to an already-open :class:`AsyncSession`.

Used by the MCP :class:`~copilot.agent.executor.ToolExecutor`, which owns ONE
session per tool invocation and must hand the application services a
:class:`~copilot.application.ports.UnitOfWork` that reuses that session (so the
audit row and the tool's write share a single transaction). The executor cannot
use :class:`~copilot.infrastructure.database.unit_of_work.SqlAlchemyUnitOfWork`
because that adapter opens its own session from a factory; this adapter wraps a
caller-supplied session instead and constructs the concrete repositories
against it.

Lives in ``infrastructure`` (not ``application``) because it imports the concrete
SQLAlchemy repositories. The application services program only against the
:class:`UnitOfWork` port and never import this class.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from copilot.application.ports import (
    AuthRepositoryPort,
    ChatRepositoryPort,
    DocumentRepositoryPort,
    OutboxRepositoryPort,
)


class SessionUnitOfWork:
    """UnitOfWork bound to a pre-existing AsyncSession.

    The session is NOT opened or closed here: the caller (the MCP executor)
    owns its lifecycle and commits/rolls back. Repositories are constructed
    lazily so an unused repo does not force the ORM graph to load.
    """

    def __init__(self, session: AsyncSession) -> None:
        self._session = session
        self._document_repo: DocumentRepositoryPort | None = None
        self._auth_repo: AuthRepositoryPort | None = None
        self._chat_repo: ChatRepositoryPort | None = None
        self._outbox_repo: OutboxRepositoryPort | None = None

    @property
    def document_repo(self) -> DocumentRepositoryPort:
        if self._document_repo is None:
            from copilot.infrastructure.repositories.document import DocumentRepository

            self._document_repo = DocumentRepository(self._session)
        assert self._document_repo is not None
        return self._document_repo

    @property
    def auth_repo(self) -> AuthRepositoryPort:
        if self._auth_repo is None:
            from copilot.infrastructure.repositories.auth import AuthRepository

            self._auth_repo = AuthRepository(self._session)
        assert self._auth_repo is not None
        return self._auth_repo

    @property
    def chat_repo(self) -> ChatRepositoryPort:
        if self._chat_repo is None:
            from copilot.infrastructure.repositories.chat import ChatRepository

            self._chat_repo = ChatRepository(self._session)
        assert self._chat_repo is not None
        return self._chat_repo

    @property
    def outbox_repo(self) -> OutboxRepositoryPort:
        if self._outbox_repo is None:
            from copilot.infrastructure.repositories.outbox import OutboxRepository

            self._outbox_repo = OutboxRepository(self._session)
        return self._outbox_repo

    @property
    def session(self) -> AsyncSession:
        return self._session

    async def __aenter__(self) -> SessionUnitOfWork:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        # The executor owns the session lifecycle; do not close it here. Roll
        # back on exception so partial work is discarded; a clean exit leaves
        # the commit to the executor/router.
        if exc_type is not None:
            await self._session.rollback()

    async def commit(self) -> None:
        await self._session.commit()

    async def rollback(self) -> None:
        await self._session.rollback()
