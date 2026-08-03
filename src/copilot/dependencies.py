"""Global FastAPI dependencies.

Transaction ownership contract (phase 2):
    ``get_uow`` yields a :class:`~copilot.application.ports.UnitOfWork` whose
    repositories share ONE :class:`~sqlalchemy.ext.asyncio.AsyncSession`.
    Application services are constructed with the UoW and read
    ``uow.document_repo`` / ``uow.auth_repo`` / ``uow.chat_repo``. Routers MUST
    NOT call ``session.commit()`` / ``session.rollback()`` themselves -- the UoW
    (or, for streaming endpoints, the service inside a UoW context) commits
    exactly once at the end of the request.

``get_db`` is retained for the few legacy callers that still consume a bare
:class:`AsyncSession` (audit logging helpers, health checks). New code uses
``get_uow``.
"""

from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.infrastructure.database.connection import async_session_factory
from copilot.infrastructure.database.unit_of_work import SqlAlchemyUnitOfWork
from copilot.infrastructure.repositories.system_settings import SystemSettingsRepository


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Yield a bare AsyncSession (legacy callers only).

    Prefer :func:`get_uow` for any path that constructs an application service.
    """
    async with async_session_factory() as session:
        yield session


async def get_uow() -> AsyncGenerator[SqlAlchemyUnitOfWork, None]:
    """Yield a UnitOfWork backed by the shared async session factory.

    The UoW opens its session in ``__aenter__`` (so the repositories share one
    transaction) and closes it on exit. Routers receive the UoW and pass it to
    services; they commit once via ``await uow.commit()`` or let the
    ``async with uow:`` block roll back on exception.
    """
    async with SqlAlchemyUnitOfWork(async_session_factory) as uow:
        yield uow


def get_system_settings_repository(
    uow: Annotated[SqlAlchemyUnitOfWork, Depends(get_uow)],
) -> SystemSettingsRepository:
    """Build a settings repository on the request's shared UoW transaction."""
    return SystemSettingsRepository(uow.session)
