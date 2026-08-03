from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from copilot.config import settings
from copilot.dependencies import get_db, get_uow
from copilot.infrastructure.database.models.base import Base
from copilot.infrastructure.database.models.permission import PermissionModel
from copilot.infrastructure.database.models.role import RoleModel, role_permissions
from copilot.infrastructure.database.models.user import UserModel, user_roles
from copilot.infrastructure.database.unit_of_work import SqlAlchemyUnitOfWork
from copilot.main import app

# Use in-memory SQLite for testing (no external DB dependency, no file cleanup)
TEST_DATABASE_URL = "sqlite+aiosqlite://"

test_engine = create_async_engine(TEST_DATABASE_URL, echo=False)
test_session_factory = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)


@pytest.fixture(autouse=True)
def configure_test_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make integration auth behavior explicit and independent of test order."""
    monkeypatch.setattr(settings, "ALLOW_SELF_REGISTER", True)
    monkeypatch.setattr(settings, "COOKIE_SECURE", False)


async def grant_test_permission(username: str, permission_code: str) -> None:
    """Grant one capability to an integration-test user in the shared DB."""

    async with test_session_factory() as session:
        user = (
            await session.execute(select(UserModel).where(UserModel.username == username))
        ).scalar_one()
        permission = PermissionModel(code=permission_code, name=permission_code)
        role = RoleModel(
            name=f"Test {permission_code}",
            code=f"TEST_{username.upper()}_{permission_code.upper().replace(':', '_')}",
        )
        session.add_all([permission, role])
        await session.flush()
        await session.execute(
            insert(role_permissions).values(
                role_id=role.id, permission_id=permission.id
            )
        )
        await session.execute(
            insert(user_roles).values(user_id=user.id, role_id=role.id)
        )
        await session.commit()


@pytest_asyncio.fixture(autouse=True)
async def setup_database() -> AsyncGenerator[None, None]:
    """Create tables before each test, drop after."""
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


async def override_get_db() -> AsyncGenerator[AsyncSession, None]:
    async with test_session_factory() as session:
        yield session


async def override_get_uow() -> AsyncGenerator[SqlAlchemyUnitOfWork, None]:
    """Yield a UoW backed by the in-memory SQLite test session factory.

    Integration tests share one DB with assertions because the UoW uses the
    same ``test_session_factory``; the ``setup_database`` fixture (autouse)
    creates the schema before each test.
    """
    async with SqlAlchemyUnitOfWork(test_session_factory) as uow:
        yield uow


app.dependency_overrides[get_db] = override_get_db
app.dependency_overrides[get_uow] = override_get_uow


@pytest_asyncio.fixture
async def client() -> AsyncGenerator[AsyncClient, None]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest_asyncio.fixture
async def db_session() -> AsyncGenerator[AsyncSession, None]:
    async with test_session_factory() as session:
        yield session
