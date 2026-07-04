from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.infrastructure.database.models.permission import PermissionModel
from copilot.infrastructure.database.models.role import RoleModel
from copilot.infrastructure.database.models.user import UserModel


class AuthRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_user_by_username(self, username: str) -> UserModel | None:
        result = await self.session.execute(
            select(UserModel).where(UserModel.username == username)
        )
        return result.scalar_one_or_none()

    async def get_user_by_email(self, email: str) -> UserModel | None:
        result = await self.session.execute(
            select(UserModel).where(UserModel.email == email)
        )
        return result.scalar_one_or_none()

    async def get_user_by_id(self, user_id: str) -> UserModel | None:
        result = await self.session.execute(
            select(UserModel).where(UserModel.id == user_id)
        )
        return result.scalar_one_or_none()

    async def create_user(self, user: UserModel) -> UserModel:
        self.session.add(user)
        await self.session.flush()
        return user

    async def get_user_permissions(self, user_id: str) -> list[str]:
        """Get all permission codes for a user via their roles."""
        result = await self.session.execute(
            select(PermissionModel.code)
            .join(RoleModel.permissions)
            .join(UserModel.roles)
            .where(UserModel.id == user_id)
            .distinct()
        )
        return [row[0] for row in result.all()]

    async def get_user_roles(self, user_id: str) -> list[str]:
        """Get all role codes for a user."""
        result = await self.session.execute(
            select(RoleModel.code).join(UserModel.roles).where(UserModel.id == user_id)
        )
        return [row[0] for row in result.all()]

    async def get_user_role_ids(self, user_id: str) -> list[str]:
        """Get all role IDs for a user."""
        result = await self.session.execute(
            select(RoleModel.id).join(UserModel.roles).where(UserModel.id == user_id)
        )
        return [str(row[0]) for row in result.all()]

    async def get_user_department_id(self, user_id: str) -> str | None:
        """Get the user's department ID."""
        result = await self.session.execute(
            select(UserModel.department_id).where(UserModel.id == user_id)
        )
        value = result.scalar_one_or_none()
        return str(value) if value else None

    async def list_users(self, offset: int = 0, limit: int = 20) -> list[UserModel]:
        result = await self.session.execute(select(UserModel).offset(offset).limit(limit))
        return list(result.scalars().all())
