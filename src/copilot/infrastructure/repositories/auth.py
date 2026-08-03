from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from copilot.application.auth.dto import DepartmentDTO, PermissionDTO, RoleDTO, UserDTO
from copilot.application.ports import AuthRepositoryPort
from copilot.infrastructure.database.models.department import DepartmentModel
from copilot.infrastructure.database.models.permission import PermissionModel
from copilot.infrastructure.database.models.role import RoleModel, role_permissions
from copilot.infrastructure.database.models.user import UserModel, user_roles


class AuthRepository(AuthRepositoryPort):
    """SQLAlchemy implementation of ``AuthRepositoryPort``.

    Maps ORM ``UserModel`` rows to ``UserDTO`` at the boundary so application
    services never see ORM objects. All read methods return DTOs (or ``None``);
    ``create_user`` accepts a DTO, persists a ``UserModel``, and returns the
    DTO back to the caller.
    """

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    @staticmethod
    def _to_dto(user: UserModel) -> UserDTO:
        """Map a persisted ``UserModel`` to the application boundary DTO."""
        return UserDTO(
            id=str(user.id),
            username=user.username,
            email=user.email,
            password_hash=user.password_hash,
            status=int(user.status) if user.status is not None else 0,
            department_id=str(user.department_id) if user.department_id else None,
            credential_version=int(user.credential_version or 0),
        )

    @staticmethod
    def _role_to_dto(role: RoleModel) -> RoleDTO:
        return RoleDTO(
            id=str(role.id),
            code=role.code,
            name=role.name,
            description=role.description,
            permission_ids=tuple(str(item.id) for item in role.permissions),
        )

    async def get_user_by_username(self, username: str) -> UserDTO | None:
        result = await self.session.execute(
            select(UserModel).where(UserModel.username == username)
        )
        user = result.scalar_one_or_none()
        return self._to_dto(user) if user else None

    async def get_user_by_email(self, email: str) -> UserDTO | None:
        result = await self.session.execute(
            select(UserModel).where(UserModel.email == email)
        )
        user = result.scalar_one_or_none()
        return self._to_dto(user) if user else None

    async def get_user_by_id(self, user_id: str) -> UserDTO | None:
        result = await self.session.execute(
            select(UserModel).where(UserModel.id == user_id)
        )
        user = result.scalar_one_or_none()
        return self._to_dto(user) if user else None

    async def create_user(self, user: UserDTO) -> UserDTO:
        """Persist a new user from a ``UserDTO`` and return the stored DTO.

        The caller supplies identity fields (id/username/email/password_hash/
        status/department_id) on the DTO; the repository materializes the ORM
        model, flushes to obtain server-side defaults (timestamps), and maps
        back to a DTO so no ORM object crosses the boundary.
        """
        model = UserModel(
            id=user.id,
            username=user.username,
            email=user.email,
            password_hash=user.password_hash,
            status=user.status,
            department_id=user.department_id,
            credential_version=user.credential_version,
        )
        self.session.add(model)
        await self.session.flush()
        return self._to_dto(model)

    async def update_password(
        self, user_id: str, *, password_hash: str
    ) -> UserDTO:
        """Replace the password and invalidate every previously issued JWT."""
        result = await self.session.execute(
            select(UserModel).where(UserModel.id == user_id).with_for_update()
        )
        user = result.scalar_one()
        user.password_hash = password_hash
        user.credential_version = int(user.credential_version or 0) + 1
        await self.session.flush()
        return self._to_dto(user)

    async def get_user_permissions(self, user_id: str) -> list[str]:
        """Get all permission codes for a user via their roles.

        Anchored on the user and joined through a single path
        (user_roles -> roles -> role_permissions -> permissions) so the SQL never
        references the ``roles`` table twice, which would raise an "ambiguous
        column name" error on dialects like SQLite. ``PermissionModel.code`` is
        selected directly off the joined permissions.
        """
        result = await self.session.execute(
            select(PermissionModel.code)
            .select_from(UserModel)
            .join(user_roles, user_roles.c.user_id == UserModel.id)
            .join(RoleModel, RoleModel.id == user_roles.c.role_id)
            .join(role_permissions, role_permissions.c.role_id == RoleModel.id)
            .join(PermissionModel, PermissionModel.id == role_permissions.c.permission_id)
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

    async def list_users(self, offset: int = 0, limit: int = 20) -> list[UserDTO]:
        result = await self.session.execute(select(UserModel).offset(offset).limit(limit))
        return [self._to_dto(u) for u in result.scalars().all()]

    async def list_roles(self) -> list[RoleDTO]:
        result = await self.session.execute(
            select(RoleModel)
            .options(selectinload(RoleModel.permissions))
            .order_by(RoleModel.code)
        )
        return [self._role_to_dto(role) for role in result.scalars().all()]

    async def list_permissions(self) -> list[PermissionDTO]:
        result = await self.session.execute(
            select(PermissionModel).order_by(PermissionModel.code)
        )
        return [
            PermissionDTO(id=str(item.id), code=item.code, name=item.name)
            for item in result.scalars().all()
        ]

    async def list_departments(self) -> list[DepartmentDTO]:
        result = await self.session.execute(
            select(DepartmentModel).order_by(DepartmentModel.name)
        )
        return [
            DepartmentDTO(id=str(item.id), name=item.name, description=item.description)
            for item in result.scalars().all()
        ]

    async def update_user_access(
        self,
        user_id: str,
        *,
        role_ids: list[str],
        department_id: str | None,
        status: int,
    ) -> UserDTO:
        result = await self.session.execute(
            select(UserModel)
            .options(selectinload(UserModel.roles))
            .where(UserModel.id == user_id)
        )
        user = result.scalar_one()
        roles_result = (
            await self.session.execute(select(RoleModel).where(RoleModel.id.in_(role_ids)))
            if role_ids
            else None
        )
        user.roles = list(roles_result.scalars().all()) if roles_result is not None else []
        user.department_id = department_id
        user.status = status
        await self.session.flush()
        return self._to_dto(user)

    async def update_role_permissions(
        self, role_id: str, permission_ids: list[str]
    ) -> RoleDTO:
        result = await self.session.execute(
            select(RoleModel)
            .options(selectinload(RoleModel.permissions))
            .where(RoleModel.id == role_id)
        )
        role = result.scalar_one()
        permissions_result = (
            await self.session.execute(
                select(PermissionModel).where(PermissionModel.id.in_(permission_ids))
            )
            if permission_ids
            else None
        )
        role.permissions = (
            list(permissions_result.scalars().all())
            if permissions_result is not None
            else []
        )
        await self.session.flush()
        return self._role_to_dto(role)
