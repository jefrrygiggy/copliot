from sqlalchemy import Column, ForeignKey, String, Table, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from copilot.infrastructure.database.models.base import Base, UUIDMixin

role_permissions = Table(
    "role_permissions",
    Base.metadata,
    Column("role_id", ForeignKey("roles.id"), primary_key=True),
    Column("permission_id", ForeignKey("permissions.id"), primary_key=True),
)


class RoleModel(Base, UUIDMixin):
    __tablename__ = "roles"

    name: Mapped[str] = mapped_column(String(50))
    code: Mapped[str] = mapped_column(String(50), unique=True)
    description: Mapped[str | None] = mapped_column(Text)

    users: Mapped[list["UserModel"]] = relationship(  # noqa: F821
        secondary="user_roles", back_populates="roles"
    )
    permissions: Mapped[list["PermissionModel"]] = relationship(  # noqa: F821
        secondary=role_permissions, back_populates="roles"
    )
