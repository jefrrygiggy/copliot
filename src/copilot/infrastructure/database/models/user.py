from sqlalchemy import Column, ForeignKey, Integer, SmallInteger, String, Table
from sqlalchemy.orm import Mapped, mapped_column, relationship

from copilot.infrastructure.database.models.base import Base, TimestampMixin, UUIDMixin

user_roles = Table(
    "user_roles",
    Base.metadata,
    Column("user_id", ForeignKey("users.id"), primary_key=True),
    Column("role_id", ForeignKey("roles.id"), primary_key=True),
)


class UserModel(Base, UUIDMixin, TimestampMixin):
    __tablename__ = "users"

    username: Mapped[str] = mapped_column(String(50), unique=True, index=True)
    email: Mapped[str] = mapped_column(String(100), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    credential_version: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    department_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("departments.id"))
    status: Mapped[int] = mapped_column(SmallInteger, default=1)

    department: Mapped["DepartmentModel | None"] = relationship(  # noqa: F821
        "DepartmentModel", lazy="selectin"
    )
    roles: Mapped[list["RoleModel"]] = relationship(  # noqa: F821
        secondary=user_roles, back_populates="users", lazy="selectin"
    )
