from sqlalchemy import String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from copilot.infrastructure.database.models.base import Base, UUIDMixin


class PermissionModel(Base, UUIDMixin):
    __tablename__ = "permissions"

    name: Mapped[str] = mapped_column(String(100))
    code: Mapped[str] = mapped_column(String(100), unique=True)

    roles: Mapped[list["RoleModel"]] = relationship(  # noqa: F821
        secondary="role_permissions", back_populates="permissions"
    )
