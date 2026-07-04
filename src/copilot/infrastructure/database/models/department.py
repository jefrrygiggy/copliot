from sqlalchemy import String, Text
from sqlalchemy.orm import Mapped, mapped_column

from copilot.infrastructure.database.models.base import Base, UUIDMixin


class DepartmentModel(Base, UUIDMixin):
    __tablename__ = "departments"

    name: Mapped[str] = mapped_column(String(100))
    description: Mapped[str | None] = mapped_column(Text)
