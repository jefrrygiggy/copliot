from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID


@dataclass
class User:
    id: UUID
    username: str
    email: str
    password_hash: str
    department_id: UUID | None = None
    status: int = 1  # 1=active, 0=disabled
    created_at: datetime | None = None
    updated_at: datetime | None = None
    roles: list[Role] = field(default_factory=list)


@dataclass
class Department:
    id: UUID
    name: str
    description: str | None = None


@dataclass
class Role:
    id: UUID
    name: str
    code: str  # ADMIN, KNOWLEDGE_MANAGER, EMPLOYEE
    description: str | None = None
    permissions: list[Permission] = field(default_factory=list)


@dataclass
class Permission:
    id: UUID
    name: str
    code: str  # document:upload, document:delete, gap:view, user:manage
