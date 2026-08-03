"""ACL filter construction for document retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy.ext.asyncio import AsyncSession

from copilot.config import settings
from copilot.infrastructure.repositories.auth import AuthRepository
from copilot.infrastructure.repositories.document import DocumentRepository


@dataclass(slots=True)
class ACLFilter:
    user_id: str
    department_id: str | None = None
    role_ids: list[str] = field(default_factory=list)
    role_codes: list[str] = field(default_factory=list)
    accessible_document_ids: list[str] = field(default_factory=list)
    is_admin: bool = False


class ACLService:
    def __init__(self, session: AsyncSession) -> None:
        self.auth_repo = AuthRepository(session)
        self.document_repo = DocumentRepository(session)

    async def build_filter(self, user_id: str) -> ACLFilter:
        department_id = await self.auth_repo.get_user_department_id(user_id)
        role_ids = await self.auth_repo.get_user_role_ids(user_id)
        role_codes = await self.auth_repo.get_user_roles(user_id)
        # Case-insensitive: DB stores uppercase codes (e.g. "ADMIN"), but the
        # admin set is defined in lowercase. Normalize both sides so "ADMIN",
        # "Admin", "admin" all match.
        admin_codes = {"admin", "super_admin", "administrator"}
        is_admin = any(code.lower() in admin_codes for code in role_codes)
        accessible_document_ids = []
        if not is_admin:
            accessible_document_ids = await self.document_repo.get_accessible_doc_ids(
                department_id=department_id,
                role_ids=role_ids,
                include_public=True,
                tenant_id=settings.DEFAULT_TENANT_ID,
            )
        return ACLFilter(
            user_id=user_id,
            department_id=department_id,
            role_ids=role_ids,
            role_codes=role_codes,
            accessible_document_ids=accessible_document_ids,
            is_admin=is_admin,
        )
