"""Unit tests for the application Ports + UnitOfWork abstraction (subtask t1).

Verifies the clean-architecture boundary owned by t1:

* every port + the UnitOfWork protocol is importable from
  ``copilot.application.ports`` with the expected public names,
* ``ports.py`` imports NOTHING from SQLAlchemy, ``AsyncSession``, ORM models,
  or concrete infrastructure repositories (``copilot.infrastructure.repositories.*``)
  so the application layer stays pure and unit-testable with fakes,
* the application DTOs (UserDTO/ChatSessionDTO/ChatMessageDTO/DocumentDTO) are
  frozen and carry the contracted fields,
* ``StoragePort``/``PublishPort`` are re-exported from the authoritative
  infrastructure port modules so application code imports every port from one
  place,
* a trivial in-memory ``FakeUnitOfWork`` satisfies the ``UnitOfWork`` Protocol
  (runtime-checkable) so the synthesis-level ``get_uow`` dependency and t5's
  fake repos have a stable contract to program against.

These tests deliberately avoid importing SQLAlchemy so they are hermetic.
"""

from __future__ import annotations

import ast
import inspect
from collections.abc import AsyncIterator
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from pathlib import Path

import pytest

from copilot.application.auth.dto import DepartmentDTO, PermissionDTO, RoleDTO, UserDTO
from copilot.application.chat.dto import ChatMessageDTO, ChatSessionDTO
from copilot.application.document.dto import DocumentACLDTO, DocumentDTO
from copilot.application.ports import (
    AuthRepositoryPort,
    ChatCachePort,
    ChatRepositoryPort,
    ClockPort,
    DocumentQueryPort,
    DocumentRepositoryPort,
    IDGeneratorPort,
    RagEnginePort,
    TokenRevocationPort,
    UnitOfWork,
)
from copilot.infrastructure.messaging.ports import PublishPort as InfraPublishPort
from copilot.infrastructure.storage.ports import StoragePort as InfraStoragePort

PORTS_FILE = Path(inspect.getfile(__import__("copilot.application.ports", fromlist=["ports"])))


# ---------------------------------------------------------------------------
# Importability + public surface
# ---------------------------------------------------------------------------
class TestPortsImportable:
    def test_all_expected_ports_are_exported(self) -> None:
        from copilot.application import ports as ports_mod

        expected = {
            "AuthRepositoryPort",
            "ChatRepositoryPort",
            "DocumentRepositoryPort",
            "DocumentQueryPort",
            "UnitOfWork",
            "TokenRevocationPort",
            "ClockPort",
            "IDGeneratorPort",
            "RagEnginePort",
            "ChatCachePort",
            "StoragePort",
            "PublishPort",
        }
        exported = set(ports_mod.__all__)
        assert expected <= exported, f"missing ports: {expected - exported}"

    def test_re_exported_storage_and_publish_ports_are_the_authoritative_ones(self) -> None:
        # ports.py must re-export, NOT redefine, the authoritative ports.
        from copilot.application import ports as ports_mod

        assert ports_mod.StoragePort is InfraStoragePort
        assert ports_mod.PublishPort is InfraPublishPort


# ---------------------------------------------------------------------------
# Dependency-direction guard: ports.py is infrastructure-free
# ---------------------------------------------------------------------------
class TestPortsInfraFree:
    """ports.py must not import sqlalchemy, AsyncSession, ORM models, or
    concrete repositories - so the application layer never drags in the ORM
    graph or a DB driver just to reference a port."""

    @staticmethod
    def _imported_module_names(source: str) -> set[str]:
        """Return the set of top-level + ``from`` module names imported in source."""
        tree = ast.parse(source)
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    names.add(alias.name.split(".")[0])
                    names.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module)
                names.add(node.module.split(".")[0])
        return names

    def test_ports_source_has_no_sqlalchemy_import(self) -> None:
        source = PORTS_FILE.read_text(encoding="utf-8")
        names = self._imported_module_names(source)
        assert "sqlalchemy" not in names, "ports.py must not import sqlalchemy"
        # ``AsyncSession`` must never be IMPORTED (it would drag in the ORM
        # driver). Prose mentions in docstrings are fine, so we only assert
        # against the imported-module set, not the raw source string.
        assert "sqlalchemy.ext.asyncio" not in names
        assert "AsyncSession" not in names

    def test_ports_does_not_import_concrete_repositories(self) -> None:
        source = PORTS_FILE.read_text(encoding="utf-8")
        names = self._imported_module_names(source)
        # The only allowed infrastructure imports are the two authoritative
        # port modules (storage/ports + messaging/ports), NOT repositories.
        forbidden_repo = "copilot.infrastructure.repositories"
        for name in names:
            assert not name.startswith(forbidden_repo), (
                f"ports.py must not import concrete repositories: {name}"
            )

    def test_ports_does_not_import_orm_models(self) -> None:
        source = PORTS_FILE.read_text(encoding="utf-8")
        names = self._imported_module_names(source)
        forbidden_models = "copilot.infrastructure.database.models"
        for name in names:
            assert not name.startswith(forbidden_models), (
                f"ports.py must not import ORM models: {name}"
            )

    def test_ports_allowed_infra_imports_only_port_modules(self) -> None:
        source = PORTS_FILE.read_text(encoding="utf-8")
        names = self._imported_module_names(source)
        infra_imports = {
            n for n in names if n.startswith("copilot.infrastructure")
        }
        assert infra_imports == {
            "copilot.infrastructure.messaging.ports",
            "copilot.infrastructure.storage.ports",
        }, f"unexpected infra imports in ports.py: {infra_imports}"


# ---------------------------------------------------------------------------
# DTO field contracts
# ---------------------------------------------------------------------------
class TestDTOContracts:
    def test_user_dto_is_frozen_with_contracted_fields(self) -> None:
        dto = UserDTO(
            id="u1",
            username="alice",
            email="alice@example.com",
            password_hash="hashed",
            status=1,
            department_id="dept-1",
        )
        assert dto.id == "u1"
        assert dto.department_id == "dept-1"
        assert dto.status == 1
        with pytest.raises(FrozenInstanceError):
            dto.id = "mutated"  # type: ignore[misc]

    def test_user_dto_department_id_optional(self) -> None:
        dto = UserDTO(
            id="u1",
            username="alice",
            email="alice@example.com",
            password_hash="hashed",
            status=1,
        )
        assert dto.department_id is None

    def test_chat_session_dto_is_frozen_with_contracted_fields(self) -> None:
        dto = ChatSessionDTO(id="s1", user_id="u1", title="t")
        assert dto.summary is None
        assert dto.created_at is None
        with pytest.raises(FrozenInstanceError):
            dto.id = "mutated"  # type: ignore[misc]

    def test_chat_message_dto_is_frozen_with_contracted_fields(self) -> None:
        dto = ChatMessageDTO(id="m1", session_id="s1", role="user", content="hi")
        assert dto.token_count == 0
        with pytest.raises(FrozenInstanceError):
            dto.id = "mutated"  # type: ignore[misc]

    def test_document_dto_is_frozen_with_contracted_fields(self) -> None:
        dto = DocumentDTO(
            id="d1",
            title="T",
            filename="f.pdf",
            object_key="k",
            file_size=10,
            file_type="pdf",
            document_hash="abc",
            upload_user_id="u1",
            status="UPLOADING",
        )
        assert dto.version == 1
        assert dto.retry_count is None
        with pytest.raises(FrozenInstanceError):
            dto.id = "mutated"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Existing Pydantic response models stay backward compatible
# ---------------------------------------------------------------------------
class TestExistingModelsUntouched:
    def test_auth_response_models_keep_field_shapes(self) -> None:
        from copilot.application.auth.dto import (
            TokenResponse,
            UserResponse,
        )

        tr = TokenResponse(access_token="a", refresh_token="r")
        assert tr.token_type == "bearer"
        assert tr.expires_in == 7200
        ur = UserResponse(id="1", username="x", email="x@x.com")
        assert ur.roles == []
        assert ur.department_id is None
        assert ur.status == 1

    def test_chat_response_models_keep_field_shapes(self) -> None:
        from copilot.application.chat.dto import (
            MessageResponse,
            SessionResponse,
        )

        sr = SessionResponse(id="s", title="t", summary="")
        assert sr.summary == ""
        mr = MessageResponse(
            id="m", session_id="s", role="user", content="hi", token_count=3
        )
        assert mr.created_at is None

    def test_document_response_models_keep_field_shapes(self) -> None:
        from copilot.application.document.dto import (
            ACLUpdateRequest,
            DocumentResponse,
            DocumentUploadResponse,
        )

        ur = DocumentUploadResponse(document_id="d1")
        assert ur.status == "UPLOADING"
        dr = DocumentResponse(
            id="d1",
            title="T",
            filename="f.pdf",
            file_size=10,
            file_type="pdf",
            status="UPLOADING",
        )
        assert dr.created_at is None
        acl = ACLUpdateRequest()
        assert acl.department_ids == []
        assert acl.role_ids == []


# ---------------------------------------------------------------------------
# Runtime-checkable conformance: fakes satisfy the protocols
# ---------------------------------------------------------------------------
class _FakeAuthRepo:
    async def get_user_by_username(self, username: str) -> UserDTO | None:
        return None

    async def get_user_by_email(self, email: str) -> UserDTO | None:
        return None

    async def get_user_by_id(self, user_id: str) -> UserDTO | None:
        return None

    async def create_user(self, user: UserDTO) -> UserDTO:
        return user

    async def update_password(
        self, user_id: str, *, password_hash: str
    ) -> UserDTO:
        raise NotImplementedError

    async def get_user_roles(self, user_id: str) -> list[str]:
        return []

    async def get_user_role_ids(self, user_id: str) -> list[str]:
        return []

    async def get_user_permissions(self, user_id: str) -> list[str]:
        return []

    async def get_user_department_id(self, user_id: str) -> str | None:
        return None

    async def list_users(self, offset: int = 0, limit: int = 20) -> list[UserDTO]:
        return []

    async def list_roles(self) -> list[RoleDTO]:
        return []

    async def list_permissions(self) -> list[PermissionDTO]:
        return []

    async def list_departments(self) -> list[DepartmentDTO]:
        return []

    async def update_user_access(
        self,
        user_id: str,
        *,
        role_ids: list[str],
        department_id: str | None,
        status: int,
    ) -> UserDTO:
        raise NotImplementedError

    async def update_role_permissions(
        self, role_id: str, permission_ids: list[str]
    ) -> RoleDTO:
        raise NotImplementedError


class _FakeChatRepo:
    async def create_session(self, chat_session: ChatSessionDTO) -> ChatSessionDTO:
        return chat_session

    async def get_session(self, session_id: str) -> ChatSessionDTO | None:
        return None

    async def list_sessions(
        self, user_id: str, offset: int = 0, limit: int = 20
    ) -> list[ChatSessionDTO]:
        return []

    async def count_sessions(self, user_id: str) -> int:
        return 0

    async def delete_session(self, session_id: str) -> None:
        return None

    async def add_message(self, message: ChatMessageDTO) -> ChatMessageDTO:
        return message

    async def get_messages(self, session_id: str, limit: int = 50) -> list[ChatMessageDTO]:
        return []

    async def get_message_by_id(self, message_id: str) -> ChatMessageDTO | None:
        return None

    async def get_preceding_user_message(
        self, session_id: str, message_id: str
    ) -> ChatMessageDTO | None:
        return None

    async def set_message_feedback(
        self, message_id: str, *, sentiment: str, reason: str | None
    ) -> tuple[ChatMessageDTO, bool]:
        raise NotImplementedError

    async def update_session_summary(self, session_id: str, summary: str) -> None:
        return None

    async def update_session_facts(self, session_id: str, facts: list[str]) -> None:
        return None

    async def update_session_strategy(self, session_id: str, strategy: str | None) -> None:
        return None


class _FakeDocRepo:
    async def create(self, doc: DocumentDTO) -> DocumentDTO:
        return doc

    async def get_by_id(self, doc_id: str) -> DocumentDTO | None:
        return None

    async def find_by_hash(self, user_id: str, document_hash: str) -> DocumentDTO | None:
        return None

    async def list_documents(self, offset: int = 0, limit: int = 20) -> list[DocumentDTO]:
        return []

    async def list_documents_by_ids(self, doc_ids: list[str]) -> list[DocumentDTO]:
        return []

    async def count_documents(self) -> int:
        return 0

    async def update_document(self, doc: DocumentDTO) -> DocumentDTO:
        return doc

    async def update_status(self, doc_id: str, status: str) -> None:
        return None

    async def update_status_transitioned(self, doc_id: str, target: object) -> None:
        return None

    async def delete(self, doc_id: str) -> None:
        return None

    async def update_acl(self, doc_id: str, acl_entries: list[object]) -> None:
        return None

    async def get_acl(self, doc_id: str) -> list[DocumentACLDTO]:
        return []


class _FakeDocQuery:
    async def get_accessible_doc_ids(
        self,
        department_id: str | None,
        role_ids: list[str],
        include_public: bool = True,
        *,
        tenant_id: str | None = None,
    ) -> list[str]:
        return []


class _FakeRevocation:
    async def is_token_revoked(self, jti: str) -> bool:
        return False

    async def revoke_token(self, jti: str, ttl: int) -> bool:
        return True


class _FakeClock:
    def now(self) -> datetime:
        return datetime(2026, 1, 1, tzinfo=UTC)

    def utc_timestamp(self) -> int:
        return 1_767_220_800


class _FakeIds:
    def new_id(self) -> str:
        return "fixed-id"


class _FakeRag:
    async def query(self, question: str, user_id: str, session_id: str) -> object:
        return object()

    def stream_query(self, question: str, user_id: str, session_id: str) -> AsyncIterator[object]:
        async def _gen() -> AsyncIterator[object]:
            if False:  # pragma: no cover
                yield object()
        return _gen()


class _FakeChatCache:
    async def get_history(self, session_id: str) -> list[dict[str, str]] | None:
        return None

    async def set_history(
        self, session_id: str, history: list[dict[str, str]], ttl: int = 3600
    ) -> None:
        return None

    async def get_summary(self, session_id: str) -> str | None:
        return None

    async def set_summary(self, session_id: str, summary: str, ttl: int = 3600) -> None:
        return None

    async def set_conversation_memory(
        self, session_id: str, memory: str, ttl: int = 3600
    ) -> None:
        return None

    async def get_conversation_memory(self, session_id: str) -> str | None:
        return None


class FakeUnitOfWork:
    """Minimal in-memory UOW for the protocol conformance check."""

    def __init__(self) -> None:
        self.auth_repo = _FakeAuthRepo()
        self.chat_repo = _FakeChatRepo()
        self.document_repo = _FakeDocRepo()
        self.outbox_repo = object()
        self.committed = False
        self.rolled_back = False

    @property
    def session(self) -> object:
        # The protocol exposes ``session`` so a router-side AuditLogService can
        # share the UoW's transaction. The in-memory fake has no real session;
        # return a sentinel so the attribute is present for conformance.
        return None

    async def __aenter__(self) -> FakeUnitOfWork:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None

    async def commit(self) -> None:
        self.committed = True

    async def rollback(self) -> None:
        self.rolled_back = True


class TestProtocolConformance:
    def test_fake_repos_satisfy_repository_ports(self) -> None:
        assert isinstance(_FakeAuthRepo(), AuthRepositoryPort)
        assert isinstance(_FakeChatRepo(), ChatRepositoryPort)
        assert isinstance(_FakeDocRepo(), DocumentRepositoryPort)
        assert isinstance(_FakeDocQuery(), DocumentQueryPort)

    def test_fake_gateways_satisfy_gateway_ports(self) -> None:
        assert isinstance(_FakeRevocation(), TokenRevocationPort)
        assert isinstance(_FakeClock(), ClockPort)
        assert isinstance(_FakeIds(), IDGeneratorPort)
        assert isinstance(_FakeRag(), RagEnginePort)
        assert isinstance(_FakeChatCache(), ChatCachePort)

    def test_fake_unit_of_work_satisfies_unit_of_work_protocol(self) -> None:
        fake = FakeUnitOfWork()
        assert isinstance(fake, UnitOfWork)

    async def test_fake_unit_of_work_context_manager_and_commit(self) -> None:
        fake = FakeUnitOfWork()
        async with fake as uow:
            assert uow is fake
            assert uow.auth_repo is fake.auth_repo
        await fake.commit()
        assert fake.committed is True
        await fake.rollback()
        assert fake.rolled_back is True
