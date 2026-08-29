"""Application-layer Ports + UnitOfWork abstraction (clean architecture boundary).

This module is the SINGLE home for every protocol the application services
program against. It imports NOTHING from infrastructure (no ``sqlalchemy``,
no ``AsyncSession``, no ORM models) so the application layer stays pure and
unit-testable with in-memory fakes - exactly as required by AGENTS.md and
the clean-architecture rules in CLAUDE.md.

Dependency direction (enforced by tests in ``tests/unit/test_dependency_direction.py``,
owned by t6):

* ``copilot.domain``        -> depends on nothing in app/infra/interfaces
* ``copilot.application``   -> depends on domain + these ports, NEVER on
  concrete infrastructure repositories or SQLAlchemy sessions/models

The concrete adapters live elsewhere and *implement* these protocols:

* SQLAlchemy repos: ``copilot.infrastructure.repositories.{auth,chat,document}``
  (map ORM -> DTO at the boundary; services never see ORM objects).
* ``SqlAlchemyUnitOfWork``: ``copilot.infrastructure.database.unit_of_work``.
* Storage/Publish: re-exported below from the authoritative infrastructure
  port modules so application code imports every port from ONE place.

Design notes
------------
* ``typing.Protocol`` + ``@runtime_checkable`` is used so in-memory fakes
  satisfy ``isinstance`` checks in tests (see ``tests/unit/test_application_ports.py``).
* Port methods return application DTOs (``UserDTO``/``ChatSessionDTO``/
  ``ChatMessageDTO``/``DocumentDTO``) defined alongside their service modules,
  NEVER ORM models. The boundary ORM->DTO mapping happens inside the concrete
  repository adapter, not the service.
* ``DocumentQueryPort`` is split from ``DocumentRepositoryPort`` so read-only
  callers (``AuthService.build_security_context``, ACL services) depend on
  the narrow read interface instead of the write port.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import datetime
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

# Application DTOs returned at the repository boundary. Importing them here
# keeps the port signatures self-contained without pulling in ORM models.
from copilot.application.auth.dto import DepartmentDTO, PermissionDTO, RoleDTO, UserDTO
from copilot.application.chat.dto import ChatMessageDTO, ChatSessionDTO
from copilot.application.document.dto import DocumentACLDTO, DocumentDTO, DocumentVersionDTO
from copilot.application.system_settings.dto import SystemSettingDTO

# Re-export the authoritative storage/publish ports so application code imports
# every port from this single module. The method signatures are owned by the
# existing infrastructure port modules (storage/ports.py, messaging/ports.py);
# we must NOT redefine them here, otherwise a drift would let the application
# and infrastructure sides disagree.
from copilot.domain.document.events import DocumentEvent
from copilot.infrastructure.messaging.ports import PublishPort
from copilot.infrastructure.storage.ports import StoragePort

__all__ = [
    # Repositories
    "AuthRepositoryPort",
    "ChatRepositoryPort",
    "DocumentRepositoryPort",
    "DocumentQueryPort",
    "OutboxRepositoryPort",
    "SystemSettingsRepositoryPort",
    # Transaction boundary
    "UnitOfWork",
    # Gateway ports
    "TokenRevocationPort",
    "ClockPort",
    "IDGeneratorPort",
    "RagEnginePort",
    "ChatCachePort",
    "AuditRecorderPort",
    "KnowledgeGapRecorderPort",
    # Re-exported authoritative ports
    "StoragePort",
    "PublishPort",
]


# ---------------------------------------------------------------------------
# Repository ports
# ---------------------------------------------------------------------------
@runtime_checkable
class AuthRepositoryPort(Protocol):
    """Read/write boundary for users, roles, and permissions.

    All methods are ``async`` and return :class:`UserDTO` (or primitive
    collections) - never ORM ``UserModel`` objects. The concrete SQLAlchemy
    adapter (owned by t4) performs the ORM->DTO mapping.
    """

    async def get_user_by_username(self, username: str) -> UserDTO | None: ...

    async def get_user_by_email(self, email: str) -> UserDTO | None: ...

    async def get_user_by_id(self, user_id: str) -> UserDTO | None: ...

    async def create_user(self, user: UserDTO) -> UserDTO: ...

    async def update_password(
        self, user_id: str, *, password_hash: str
    ) -> UserDTO: ...

    async def get_user_roles(self, user_id: str) -> list[str]: ...

    async def get_user_role_ids(self, user_id: str) -> list[str]: ...

    async def get_user_permissions(self, user_id: str) -> list[str]: ...

    async def get_user_department_id(self, user_id: str) -> str | None: ...

    async def list_users(self, offset: int = 0, limit: int = 20) -> list[UserDTO]: ...

    async def list_roles(self) -> list[RoleDTO]: ...

    async def list_permissions(self) -> list[PermissionDTO]: ...

    async def list_departments(self) -> list[DepartmentDTO]: ...

    async def update_user_access(
        self,
        user_id: str,
        *,
        role_ids: list[str],
        department_id: str | None,
        status: int,
    ) -> UserDTO: ...

    async def update_role_permissions(
        self, role_id: str, permission_ids: list[str]
    ) -> RoleDTO: ...


@runtime_checkable
class ChatRepositoryPort(Protocol):
    """Read/write boundary for chat sessions and messages.

    Returns :class:`ChatSessionDTO` / :class:`ChatMessageDTO` at the boundary;
    the concrete adapter (owned by t3) maps ORM -> DTO.
    """

    async def create_session(self, chat_session: ChatSessionDTO) -> ChatSessionDTO: ...

    async def get_session(self, session_id: str) -> ChatSessionDTO | None: ...

    async def list_sessions(
        self, user_id: str, offset: int = 0, limit: int = 20
    ) -> list[ChatSessionDTO]: ...

    async def count_sessions(self, user_id: str) -> int: ...

    async def delete_session(self, session_id: str) -> None: ...

    async def add_message(self, message: ChatMessageDTO) -> ChatMessageDTO: ...

    async def get_messages(self, session_id: str, limit: int = 50) -> list[ChatMessageDTO]: ...

    async def get_message_by_id(self, message_id: str) -> ChatMessageDTO | None: ...

    async def get_preceding_user_message(
        self, session_id: str, message_id: str
    ) -> ChatMessageDTO | None: ...

    async def set_message_feedback(
        self, message_id: str, *, sentiment: str, reason: str | None
    ) -> tuple[ChatMessageDTO, bool]: ...

    async def update_session_summary(self, session_id: str, summary: str) -> None: ...

    async def update_session_facts(self, session_id: str, facts: list[str]) -> None: ...

    async def update_session_strategy(self, session_id: str, strategy: str | None) -> None: ...


@runtime_checkable
class DocumentRepositoryPort(Protocol):
    """Read/write boundary for documents and ACL.

    Returns :class:`DocumentDTO` at the boundary; the concrete adapter (owned
    by t2) maps ORM -> DTO.
    """

    async def create(self, doc: DocumentDTO) -> DocumentDTO: ...

    async def get_by_id(self, doc_id: str) -> DocumentDTO | None: ...

    async def find_by_hash(
        self, user_id: str, document_hash: str, *, tenant_id: str | None = None
    ) -> DocumentDTO | None: ...

    async def list_documents(
        self, offset: int = 0, limit: int = 20, *, tenant_id: str | None = None
    ) -> list[DocumentDTO]: ...

    async def list_documents_by_ids(
        self, doc_ids: list[str], *, tenant_id: str | None = None
    ) -> list[DocumentDTO]: ...

    async def count_documents(self) -> int: ...

    async def update_document(self, doc: DocumentDTO) -> DocumentDTO: ...

    # Keep newly added version methods type-visible without widening the
    # runtime-checkable legacy protocol. Existing lightweight test/application
    # fakes remain structurally compatible while concrete production adapters
    # expose the full versioned surface.
    if TYPE_CHECKING:
        async def ensure_version(self, version: DocumentVersionDTO) -> DocumentVersionDTO: ...

        async def get_version(self, document_id: str, version: int) -> DocumentVersionDTO | None: ...

        async def get_pending_version(self, document_id: str) -> DocumentVersionDTO | None: ...

        async def stage_content_update(
            self,
            document_id: str,
            expected_version: int,
            version: DocumentVersionDTO,
        ) -> DocumentDTO: ...

        async def set_version_status(
            self,
            document_id: str,
            version: int,
            status: str,
            error: str | None = None,
        ) -> None: ...

        async def is_version_processable(self, document_id: str, version: int) -> bool: ...

        async def activate_version(self, document_id: str, version: int) -> DocumentDTO: ...

        async def get_corpus_version(self, tenant_id: str) -> int: ...

    async def update_status(self, doc_id: str, status: str) -> None: ...

    async def update_status_transitioned(self, doc_id: str, target: Any) -> None: ...

    async def delete(self, doc_id: str) -> None: ...

    async def update_acl(self, doc_id: str, acl_entries: list[Any]) -> None: ...

    async def get_acl(self, doc_id: str) -> list[DocumentACLDTO]: ...


@runtime_checkable
class DocumentQueryPort(Protocol):
    """Read-only document ACL query used to build a SecurityContext.

    Split from :class:`DocumentRepositoryPort` so read-only callers
    (``AuthService.build_security_context`` and ACL services) depend only on
    the narrow read interface and never on the write port. The accessible-id
    set is captured once at the request boundary as the ACL fingerprint and
    never re-queried on a cache hit.
    """

    async def get_accessible_doc_ids(
        self,
        department_id: str | None,
        role_ids: list[str],
        include_public: bool = True,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
    ) -> list[str]: ...


@runtime_checkable
class SystemSettingsRepositoryPort(Protocol):
    """Persistence boundary for allowlisted, non-secret runtime settings."""

    async def list_settings(self) -> list[SystemSettingDTO]: ...

    async def get_setting(self, key: str) -> SystemSettingDTO | None: ...

    async def upsert_setting(
        self,
        *,
        key: str,
        value: Any,
        expected_version: int | None,
        updated_by: str,
    ) -> SystemSettingDTO: ...


# ---------------------------------------------------------------------------
# Transaction boundary
# ---------------------------------------------------------------------------
@runtime_checkable
class UnitOfWork(Protocol):
    """Owns the transaction lifecycle for a single request/use-case.

    Repositories are scoped to the unit of work: services read
    ``uow.auth_repo`` / ``uow.chat_repo`` / ``uow.document_repo`` and never
    touch a session directly. Routers MUST NOT call ``db.commit()`` or
    ``db.rollback()`` - the UOW commits once (or the service commits inside a
    UOW method for streaming).

    Used as an async context manager::

        async with uow:
            user = await uow.auth_repo.get_user_by_id(uid)
            ...
        # commit happens in __aexit__ unless an exception rolled back

    Concrete adapter: :class:`copilot.infrastructure.database.unit_of_work.SqlAlchemyUnitOfWork`.
    In-memory fakes for unit tests are owned by t5.
    """

    @property
    def auth_repo(self) -> AuthRepositoryPort: ...

    @property
    def chat_repo(self) -> ChatRepositoryPort: ...

    @property
    def document_repo(self) -> DocumentRepositoryPort: ...

    @property
    def outbox_repo(self) -> OutboxRepositoryPort: ...

    @property
    def session(self) -> Any:
        """The underlying DB session (infrastructure escape hatch).

        Application services MUST NOT use this; they program against the
        repository ports. It is exposed so the router can attach an
        :class:`~copilot.application.audit.service.AuditLogService` to the SAME
        transaction as the service's write (audit + write commit or roll back
        together). Typed as ``Any`` here so the application layer imports no
        SQLAlchemy; the concrete adapter returns a real
        :class:`~sqlalchemy.ext.asyncio.AsyncSession`.
        """
        ...

    async def __aenter__(self) -> UnitOfWork: ...

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None: ...

    async def commit(self) -> None: ...

    async def rollback(self) -> None: ...


# ---------------------------------------------------------------------------
# Gateway ports
# ---------------------------------------------------------------------------
@runtime_checkable
class TokenRevocationPort(Protocol):
    """Abstracts the revoked-token (JWT deny-list) store.

    Replaces direct ``redis_client`` imports in ``AuthService`` so the service
    is unit-testable without Redis. ``is_token_revoked`` is consulted on every
    access-token validation; ``revoke_token`` is called on logout/refresh.
    """

    async def is_token_revoked(self, jti: str) -> bool: ...

    async def revoke_token(self, jti: str, ttl: int) -> bool: ...


@runtime_checkable
class ClockPort(Protocol):
    """Injectable clock so token-expiry tests can freeze time.

    ``now()`` returns a tz-aware UTC datetime; ``utc_timestamp()`` returns the
    integer Unix seconds used in JWT ``exp``/``iat`` claims.
    """

    def now(self) -> datetime: ...

    def utc_timestamp(self) -> int: ...


@runtime_checkable
class IDGeneratorPort(Protocol):
    """Injectable ID generator (uuid4 by default) so tests are deterministic."""

    def new_id(self) -> str: ...


@runtime_checkable
class RagEnginePort(Protocol):
    """RAG gateway for :class:`~copilot.application.chat.service.ChatService`.

    Replaces the inline ``get_rag_engine()`` import so ChatService depends on
    a port and is unit-testable with a fake engine. The result/event types
    are owned by :mod:`copilot.rag.engines.base` (``RAGResult`` /
    ``RAGStreamEvent``); the port is structural so any object exposing
    ``query`` / ``stream_query`` with matching signatures satisfies it.
    """

    async def query(
        self,
        question: str,
        user_id: str,
        session_id: str,
        strategy_name: str | None = None,
        *,
        tenant_id: str = "default",
        acl_fingerprint: str = "default",
        corpus_version: str | None = None,
        latency_budget: str = "normal",
    ) -> Any:
        """Run the RAG pipeline and return a ``RAGResult``-shaped object."""

    def stream_query(
        self,
        question: str,
        user_id: str,
        session_id: str,
        strategy_name: str | None = None,
        *,
        tenant_id: str = "default",
        acl_fingerprint: str = "default",
        corpus_version: str | None = None,
        latency_budget: str = "normal",
    ) -> AsyncIterator[Any]:
        """Emit ``RAGStreamEvent``-shaped structured events while streaming."""


@runtime_checkable
class ChatCachePort(Protocol):
    """Session-history + summary cache gateway for ChatService.

    Replaces the inline ``redis_client`` import in
    :class:`~copilot.application.chat.service.ChatService`. All methods are
    ``async`` and MUST tolerate a cache miss (returning ``None``/empty) without
    raising - cache failures must never break a user request. A concrete Redis
    adapter (owned by t3) maps these onto ``redis_client.*``.
    """

    async def get_history(self, session_id: str) -> list[dict[str, str]] | None: ...

    async def set_history(
        self, session_id: str, history: list[dict[str, str]], ttl: int = 3600
    ) -> None: ...

    async def get_summary(self, session_id: str) -> str | None: ...

    async def set_summary(self, session_id: str, summary: str, ttl: int = 3600) -> None: ...

    async def set_conversation_memory(
        self, session_id: str, memory: str, ttl: int = 3600
    ) -> None: ...

    async def get_conversation_memory(self, session_id: str) -> str | None: ...


@runtime_checkable
class AuditRecorderPort(Protocol):
    """Append an audit record inside the caller-owned transaction."""

    async def record(
        self,
        action: str,
        resource_type: str,
        user_id: str | None = None,
        resource_id: str | None = None,
    ) -> Any: ...


@runtime_checkable
class KnowledgeGapRecorderPort(Protocol):
    """Record a knowledge gap without exposing its persistence model."""

    async def record_gap(
        self,
        question: str,
        gap_type: str,
        tenant_id: str | None = None,
        *,
        source_type: str = "system",
        source_id: str | None = None,
        idempotency_key: str | None = None,
        user_id: str | None = None,
        answer_snapshot: str | None = None,
        reason: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> Any: ...

    async def observe_question(
        self,
        question: str,
        *,
        tenant_id: str | None,
        failure_type: str | None = None,
    ) -> Any: ...


# ---------------------------------------------------------------------------
# Outbox port (transactional outbox for the parse -> embed -> index pipeline)
# ---------------------------------------------------------------------------
# The canonical envelope is domain-owned because it is a business event
# contract shared by application ports and infrastructure adapters.


@runtime_checkable
class OutboxRepositoryPort(Protocol):
    """Transaction-boundary port for the document outbox + event dedup.

    Implements the transactional-outbox pattern: a domain change (document
    create / re-upload / status transition) and its PENDING outbox row are
    written in ONE DB transaction. ``append`` is called inside the
    domain-change transaction (before ``uow.commit()``); it flushes, never
    commits. The outbox dispatcher (a separate worker) polls PENDING rows
    and publishes AFTER commit - so a publish failure can never leave the DB
    in a state a rollback cannot undo.

    The concrete adapter is
    :class:`copilot.infrastructure.repositories.outbox.OutboxRepository`
    (owned by the outbox subtask). The dispatcher
    (:class:`copilot.infrastructure.messaging.outbox_dispatcher.OutboxDispatcher`,
    owned by the worker subtask) depends on this port + ``PublishPort``.

    Consumer-side dedup contract: a consumer MUST call
    :meth:`record_processed_event` inside the SAME consumer DB transaction
    that writes chunks/vectors/status, and MUST call :meth:`is_stale_event`
    BEFORE doing work to reject a redelivery carrying an obsolete
    ``document_version``. Duplicate ``event_id``\\ s are silently acked
    (idempotent no-op); stale versions are rejected (acked + warned, no state
    mutation).
    """

    async def append(self, event: DocumentEvent) -> None:
        """Write a PENDING outbox row inside the current transaction.

        Called inside the domain-change transaction before ``uow.commit()``;
        flushes, never commits. The row and the document change commit (or
        roll back) together.
        """
        ...

    async def claim_pending(self, limit: int) -> list[Any]:
        """Claim up to ``limit`` PENDING rows for dispatch.

        ``SELECT ... FOR UPDATE SKIP LOCKED`` on MySQL; best-effort on
        SQLite tests. Returns claimed rows advanced to DISPATCHED.
        """
        ...

    async def mark_dispatched(self, event_id: str) -> None:
        """Confirm a published event on broker-ack (attempts++)."""
        ...

    async def mark_failed(self, event_id: str) -> None:
        """Mark an event FAILED (terminal) after exhausting dispatch retries."""
        ...

    async def record_processed_event(
        self, event_id: str, document_id: str, event_type: str
    ) -> bool:
        """Record a processed event; idempotent dedup insert.

        Returns ``True`` if newly recorded, ``False`` if duplicate. MUST be
        called inside the SAME consumer DB transaction that writes the
        event's effect (chunks/vectors/status).
        """
        ...

    async def is_stale_event(self, document_id: str, event_version: int) -> bool:
        """Return True iff the document's current version > ``event_version``.

        A stale event is acked + warned WITHOUT mutating state.
        """
        ...
