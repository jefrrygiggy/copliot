from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from jose import JWTError, jwt  # type: ignore[import-untyped]

from copilot.application.auth.dto import DepartmentDTO, PermissionDTO, RoleDTO, UserDTO
from copilot.application.ports import (
    AuthRepositoryPort,
    ClockPort,
    DocumentQueryPort,
    IDGeneratorPort,
    TokenRevocationPort,
    UnitOfWork,
)
from copilot.config import settings
from copilot.domain.auth.exceptions import (
    AccessControlError,
    AccessResourceNotFoundError,
    InvalidCredentialsError,
    InvalidTokenError,
    PasswordChangeError,
    TokenExpiredError,
    UserAlreadyExistsError,
)
from copilot.domain.auth.value_objects import SecurityContext

logger = logging.getLogger(__name__)

# User status codes. ``ACTIVE`` users may authenticate; anything else
# (disabled / soft-deleted) must be rejected at every auth boundary.
USER_STATUS_ACTIVE = 1

# Admin role codes - any of these grants full administrative authority.
_ADMIN_CODES = {"admin", "super_admin", "administrator"}


def _is_admin_role_codes(role_codes: list[str]) -> bool:
    return any(code.lower() in _ADMIN_CODES for code in role_codes)


def _coerce_identity(value: object) -> str:
    """Coerce any identity-bearing value to a plain ``str``.

    The identity contract requires ``SecurityContext.user_id`` and every JWT
    ``sub`` claim to be a JSON-serializable ``str`` - never a ``uuid.UUID`` or
    an ORM model. Callers (and tests) sometimes hand in a ``UserModel`` /
    ``UserDTO`` (carrying ``.id``) or a bare ``uuid.UUID``; this helper
    normalizes all of those to ``str`` at the boundary so the token encoder
    and the SecurityContext never receive a non-str identity. It does NOT
    import ORM models: it uses duck-typed ``.id`` access guarded by
    ``getattr`` so a plain ``str`` / ``UUID`` passes through unchanged.
    """
    if isinstance(value, str):
        return value
    inner = getattr(value, "id", None)
    if inner is not None:
        return str(inner)
    return str(value)


def _hash_password(password: str) -> str:
    """Hash a password using bcrypt."""
    import bcrypt

    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def _verify_password(password: str, password_hash: str) -> bool:
    """Verify a password against a bcrypt hash."""
    import bcrypt

    return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))


def _is_user_active(user: UserDTO) -> bool:
    """A user is authenticatable only when their status is ACTIVE.

    Any other status (disabled, soft-deleted, suspended) must be rejected at
    login, refresh, and access-token validation.
    """
    return bool(user.status) and user.status == USER_STATUS_ACTIVE


def _validate_new_password(password: str) -> None:
    """Apply the password policy without logging or persisting plaintext."""
    if not 10 <= len(password) <= 128:
        raise PasswordChangeError("Password must contain 10 to 128 characters")
    required = (
        any(char.islower() for char in password),
        any(char.isupper() for char in password),
        any(char.isdigit() for char in password),
        any(not char.isalnum() for char in password),
    )
    if not all(required):
        raise PasswordChangeError(
            "Password must include uppercase, lowercase, number, and special character"
        )


class AuthService:
    """Application service owning authentication and authorization use cases.

    Depends ONLY on application ports (``UnitOfWork`` plus the injectable
    ``ClockPort`` / ``IDGeneratorPort`` / ``TokenRevocationPort``). It never
    imports SQLAlchemy, ORM models, concrete repositories, or the Redis client
    directly - all persistence and revocation go through the injected ports so
    the service is unit-testable with pure in-memory fakes.
    """

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        clock: ClockPort | None = None,
        ids: IDGeneratorPort | None = None,
        revocation: TokenRevocationPort | None = None,
    ) -> None:
        self._uow = uow
        self._clock = clock
        self._ids = ids
        self._revocation = revocation

    # ----- port accessors (lazy) -----------------------------------------

    @property
    def repo(self) -> AuthRepositoryPort:
        """The auth repository exposed by the unit of work.

        Kept as a ``repo`` attribute for backwards-compatible callers/tests
        that read ``service.repo``; resolves through the UOW so no
        ``AsyncSession`` is ever held on this service.
        """
        return self._uow.auth_repo

    def _get_revocation(self) -> TokenRevocationPort:
        """Return the injected revocation port, lazily building a default adapter.

        The default adapter wraps the production ``redis_client`` and is only
        constructed when revocation is actually needed (login/refresh/
        get_current_user/logout). Tests inject a fake ``TokenRevocationPort``
        so the service never touches Redis. The deferred import is isolated
        here (not in ``_is_revoked`` / ``_revoke``) so those methods call the
        port and the service module has no top-level Redis dependency.
        """
        if self._revocation is not None:
            return self._revocation

        class _RedisRevocationAdapter:
            """Adapt the existing ``redis_client`` to ``TokenRevocationPort``.

            Fail-closed on reads (a store outage must never resurrect a
            revoked token) and best-effort on writes (returns False when the
            write cannot be confirmed).
            """

            async def is_token_revoked(self, jti: str) -> bool:
                from copilot.infrastructure.redis.client import redis_client

                # ``redis_client.is_token_revoked`` fails open on its own
                # internal errors; for an *authentication* boundary we must
                # fail closed, so treat any error as revoked.
                try:
                    return await redis_client.is_token_revoked(jti)
                except Exception:
                    return True

            async def revoke_token(self, jti: str, ttl: int) -> bool:
                from copilot.infrastructure.redis.client import redis_client

                try:
                    await redis_client.revoke_token(jti, ttl)
                    return True
                except Exception:
                    return False

        self._revocation = _RedisRevocationAdapter()
        return self._revocation

    # ----- use cases -----------------------------------------------------

    async def register(self, username: str, email: str, password: str) -> UserDTO:
        if await self._uow.auth_repo.get_user_by_username(username):
            raise UserAlreadyExistsError("Username already exists")
        if await self._uow.auth_repo.get_user_by_email(email):
            raise UserAlreadyExistsError("Email already exists")

        user = UserDTO(
            id=self._new_id(),
            username=username,
            email=email,
            password_hash=_hash_password(password),
            status=USER_STATUS_ACTIVE,
            department_id=None,
        )
        return await self._uow.auth_repo.create_user(user)

    async def create_user_by_admin(
        self,
        *,
        actor_id: str,
        username: str,
        email: str,
        password: str,
        role_ids: list[str],
        department_id: str | None,
        status: int,
    ) -> UserDTO:
        """Admin-only user creation (H7). Replaces open self-registration: the
        actor must be an authenticated ADMIN (enforced at the router via
        require_role). The account is created, then roles/department/status are
        assigned through the same validated path as ``update_user_access`` so
        role/department existence is checked and the self-lockout guard still
        applies (it never triggers here since the new user != the actor).
        """
        _validate_new_password(password)
        if await self._uow.auth_repo.get_user_by_username(username):
            raise UserAlreadyExistsError("Username already exists")
        if await self._uow.auth_repo.get_user_by_email(email):
            raise UserAlreadyExistsError("Email already exists")

        placeholder = UserDTO(
            id=self._new_id(),
            username=username,
            email=email,
            password_hash=_hash_password(password),
            status=USER_STATUS_ACTIVE,
            department_id=None,
        )
        created = await self._uow.auth_repo.create_user(placeholder)
        # update_user_access validates role/department existence and the status
        # code, then applies the final roles/department/status atomically
        # within the same unit of work (committed by the router after audit).
        return await self.update_user_access(
            actor_id=actor_id,
            target_user_id=created.id,
            role_ids=role_ids,
            department_id=department_id,
            status=status,
        )

    async def login(self, username: str, password: str) -> dict[str, Any]:
        user = await self._uow.auth_repo.get_user_by_username(username)
        # Use the same generic message for "no such user" and "wrong password"
        # so a probe cannot enumerate valid usernames via differing errors.
        if not user or not _verify_password(password, user.password_hash):
            raise InvalidCredentialsError("Invalid username or password")
        # A disabled / soft-deleted account must not be able to log in, even
        # with the correct password.
        if not _is_user_active(user):
            raise InvalidCredentialsError("Invalid username or password")

        roles = await self._uow.auth_repo.get_user_roles(user.id)
        # Boundary coercion (req 1 / identity contract): ``UserModel.id`` is a
        # ``uuid.UUID`` (UUIDMixin) and JWT ``sub`` claims must be plain JSON
        # serializable ``str``. Coerce here at the boundary so callers never
        # have to remember to str() the id before it reaches the token encoder
        # or SecurityContext.
        tokens = self._create_tokens(
            str(user.id), roles, int(getattr(user, "credential_version", 0) or 0)
        )
        tokens["user_id"] = str(user.id)
        return tokens

    async def refresh(self, refresh_token: str) -> dict[str, Any]:
        try:
            payload = jwt.decode(
                refresh_token, settings.JWT_SECRET_KEY, algorithms=[settings.JWT_ALGORITHM]
            )
            if payload.get("type") != "refresh":
                raise InvalidTokenError("Invalid token type")
            jti = payload.get("jti", "")
            user_id: str = payload.get("sub", "")
            if await self._is_revoked(jti):
                # Reuse detection: this refresh token's jti was already revoked
                # on a prior successful refresh (rotation revokes the presented
                # token before issuing a new one). A legitimate client switches
                # to the new refresh token returned by that rotation, so the old
                # one reappearing means the refresh chain was intercepted or
                # replayed - record a security alert and refuse the refresh so a
                # stolen-then-rotated token cannot be replayed past rotation.
                logger.warning(
                    "Refresh token reuse detected (jti already revoked)",
                    extra={"user_id": user_id, "jti": jti},
                )
                raise InvalidTokenError("Token has been revoked")
            # Rotate: revoke the presented refresh token so it is single-use.
            # Each refresh issues a fresh jti; the predecessor must be unusable
            # afterwards or a stolen refresh stays live for its full lifetime.
            # Fail-closed if the revocation store is unavailable: a refresh that
            # cannot invalidate its predecessor must not succeed, otherwise the
            # rotation guarantee is broken and a leaked token survives.
            exp = payload.get("exp")
            now_ts = self._now().timestamp()
            ttl = max(0, int(exp) - int(now_ts)) if exp else 0
            if ttl > 0 and not await self._revoke(jti, ttl):
                logger.error(
                    "Refresh rotation refused: revocation store unavailable",
                    extra={"user_id": user_id, "jti": jti},
                )
                raise InvalidTokenError("Unable to rotate refresh token")
        except JWTError:
            raise InvalidTokenError("Invalid or expired token") from None

        # A refresh does not log the user in if their account is no longer
        # active. This is the refresh-only path, so an access token is never
        # minted for a disabled account.
        user = await self._uow.auth_repo.get_user_by_id(user_id)
        if not user or not _is_user_active(user):
            raise InvalidTokenError("User not found or disabled")
        token_version = int(payload.get("credential_version", 0) or 0)
        if token_version != int(getattr(user, "credential_version", 0) or 0):
            raise InvalidTokenError("Credentials have changed")

        roles = await self._uow.auth_repo.get_user_roles(user_id)
        # ``user_id`` is decoded from the JWT ``sub`` claim (already a str), but
        # the boundary coercion guarantees str even if a caller handed in a
        # UUID-bearing value before token creation.
        return self._create_tokens(
            str(user_id), roles, int(getattr(user, "credential_version", 0) or 0)
        )

    async def get_current_user(self, token: str) -> UserDTO:
        """Resolve an access token to its user.

        Security invariants enforced here (requirement 7):
          * only ``type=access`` tokens authenticate API calls - a refresh
            token presented as a bearer is rejected with ``InvalidTokenError``;
          * revoked tokens (jti on the blacklist) are rejected;
          * disabled / soft-deleted users (status != ACTIVE) are rejected.
        """
        try:
            payload = jwt.decode(
                token, settings.JWT_SECRET_KEY, algorithms=[settings.JWT_ALGORITHM]
            )
        except JWTError:
            # Expired signature lands here too; surface a generic expiry error
            # so the boundary returns 401 rather than 500.
            raise TokenExpiredError("Token has expired or is invalid") from None

        if payload.get("type") != "access":
            # A refresh token (or any non-access type) used as a bearer must
            # never authenticate. Return the same error as an invalid token.
            raise InvalidTokenError("Invalid token type")

        user_id: str | None = payload.get("sub")
        if not user_id:
            raise InvalidTokenError("Invalid token")

        if await self._is_revoked(payload.get("jti", "")):
            raise InvalidTokenError("Token has been revoked")

        user = await self._uow.auth_repo.get_user_by_id(user_id)
        if not user:
            raise InvalidTokenError("User not found")
        if not _is_user_active(user):
            # Disabled/deleted accounts keep their tokens unusable.
            raise InvalidTokenError("User is not active")
        token_version = int(payload.get("credential_version", 0) or 0)
        if token_version != int(getattr(user, "credential_version", 0) or 0):
            raise InvalidTokenError("Credentials have changed")
        return user

    async def change_password(
        self,
        *,
        user_id: str,
        current_password: str,
        new_password: str,
        confirm_password: str,
    ) -> UserDTO:
        """Change a password and invalidate all previously issued JWTs."""
        user = await self.repo.get_user_by_id(user_id)
        if user is None or not _verify_password(current_password, user.password_hash):
            raise PasswordChangeError("Current password is incorrect")
        if new_password != confirm_password:
            raise PasswordChangeError("New password confirmation does not match")
        if _verify_password(new_password, user.password_hash):
            raise PasswordChangeError("New password must be different from current password")
        _validate_new_password(new_password)
        return await self.repo.update_password(
            user_id, password_hash=_hash_password(new_password)
        )

    async def build_security_context(self, user_id: str) -> SecurityContext:
        """Build an immutable SecurityContext from an authenticated user id.

        Resolves identity, roles, permissions, department, and the accessible
        document ACL snapshot entirely through the injected ports
        (``AuthRepositoryPort`` + ``DocumentQueryPort``) so no infrastructure
        import (``DocumentRepository`` / ``AsyncSession``) leaks into the
        service. Downstream services never re-derive identity or hard-code
        principals.

        Boundary coercion (req 1): ``user_id`` is coerced to ``str`` before any
        use so a caller that hands in a ``uuid.UUID`` (or a ``UserModel``) can
        never leak a non-str identity into the SecurityContext, the ACL
        fingerprint, or a downstream repository lookup keyed by user id.
        """
        user_id = _coerce_identity(user_id)
        roles = await self._uow.auth_repo.get_user_roles(user_id)
        role_ids = await self._uow.auth_repo.get_user_role_ids(user_id)
        permissions = await self._uow.auth_repo.get_user_permissions(user_id)
        department_id = await self._uow.auth_repo.get_user_department_id(user_id)
        is_admin = _is_admin_role_codes(roles)

        accessible: tuple[str, ...] = ()
        tenant_id = getattr(settings, "DEFAULT_TENANT_ID", "default")
        if not is_admin:
            doc_query = self._document_query()
            try:
                accessible_doc_ids = await doc_query.get_accessible_doc_ids(
                    department_id=department_id,
                    role_ids=role_ids,
                    include_public=True,
                    tenant_id=tenant_id,
                    user_id=user_id,
                )
            except TypeError:
                # Compatibility with older structural adapters during rolling
                # deployment. The canonical SQLAlchemy adapter accepts user_id.
                accessible_doc_ids = await doc_query.get_accessible_doc_ids(
                    department_id=department_id,
                    role_ids=role_ids,
                    include_public=True,
                    tenant_id=tenant_id,
                )
            accessible = tuple(accessible_doc_ids)

        return SecurityContext(
            user_id=user_id,
            tenant_id=tenant_id,
            department_id=department_id,
            roles=tuple(roles),
            permissions=tuple(permissions),
            accessible_document_ids=accessible,
            is_admin=is_admin,
        )

    async def get_access_catalog(
        self,
    ) -> tuple[list[RoleDTO], list[PermissionDTO], list[DepartmentDTO]]:
        """Return the administrator's assignable RBAC and department catalog."""
        roles = await self.repo.list_roles()
        permissions = await self.repo.list_permissions()
        departments = await self.repo.list_departments()
        return roles, permissions, departments

    async def list_users_with_access(
        self, offset: int = 0, limit: int = 100
    ) -> list[tuple[UserDTO, list[str], list[str]]]:
        """Return users together with role codes and stable role IDs."""
        users = await self.repo.list_users(offset=offset, limit=limit)
        result: list[tuple[UserDTO, list[str], list[str]]] = []
        for user in users:
            result.append(
                (
                    user,
                    await self.repo.get_user_roles(user.id),
                    await self.repo.get_user_role_ids(user.id),
                )
            )
        return result

    async def update_user_access(
        self,
        *,
        actor_id: str,
        target_user_id: str,
        role_ids: list[str],
        department_id: str | None,
        status: int,
    ) -> UserDTO:
        """Assign roles/department/status while preventing administrator self-lockout."""
        target = await self.repo.get_user_by_id(target_user_id)
        if target is None:
            raise AccessResourceNotFoundError("User not found")
        if status not in (0, USER_STATUS_ACTIVE):
            raise AccessControlError("User status must be 0 or 1")

        roles, _permissions, departments = await self.get_access_catalog()
        role_map = {role.id: role for role in roles}
        unknown_roles = sorted(set(role_ids) - set(role_map))
        if unknown_roles:
            raise AccessResourceNotFoundError("One or more roles do not exist")
        if department_id is not None and department_id not in {item.id for item in departments}:
            raise AccessResourceNotFoundError("Department not found")

        if actor_id == target_user_id:
            requested_codes = {role_map[item].code.upper() for item in role_ids}
            if status != USER_STATUS_ACTIVE or "ADMIN" not in requested_codes:
                raise AccessControlError("Administrators cannot disable themselves or remove their own ADMIN role")

        return await self.repo.update_user_access(
            target_user_id,
            role_ids=list(dict.fromkeys(role_ids)),
            department_id=department_id,
            status=status,
        )

    async def update_role_permissions(
        self, *, role_id: str, permission_ids: list[str]
    ) -> RoleDTO:
        """Replace a role's permission set after validating every permission ID."""
        roles, permissions, _departments = await self.get_access_catalog()
        if role_id not in {role.id for role in roles}:
            raise AccessResourceNotFoundError("Role not found")
        known_permissions = {permission.id for permission in permissions}
        if set(permission_ids) - known_permissions:
            raise AccessResourceNotFoundError("One or more permissions do not exist")
        return await self.repo.update_role_permissions(
            role_id, list(dict.fromkeys(permission_ids))
        )

    def _document_query(self) -> DocumentQueryPort:
        """Return a read-only document query view from the unit of work.

        Prefers a dedicated ``document_query`` port on the UOW (read-only);
        falls back to the full ``document_repo`` when the UOW only exposes the
        write port. The concrete ``DocumentRepository`` implements
        ``get_accessible_doc_ids`` (it is the original source of the ACL query
        that ``DocumentQueryPort`` was split out from), so the write repo also
        satisfies the read-only port at runtime.
        """
        from typing import cast

        doc_query = getattr(self._uow, "document_query", None)
        if doc_query is not None:
            return cast(DocumentQueryPort, doc_query)
        return cast(DocumentQueryPort, self._uow.document_repo)

    async def logout(
        self, access_token: str | None, refresh_token: str | None = None
    ) -> tuple[str | None, list[str]]:
        """Revoke the supplied tokens by adding their jti to the blacklist.

        Tokens that are already expired or malformed are silently skipped -
        they are already unusable. The blacklist entry TTL matches each
        token's remaining lifetime so the set self-prunes.

        Revocation is best-effort against the revocation port: if the store is
        unavailable a token *cannot* be revoked and logout does not silently
        succeed for that token. The returned tuple is ``(user_id,
        unrevoked_jtis)`` where ``unrevoked_jtis`` lists any jtis that could
        not be written to the blacklist (so callers can audit / surface that
        the token is still live). The endpoint still returns 200 because the
        caller wanted to log out; the unrevoked list makes the failure
        explicit rather than hidden behind a bare ``except: pass``.
        """
        user_id: str | None = None
        unrevoked: list[str] = []
        for token in (access_token, refresh_token):
            if not token:
                continue
            try:
                payload = jwt.decode(
                    token,
                    settings.JWT_SECRET_KEY,
                    algorithms=[settings.JWT_ALGORITHM],
                    options={"verify_exp": False},  # allow revoking already-expired tokens
                )
            except JWTError:
                continue
            jti = payload.get("jti")
            if not jti:
                continue
            if payload.get("sub") and not user_id:
                user_id = payload.get("sub")
            exp = payload.get("exp")
            now_ts = self._now().timestamp()
            ttl = max(0, int(exp) - int(now_ts)) if exp else 0
            if ttl > 0 and not await self._revoke(jti, ttl):
                unrevoked.append(jti)
        return user_id, unrevoked

    async def _is_revoked(self, jti: str) -> bool:
        """Check the token blacklist via the revocation port.

        Fails *closed* (returns True) if the revocation store is unreachable:
        when revocation cannot be verified, the safe default is to treat the
        token as revoked so a store outage cannot resurrect an
        already-logged-out token. This trades a possible availability impact
        during an outage for the security property that a revoked token is
        never re-accepted.
        """
        if not jti:
            return False
        try:
            return await self._get_revocation().is_token_revoked(jti)
        except Exception:
            return True

    async def _revoke(self, jti: str, ttl: int) -> bool:
        """Persist a revocation record. Returns False if the write could not
        be confirmed (store unavailable / write error) so callers can report
        that the token remains live."""
        try:
            return await self._get_revocation().revoke_token(jti, ttl)
        except Exception:
            return False

    # ----- injectable time / id helpers ---------------------------------

    def _now(self) -> datetime:
        clock = self._clock
        if clock is not None:
            return clock.now()
        return datetime.now(UTC)

    def _new_id(self) -> str:
        ids = self._ids
        if ids is not None:
            return ids.new_id()
        from uuid import uuid4

        return str(uuid4())

    def _create_tokens(
        self, user_id: str, roles: list[str], credential_version: int = 0
    ) -> dict[str, Any]:
        from datetime import timedelta

        # Boundary coercion (req 1): the JWT ``sub`` / ``tenant_id`` claims must
        # be JSON-serializable ``str``. A ``uuid.UUID`` (or anything carrying
        # ``.id``) handed in by a caller is normalized here so ``jwt.encode``
        # never fails with "UUID is not JSON serializable".
        user_id = _coerce_identity(user_id)

        now = self._now()
        access_expire = now + timedelta(minutes=settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES)
        refresh_expire = now + timedelta(days=settings.JWT_REFRESH_TOKEN_EXPIRE_DAYS)

        access_payload = {
            "sub": user_id,
            "tenant_id": getattr(settings, "DEFAULT_TENANT_ID", "default"),
            "roles": roles,
            "exp": access_expire,
            "type": "access",
            "jti": self._new_id(),
            "credential_version": int(credential_version),
        }
        refresh_payload = {
            "sub": user_id,
            "exp": refresh_expire,
            "type": "refresh",
            "jti": self._new_id(),
            "credential_version": int(credential_version),
        }

        return {
            "access_token": jwt.encode(
                access_payload, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM
            ),
            "refresh_token": jwt.encode(
                refresh_payload, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM
            ),
            "token_type": "bearer",
            "expires_in": settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        }
