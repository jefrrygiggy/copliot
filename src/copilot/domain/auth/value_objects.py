from dataclasses import dataclass, field


def _coerce_str(value: object) -> str:
    """Normalize an identity/tenant value to ``str`` (defense-in-depth).

    SecurityContext is constructed from several call sites; this coerces
    ``user_id`` / ``tenant_id`` / ``department_id`` so a stray ``uuid.UUID``
    (or an object carrying ``.id``, e.g. an ORM model slipping past a caller)
    can never become a non-str field of the frozen context. It never imports
    ORM models: duck-typed ``.id`` access guarded by ``getattr`` lets a plain
    ``str`` / ``UUID`` pass through unchanged.
    """
    if isinstance(value, str):
        return value
    if value is None:
        return ""  # type: ignore[return-value]
    inner = getattr(value, "id", None)
    if inner is not None:
        return str(inner)
    return str(value)


@dataclass(frozen=True)
class Token:
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int = 7200


@dataclass(frozen=True)
class Credential:
    username: str
    password: str


@dataclass(frozen=True)
class SecurityContext:
    """Immutable identity + authorization context for a single request.

    Carried from FastAPI auth dependencies through application services and
    repositories so that no layer has to invent or hard-code an identity.
    All fields are read-only: a request's principal cannot be mutated
    mid-flight by a downstream component.

    ``tenant_id`` scopes every multi-tenant resource lookup. When the
    deployment is single-tenant the default ``"default"`` tenant is used.
    ``accessible_document_ids`` is an ACL fingerprint snapshot captured at
    the boundary; a cache key derived from it invalidates automatically when
    the user's ACL changes.
    """

    user_id: str
    tenant_id: str = "default"
    department_id: str | None = None
    roles: tuple[str, ...] = field(default_factory=tuple)
    permissions: tuple[str, ...] = field(default_factory=tuple)
    accessible_document_ids: tuple[str, ...] = field(default_factory=tuple)
    is_admin: bool = False

    def __post_init__(self) -> None:
        # Defense-in-depth identity coercion (req 1): guarantee the str-typed
        # identity fields are actually ``str`` even if a caller slips a
        # ``uuid.UUID`` or an ORM model past the application-layer coercion.
        # ``frozen=True`` blocks normal attribute assignment, so use
        # ``object.__setattr__`` to normalize during construction. The
        # ``department_id`` sentinel ``None`` is preserved (a real nullable
        # field) while any non-None value is stringified.
        object.__setattr__(self, "user_id", _coerce_str(self.user_id))
        object.__setattr__(self, "tenant_id", _coerce_str(self.tenant_id))
        if self.department_id is not None:
            object.__setattr__(self, "department_id", _coerce_str(self.department_id))
        # Defensive: roles / permissions / accessible ids must stay tuples so
        # the frozen context remains hashable-by-construction and order-stable
        # for ``acl_fingerprint``.
        if not isinstance(self.roles, tuple):
            object.__setattr__(self, "roles", tuple(self.roles))
        if not isinstance(self.permissions, tuple):
            object.__setattr__(self, "permissions", tuple(self.permissions))
        if not isinstance(self.accessible_document_ids, tuple):
            object.__setattr__(
                self, "accessible_document_ids", tuple(self.accessible_document_ids)
            )

    def has_role(self, role: str) -> bool:
        """Case-insensitive role membership check."""
        target = role.upper()
        return any(r.upper() == target for r in self.roles)

    def has_any_role(self, *roles: str) -> bool:
        return any(self.has_role(r) for r in roles)

    def has_permission(self, permission: str) -> bool:
        """Exact permission-code match (admins implicitly hold all permissions)."""
        if self.is_admin:
            return True
        return permission in self.permissions

    def has_any_permission(self, *permissions: str) -> bool:
        if self.is_admin:
            return True
        return any(p in self.permissions for p in permissions)

    def acl_fingerprint(self) -> str:
        """A stable, order-independent digest of the principal's ACL scope.

        Two principals with identical document access produce the same
        fingerprint; any change to the accessible set changes it. Used as a
        component of the RAG cache key so a cache entry written under one
        ACL can never be served to a different ACL.
        """
        import hashlib

        payload = "|".join(
            [
                self.tenant_id,
                self.user_id,
                ",".join(sorted(self.accessible_document_ids)),
                ",".join(sorted(self.roles)),
                "1" if self.is_admin else "0",
            ]
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def can_observe(self) -> bool:
        """Whether this principal may read other users' traces/stats."""
        return self.is_admin or self.has_any_permission(
            "observability:read", "trace:read", "admin:read"
        )
