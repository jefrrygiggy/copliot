from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, EmailStr


# ---------------------------------------------------------------------------
# Application boundary DTO (returned by AuthRepositoryPort, never ORM objects)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class UserDTO:
    """Frozen application-layer user transfer object.

    Returned at the repository boundary (the concrete SQLAlchemy
    AuthRepository maps ``UserModel`` -> ``UserDTO``). Services and the
    ``build_security_context`` use-case read identity through this DTO so the
    application layer never imports or touches ORM models.
    """

    id: str
    username: str
    email: str
    password_hash: str
    status: int
    department_id: str | None = None
    credential_version: int = 0


@dataclass(frozen=True)
class RoleDTO:
    id: str
    code: str
    name: str
    description: str | None = None
    permission_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class PermissionDTO:
    id: str
    code: str
    name: str


@dataclass(frozen=True)
class DepartmentDTO:
    id: str
    name: str
    description: str | None = None


class RegisterRequest(BaseModel):
    username: str
    email: EmailStr
    password: str


class LoginRequest(BaseModel):
    username: str
    password: str


class PasswordChangeRequest(BaseModel):
    current_password: str
    new_password: str
    confirm_password: str


class TokenResponse(BaseModel):
    access_token: str
    # The refresh token is delivered via an HttpOnly cookie (see the auth
    # router), never echoed in the response body. Kept optional so the same DTO
    # serves the cookie flow (None) and any non-browser client that still reads
    # the token from the body.
    refresh_token: str | None = None
    token_type: str = "bearer"
    expires_in: int = 7200


class RefreshRequest(BaseModel):
    refresh_token: str


class LogoutRequest(BaseModel):
    refresh_token: str | None = None


class UserResponse(BaseModel):
    id: str
    username: str
    email: str
    department_id: str | None = None
    status: int = 1
    roles: list[str] = []
    permissions: list[str] = []


class AdminUserResponse(UserResponse):
    role_ids: list[str] = []


class RoleResponse(BaseModel):
    id: str
    code: str
    name: str
    description: str | None = None
    permission_ids: list[str] = []


class PermissionResponse(BaseModel):
    id: str
    code: str
    name: str


class DepartmentResponse(BaseModel):
    id: str
    name: str
    description: str | None = None


class AccessCatalogResponse(BaseModel):
    roles: list[RoleResponse]
    permissions: list[PermissionResponse]
    departments: list[DepartmentResponse]


class UserAccessUpdateRequest(BaseModel):
    role_ids: list[str]
    department_id: str | None = None
    status: int = 1


class AdminCreateUserRequest(BaseModel):
    """Admin-only user creation payload (H7). Replaces open self-registration
    (ALLOW_SELF_REGISTER=false): user provisioning flows through an
    authenticated RBAC-protected endpoint instead of the public register route.
    """

    username: str
    email: EmailStr
    password: str
    role_ids: list[str] = []
    department_id: str | None = None
    status: int = 1


class RolePermissionsUpdateRequest(BaseModel):
    permission_ids: list[str]
