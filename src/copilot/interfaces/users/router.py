from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Response, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from copilot.application.audit.service import AuditLogService
from copilot.application.auth.dto import (
    AccessCatalogResponse,
    AdminCreateUserRequest,
    AdminUserResponse,
    DepartmentResponse,
    PasswordChangeRequest,
    PermissionResponse,
    RolePermissionsUpdateRequest,
    RoleResponse,
    UserAccessUpdateRequest,
    UserResponse,
)
from copilot.application.auth.service import AuthService
from copilot.application.ports import UnitOfWork
from copilot.dependencies import get_uow
from copilot.domain.auth.exceptions import (
    AccessControlError,
    AccessResourceNotFoundError,
    InvalidTokenError,
    PasswordChangeError,
    TokenExpiredError,
    UserAlreadyExistsError,
)
from copilot.domain.auth.value_objects import SecurityContext

security = HTTPBearer()
router = APIRouter(prefix="/users", tags=["User Management"])

# FastAPI dependency factory returning a coroutine that resolves the current
# authenticated user (or raises 401). Typed so mypy can track the dependency.
RoleChecker = Callable[..., Coroutine[Any, Any, str]]
PermissionChecker = Callable[..., Coroutine[Any, Any, SecurityContext]]


async def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials, Security(security)],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> str:
    """Resolve the bearer token to an authenticated user id.

    Returns the user id (not the ORM model) so router code stays free of
    ORM/DTO internals; the security context is built separately below.
    """
    service = AuthService(uow)
    try:
        user = await service.get_current_user(credentials.credentials)
    except (InvalidTokenError, TokenExpiredError) as e:
        raise HTTPException(status_code=401, detail=str(e)) from e
    return user.id


async def get_security_context(
    user_id: Annotated[str, Depends(get_current_user)],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> SecurityContext:
    """Build the immutable SecurityContext for the current request.

    This is the single boundary at which an authenticated user id is turned
    into the tenant/user/ACL snapshot that services and repositories consume.
    Downstream code must accept a SecurityContext rather than re-deriving
    identity or hard-coding principals. The service resolves identity, roles,
    permissions, and the accessible set through the injected ports.
    """
    service = AuthService(uow)
    return await service.build_security_context(user_id)


def require_role(*roles: str) -> RoleChecker:
    async def checker(
        user_id: Annotated[str, Depends(get_current_user)],
        uow: Annotated[UnitOfWork, Depends(get_uow)],
    ) -> str:
        service = AuthService(uow)
        user_roles = await service.repo.get_user_roles(user_id)
        # Case-insensitive match: callers may pass "ADMIN" or "admin"; the DB
        # stores codes as uppercased (e.g. "ADMIN"). Normalize both sides.
        required = {r.upper() for r in roles}
        granted = {r.upper() for r in user_roles}
        if not (required & granted):
            raise HTTPException(status_code=403, detail="Permission denied")
        return user_id

    return checker


def require_permission(*permissions: str) -> PermissionChecker:
    """Require at least one capability and return the resolved request context.

    Keeping this check at the HTTP boundary means hiding a frontend menu is
    never treated as authorization. ``SecurityContext`` also preserves the
    existing rule that administrators implicitly hold every capability.
    """

    async def checker(
        ctx: Annotated[SecurityContext, Depends(get_security_context)],
    ) -> SecurityContext:
        if not ctx.has_any_permission(*permissions):
            raise HTTPException(status_code=403, detail="Permission denied")
        return ctx

    return checker


@router.get("/me", response_model=UserResponse)
async def get_me(
    user_id: Annotated[str, Depends(get_current_user)],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> UserResponse:
    service = AuthService(uow)
    user = await service.repo.get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    roles = await service.repo.get_user_roles(user_id)
    permissions = await service.repo.get_user_permissions(user_id)
    return UserResponse(
        id=user.id,
        username=user.username,
        email=user.email,
        department_id=user.department_id,
        status=user.status,
        roles=roles,
        permissions=permissions,
    )


@router.put("/me/password", status_code=status.HTTP_204_NO_CONTENT)
async def change_my_password(
    req: PasswordChangeRequest,
    response: Response,
    user_id: Annotated[str, Depends(get_current_user)],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> None:
    """Change the caller's password and invalidate all previously issued JWTs."""
    service = AuthService(uow)
    try:
        await service.change_password(
            user_id=user_id,
            current_password=req.current_password,
            new_password=req.new_password,
            confirm_password=req.confirm_password,
        )
    except PasswordChangeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await AuditLogService(uow.session).record(
        "password_change", "user", user_id=user_id, resource_id=user_id
    )
    await uow.commit()
    from copilot.interfaces.auth.router import _clear_refresh_cookie

    _clear_refresh_cookie(response)


@router.get("/access/catalog", response_model=AccessCatalogResponse)
async def access_catalog(
    user_id: Annotated[str, Depends(require_role("ADMIN"))],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> AccessCatalogResponse:
    service = AuthService(uow)
    roles, permissions, departments = await service.get_access_catalog()
    return AccessCatalogResponse(
        roles=[
            RoleResponse(
                id=item.id,
                code=item.code,
                name=item.name,
                description=item.description,
                permission_ids=list(item.permission_ids),
            )
            for item in roles
        ],
        permissions=[
            PermissionResponse(id=item.id, code=item.code, name=item.name)
            for item in permissions
        ],
        departments=[
            DepartmentResponse(id=item.id, name=item.name, description=item.description)
            for item in departments
        ],
    )


@router.get("/", response_model=list[AdminUserResponse])
async def list_users(
    user_id: Annotated[str, Depends(require_role("ADMIN"))],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> list[AdminUserResponse]:
    service = AuthService(uow)
    users = await service.list_users_with_access()
    return [
        AdminUserResponse(
            id=u.id,
            username=u.username,
            email=u.email,
            department_id=u.department_id,
            status=u.status,
            roles=roles,
            role_ids=role_ids,
        )
        for u, roles, role_ids in users
    ]


@router.post("/", response_model=AdminUserResponse, status_code=201)
async def create_user(
    req: AdminCreateUserRequest,
    actor_id: Annotated[str, Depends(require_role("ADMIN"))],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> AdminUserResponse:
    """Admin-only user creation (H7). Replaces open self-registration when
    ALLOW_SELF_REGISTER is false: provisioning flows through this
    RBAC-protected endpoint so accounts are never created anonymously.
    """
    service = AuthService(uow)
    try:
        user = await service.create_user_by_admin(
            actor_id=actor_id,
            username=req.username,
            email=req.email,
            password=req.password,
            role_ids=req.role_ids,
            department_id=req.department_id,
            status=req.status,
        )
    except UserAlreadyExistsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PasswordChangeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except AccessResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except AccessControlError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    await AuditLogService(uow.session).record(
        "user_create", "user", user_id=actor_id, resource_id=user.id
    )
    await uow.commit()
    return AdminUserResponse(
        id=user.id,
        username=user.username,
        email=user.email,
        department_id=user.department_id,
        status=user.status,
        roles=await service.repo.get_user_roles(user.id),
        role_ids=await service.repo.get_user_role_ids(user.id),
    )


@router.put("/{target_user_id}/access", response_model=AdminUserResponse)
async def update_user_access(
    target_user_id: str,
    req: UserAccessUpdateRequest,
    actor_id: Annotated[str, Depends(require_role("ADMIN"))],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> AdminUserResponse:
    service = AuthService(uow)
    try:
        user = await service.update_user_access(
            actor_id=actor_id,
            target_user_id=target_user_id,
            role_ids=req.role_ids,
            department_id=req.department_id,
            status=req.status,
        )
    except AccessResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except AccessControlError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    await AuditLogService(uow.session).record(
        "access_change", "user", user_id=actor_id, resource_id=target_user_id
    )
    await uow.commit()
    return AdminUserResponse(
        id=user.id,
        username=user.username,
        email=user.email,
        department_id=user.department_id,
        status=user.status,
        roles=await service.repo.get_user_roles(user.id),
        role_ids=await service.repo.get_user_role_ids(user.id),
    )


@router.put("/roles/{role_id}/permissions", response_model=RoleResponse)
async def update_role_permissions(
    role_id: str,
    req: RolePermissionsUpdateRequest,
    actor_id: Annotated[str, Depends(require_role("ADMIN"))],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> RoleResponse:
    service = AuthService(uow)
    try:
        role = await service.update_role_permissions(
            role_id=role_id, permission_ids=req.permission_ids
        )
    except AccessResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    await AuditLogService(uow.session).record(
        "permission_change", "role", user_id=actor_id, resource_id=role_id
    )
    await uow.commit()
    return RoleResponse(
        id=role.id,
        code=role.code,
        name=role.name,
        description=role.description,
        permission_ids=list(role.permission_ids),
    )
