from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from copilot.application.audit.service import AuditLogService
from copilot.application.auth.dto import LoginRequest, RegisterRequest, TokenResponse
from copilot.application.auth.service import AuthService
from copilot.application.ports import UnitOfWork
from copilot.config import settings
from copilot.dependencies import get_uow
from copilot.domain.auth.exceptions import InvalidTokenError

router = APIRouter(prefix="/auth", tags=["Authentication"])
UowDep = Annotated[UnitOfWork, Depends(get_uow)]

REFRESH_COOKIE_NAME = "refresh_token"
# Scope the cookie to the auth path so it is transmitted only on /auth/*
# requests, limiting exposure of the refresh credential to auth endpoints.
REFRESH_COOKIE_PATH = "/api/v1/auth"


def _set_refresh_cookie(response: Response, refresh_token: str) -> None:
    """Issue the refresh token as an HttpOnly cookie.

    HttpOnly blocks client-side JS from reading it (XSS cannot exfiltrate it),
    Secure restricts it to HTTPS, SameSite=Lax blocks cross-site send on
    non-GET requests, and the path scoping limits it to auth endpoints.
    """
    response.set_cookie(
        key=REFRESH_COOKIE_NAME,
        value=refresh_token,
        max_age=settings.JWT_REFRESH_TOKEN_EXPIRE_DAYS * 24 * 60 * 60,
        httponly=True,
        secure=settings.COOKIE_SECURE,
        samesite=settings.COOKIE_SAMESITE,
        domain=settings.COOKIE_DOMAIN,
        path=REFRESH_COOKIE_PATH,
    )


def _clear_refresh_cookie(response: Response) -> None:
    response.delete_cookie(
        key=REFRESH_COOKIE_NAME,
        path=REFRESH_COOKIE_PATH,
        domain=settings.COOKIE_DOMAIN,
    )


@router.post("/register", status_code=201)
async def register(req: RegisterRequest, uow: UowDep) -> dict:
    # Self-registration is off by default (ALLOW_SELF_REGISTER). When disabled
    # the route is fully closed (403) and user provisioning is admin-only via
    # the RBAC user-management API (POST /users) - no anonymous account
    # creation. Enable only in trusted single-tenant deployments.
    if not settings.ALLOW_SELF_REGISTER:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Self-registration is disabled; contact an administrator.",
        )
    service = AuthService(uow)
    user = await service.register(req.username, req.email, req.password)
    await AuditLogService(uow.session).record("register", "user", user_id=str(user.id))
    await uow.commit()
    return {"id": str(user.id), "username": user.username, "email": user.email}


@router.post("/login", response_model=TokenResponse)
async def login(
    req: LoginRequest,
    response: Response,
    uow: UowDep,
) -> TokenResponse:
    service = AuthService(uow)
    tokens = await service.login(req.username, req.password)
    user_id = tokens.pop("user_id", None)
    refresh_token = tokens.get("refresh_token", "")
    if refresh_token:
        _set_refresh_cookie(response, refresh_token)
    if user_id:
        await AuditLogService(uow.session).record("login", "user", user_id=user_id)
    await uow.commit()
    # The refresh token travels in the HttpOnly cookie, not the body - echoing
    # it would defeat the cookie protection (a body-leaked refresh is JS-readable).
    tokens["refresh_token"] = None
    return TokenResponse(**tokens)


@router.post("/refresh", response_model=TokenResponse)
async def refresh(
    request: Request,
    response: Response,
    uow: UowDep,
) -> TokenResponse:
    # The refresh token is read exclusively from the HttpOnly cookie. A body
    # fallback would re-introduce the JS-readable surface this flow removes.
    refresh_token = request.cookies.get(REFRESH_COOKIE_NAME, "")
    if not refresh_token:
        raise InvalidTokenError("Missing refresh token")
    service = AuthService(uow)
    tokens = await service.refresh(refresh_token)
    tokens.pop("user_id", None)
    new_refresh = tokens.get("refresh_token", "")
    if new_refresh:
        _set_refresh_cookie(response, new_refresh)
    await uow.commit()
    tokens["refresh_token"] = None
    return TokenResponse(**tokens)


@router.post("/logout")
async def logout(
    request: Request,
    response: Response,
    uow: UowDep,
) -> dict:
    """Revoke the caller's access token (from the Authorization header) and the
    refresh token (from the HttpOnly cookie) so they can no longer be used.

    This endpoint is intentionally unauthenticated: a token that is already
    expired must still be revocable, and possessing a token is sufficient
    authority to destroy it. Subsequent requests with the same tokens return 401.

    Revocation is best-effort against Redis. If a token could not be revoked
    (e.g. Redis unavailable) it is reported in ``unrevoked_jtis`` so the caller
    knows the token is still live - logout never silently fails.
    """
    service = AuthService(uow)
    auth_header = request.headers.get("authorization", "")
    access_token = (
        auth_header.removeprefix("Bearer ").strip()
        if auth_header.lower().startswith("bearer ")
        else None
    )
    refresh_token = request.cookies.get(REFRESH_COOKIE_NAME)
    user_id, unrevoked = await service.logout(access_token, refresh_token)
    _clear_refresh_cookie(response)
    if user_id:
        await AuditLogService(uow.session).record("logout", "user", user_id=user_id)
    await uow.commit()
    return {
        "detail": "Logged out",
        # Empty list == fully revoked. Non-empty means some jtis could not be
        # written to the blacklist (Redis down); those tokens remain live.
        "unrevoked_jtis": unrevoked,
        "fully_revoked": len(unrevoked) == 0,
    }
