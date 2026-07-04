from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.application.audit.service import AuditLogService
from copilot.application.auth.dto import LoginRequest, LogoutRequest, RefreshRequest, RegisterRequest, TokenResponse
from copilot.application.auth.service import AuthService
from copilot.dependencies import get_db

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/register", status_code=201)
async def register(req: RegisterRequest, db: AsyncSession = Depends(get_db)) -> dict:
    service = AuthService(db)
    user = await service.register(req.username, req.email, req.password)
    await AuditLogService(db).record("register", "user", user_id=str(user.id))
    await db.commit()
    return {"id": str(user.id), "username": user.username, "email": user.email}


@router.post("/login", response_model=TokenResponse)
async def login(req: LoginRequest, db: AsyncSession = Depends(get_db)) -> TokenResponse:
    service = AuthService(db)
    tokens = await service.login(req.username, req.password)
    user_id = tokens.pop("user_id", None)
    if user_id:
        await AuditLogService(db).record("login", "user", user_id=user_id)
    await db.commit()
    return TokenResponse(**tokens)


@router.post("/refresh", response_model=TokenResponse)
async def refresh(req: RefreshRequest, db: AsyncSession = Depends(get_db)) -> TokenResponse:
    service = AuthService(db)
    tokens = await service.refresh(req.refresh_token)
    return TokenResponse(**tokens)


@router.post("/logout")
async def logout(
    req: LogoutRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Revoke the caller's access token (from the Authorization header) and the
    optional refresh token (from the body) so they can no longer be used.

    This endpoint is intentionally unauthenticated: a token that is already
    expired must still be revocable, and possessing a token is sufficient
    authority to destroy it. Subsequent requests with the same tokens return 401.
    """
    service = AuthService(db)
    auth_header = request.headers.get("authorization", "")
    access_token = auth_header.removeprefix("Bearer ").strip() if auth_header.lower().startswith("bearer ") else None
    user_id = await service.logout(access_token, req.refresh_token)
    if user_id:
        await AuditLogService(db).record("logout", "user", user_id=user_id)
    await db.commit()
    return {"detail": "Logged out"}
