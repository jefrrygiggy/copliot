from fastapi import APIRouter, Depends, HTTPException, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.application.auth.dto import UserResponse
from copilot.application.auth.service import AuthService
from copilot.dependencies import get_db
from copilot.domain.auth.exceptions import InvalidTokenError, TokenExpiredError
from copilot.infrastructure.database.models.user import UserModel

security = HTTPBearer()
router = APIRouter(prefix="/users", tags=["User Management"])


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Security(security),
    db: AsyncSession = Depends(get_db),
) -> UserModel:
    service = AuthService(db)
    try:
        return await service.get_current_user(credentials.credentials)
    except (InvalidTokenError, TokenExpiredError) as e:
        raise HTTPException(status_code=401, detail=str(e)) from e


def require_role(*roles: str):
    async def checker(
        user: UserModel = Depends(get_current_user),
        db: AsyncSession = Depends(get_db),
    ) -> UserModel:
        service = AuthService(db)
        user_roles = await service.repo.get_user_roles(str(user.id))
        # Case-insensitive match: callers may pass "ADMIN" or "admin"; the DB
        # stores codes as uppercased (e.g. "ADMIN"). Normalize both sides.
        required = {r.upper() for r in roles}
        granted = {r.upper() for r in user_roles}
        if not (required & granted):
            raise HTTPException(status_code=403, detail="Permission denied")
        return user

    return checker


@router.get("/me", response_model=UserResponse)
async def get_me(
    user: UserModel = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> UserResponse:
    service = AuthService(db)
    roles = await service.repo.get_user_roles(str(user.id))
    return UserResponse(
        id=str(user.id),
        username=user.username,
        email=user.email,
        department_id=str(user.department_id) if user.department_id else None,
        status=user.status,
        roles=roles,
    )


@router.get("/", response_model=list[UserResponse])
async def list_users(
    user: UserModel = Depends(require_role("ADMIN")),
    db: AsyncSession = Depends(get_db),
) -> list[UserResponse]:
    service = AuthService(db)
    users = await service.repo.list_users()
    return [
        UserResponse(id=str(u.id), username=u.username, email=u.email, status=u.status)
        for u in users
    ]
