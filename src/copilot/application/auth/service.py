from datetime import datetime, timedelta, timezone
from uuid import uuid4

from jose import JWTError, jwt
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.config import settings
from copilot.domain.auth.exceptions import (
    InvalidCredentialsError,
    InvalidTokenError,
    TokenExpiredError,
    UserAlreadyExistsError,
)
from copilot.infrastructure.database.models.user import UserModel
from copilot.infrastructure.repositories.auth import AuthRepository

def _hash_password(password: str) -> str:
    """Hash a password using bcrypt."""
    import bcrypt

    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def _verify_password(password: str, password_hash: str) -> bool:
    """Verify a password against a bcrypt hash."""
    import bcrypt

    return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))


class AuthService:
    def __init__(self, session: AsyncSession) -> None:
        self.repo = AuthRepository(session)

    async def register(self, username: str, email: str, password: str) -> UserModel:
        if await self.repo.get_user_by_username(username):
            raise UserAlreadyExistsError("Username already exists")
        if await self.repo.get_user_by_email(email):
            raise UserAlreadyExistsError("Email already exists")

        user = UserModel(
            id=str(uuid4()),
            username=username,
            email=email,
            password_hash=_hash_password(password),
        )
        return await self.repo.create_user(user)

    async def login(self, username: str, password: str) -> dict:
        user = await self.repo.get_user_by_username(username)
        if not user or not _verify_password(password, user.password_hash):
            raise InvalidCredentialsError("Invalid username or password")

        roles = await self.repo.get_user_roles(str(user.id))
        tokens = self._create_tokens(str(user.id), roles)
        tokens["user_id"] = str(user.id)
        return tokens

    async def refresh(self, refresh_token: str) -> dict:
        try:
            payload = jwt.decode(
                refresh_token, settings.JWT_SECRET_KEY, algorithms=[settings.JWT_ALGORITHM]
            )
            if payload.get("type") != "refresh":
                raise InvalidTokenError("Invalid token type")
            if await self._is_revoked(payload.get("jti", "")):
                raise InvalidTokenError("Token has been revoked")
            user_id: str = payload.get("sub", "")
        except JWTError:
            raise InvalidTokenError("Invalid or expired token")

        roles = await self.repo.get_user_roles(user_id)
        return self._create_tokens(user_id, roles)

    async def get_current_user(self, token: str) -> UserModel:
        try:
            payload = jwt.decode(
                token, settings.JWT_SECRET_KEY, algorithms=[settings.JWT_ALGORITHM]
            )
            user_id: str | None = payload.get("sub")
            if user_id is None:
                raise InvalidTokenError("Invalid token")
            if await self._is_revoked(payload.get("jti", "")):
                raise InvalidTokenError("Token has been revoked")
        except JWTError:
            raise TokenExpiredError("Token has expired")

        user = await self.repo.get_user_by_id(user_id)
        if not user:
            raise InvalidTokenError("User not found")
        return user

    async def logout(self, access_token: str | None, refresh_token: str | None = None) -> str | None:
        """Revoke the supplied tokens by adding their jti to the blacklist.

        Tokens that are already expired or malformed are silently skipped —
        they are already unusable. The blacklist entry TTL matches each token's
        remaining lifetime so the set self-prunes. Returns the user_id decoded
        from any valid token (for audit logging), or None.
        """
        user_id: str | None = None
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
            ttl = max(0, int(exp) - int(datetime.now(timezone.utc).timestamp())) if exp else 0
            if ttl > 0:
                await self._revoke(jti, ttl)
        return user_id

    async def _is_revoked(self, jti: str) -> bool:
        """Check the Redis blacklist. Fails open (returns False) if Redis is down
        so an outage does not lock out all users."""
        if not jti:
            return False
        try:
            from copilot.infrastructure.redis.client import redis_client

            return await redis_client.is_token_revoked(jti)
        except Exception:
            return False

    async def _revoke(self, jti: str, ttl: int) -> None:
        try:
            from copilot.infrastructure.redis.client import redis_client

            await redis_client.revoke_token(jti, ttl)
        except Exception:
            pass  # Redis unavailable — token cannot be revoked, but logout still succeeds

    def _create_tokens(self, user_id: str, roles: list[str]) -> dict:
        now = datetime.now(timezone.utc)
        access_expire = now + timedelta(minutes=settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES)
        refresh_expire = now + timedelta(days=settings.JWT_REFRESH_TOKEN_EXPIRE_DAYS)

        access_payload = {
            "sub": user_id,
            "roles": roles,
            "exp": access_expire,
            "type": "access",
            "jti": str(uuid4()),
        }
        refresh_payload = {
            "sub": user_id,
            "exp": refresh_expire,
            "type": "refresh",
            "jti": str(uuid4()),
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
