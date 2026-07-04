import json
from typing import Any

import redis.asyncio as aioredis

from copilot.config import settings


class RedisClient:
    def __init__(self) -> None:
        self._client: aioredis.Redis | None = None

    async def connect(self) -> None:
        self._client = aioredis.from_url(settings.REDIS_URL, decode_responses=True)

    async def close(self) -> None:
        if self._client:
            await self._client.close()

    @property
    def client(self) -> aioredis.Redis:
        if not self._client:
            raise RuntimeError("Redis not connected")
        return self._client

    # --- Embedding Cache ---
    async def get_embedding(self, chunk_hash: str) -> list[float] | None:
        data: str | None = await self.client.get(f"embedding:{chunk_hash}")
        return json.loads(data) if data else None

    async def set_embedding(self, chunk_hash: str, embedding: list[float], ttl: int = 86400 * 7) -> None:
        await self.client.set(f"embedding:{chunk_hash}", json.dumps(embedding), ex=ttl)

    # --- RAG Cache ---
    async def get_rag_cache(self, question_hash: str) -> dict[str, Any] | None:
        data: str | None = await self.client.get(f"rag:cache:{question_hash}")
        return json.loads(data) if data else None

    async def set_rag_cache(self, question_hash: str, result: dict[str, Any], ttl: int = 3600) -> None:
        await self.client.set(f"rag:cache:{question_hash}", json.dumps(result), ex=ttl)

    # --- Chat History Cache ---
    async def get_chat_history(self, session_id: str) -> list[dict[str, str]] | None:
        data: str | None = await self.client.get(f"chat:history:{session_id}")
        return json.loads(data) if data else None

    async def set_chat_history(self, session_id: str, history: list[dict[str, str]], ttl: int = 3600) -> None:
        await self.client.set(f"chat:history:{session_id}", json.dumps(history), ex=ttl)

    # --- Chat Session Cache ---
    async def get_chat_session(self, session_id: str) -> dict[str, Any] | None:
        data: str | None = await self.client.get(f"chat:session:{session_id}")
        return json.loads(data) if data else None

    async def set_chat_session(self, session_id: str, session_data: dict[str, Any], ttl: int = 3600) -> None:
        await self.client.set(f"chat:session:{session_id}", json.dumps(session_data), ex=ttl)

    # --- Chat Summary Cache ---
    async def get_chat_summary(self, session_id: str) -> str | None:
        return await self.client.get(f"chat:summary:{session_id}")

    async def set_chat_summary(self, session_id: str, summary: str, ttl: int = 3600) -> None:
        await self.client.set(f"chat:summary:{session_id}", summary, ex=ttl)

    # --- Conversation Memory Cache ---
    async def get_conversation_memory(self, session_id: str) -> str | None:
        return await self.client.get(f"chat:memory:{session_id}")

    async def set_conversation_memory(self, session_id: str, memory: str, ttl: int = 3600) -> None:
        await self.client.set(f"chat:memory:{session_id}", memory, ex=ttl)

    # --- User Profile Cache ---
    async def get_user_profile(self, user_id: str) -> dict[str, Any] | None:
        data: str | None = await self.client.get(f"user:profile:{user_id}")
        return json.loads(data) if data else None

    async def set_user_profile(self, user_id: str, profile: dict[str, Any], ttl: int = 3600) -> None:
        await self.client.set(f"user:profile:{user_id}", json.dumps(profile), ex=ttl)

    # --- Token Blacklist (revoked JWTs by jti) ---
    async def revoke_token(self, jti: str, ttl: int) -> None:
        """Add a token's jti to the blacklist with a TTL matching its remaining lifetime."""
        if ttl <= 0:
            return
        await self.client.set(f"token:blacklist:{jti}", "1", ex=ttl)

    async def is_token_revoked(self, jti: str) -> bool:
        """Check whether a token's jti has been revoked. Returns False if Redis is unavailable (fail open)."""
        try:
            return bool(await self.client.exists(f"token:blacklist:{jti}"))
        except Exception:
            return False


redis_client = RedisClient()
