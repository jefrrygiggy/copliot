from __future__ import annotations

import json
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from copilot.domain.chat.exceptions import SessionNotFoundError
from copilot.infrastructure.database.models.chat import ChatMessageModel, ChatSessionModel
from copilot.infrastructure.repositories.chat import ChatRepository

SUMMARY_THRESHOLD = 20  # 超过 20 轮触发摘要压缩


class ChatService:
    def __init__(self, session: AsyncSession) -> None:
        self.repo = ChatRepository(session)

    async def create_session(self, user_id: str, title: str = "New Chat") -> ChatSessionModel:
        chat_session = ChatSessionModel(id=str(uuid4()), user_id=user_id, title=title)
        return await self.repo.create_session(chat_session)

    async def list_sessions(
        self, user_id: str, offset: int = 0, limit: int = 20
    ) -> list[ChatSessionModel]:
        return await self.repo.list_sessions(user_id, offset, limit)

    async def get_session(self, session_id: str) -> ChatSessionModel:
        chat_session = await self.repo.get_session(session_id)
        if not chat_session:
            raise SessionNotFoundError(f"Session {session_id} not found")
        return chat_session

    async def chat(self, session_id: str, message: str, user_id: str) -> dict:  # noqa: E501
        from copilot.infrastructure.langchain.llm import get_chat_llm, extract_text

        # 1. Save user message
        user_msg = ChatMessageModel(
            id=str(uuid4()), session_id=session_id, role="user", content=message
        )
        await self.repo.add_message(user_msg)

        # 2. Get conversation history (Redis cache or DB)
        history = await self._get_conversation_history(session_id)

        # 3. Check if summary compression is needed
        if len(history) > SUMMARY_THRESHOLD:
            await self._compress_history(session_id, history)

        # 4. Try RAG engine, fall back to direct LLM
        assistant_content = ""
        sources: list[dict] = []
        trace_id: str | None = None
        engine_name = "llm_fallback"

        try:
            from copilot.rag.engines import get_rag_engine
            from asyncio import wait_for

            engine = get_rag_engine()
            rag_result = await wait_for(
                engine.query(
                    question=message,
                    user_id=user_id,
                    session_id=session_id,
                ),
                timeout=60.0,
            )
            assistant_content = rag_result.answer or ""
            sources = rag_result.sources or []
            trace_id = rag_result.trace_id
            engine_name = rag_result.engine or "rag"

            # Check if answer is usable
            if not assistant_content.strip() or assistant_content.strip().lower() in ("empty response", "none"):
                assistant_content = ""
        except Exception:
            assistant_content = ""

        # Fallback to direct LLM if RAG returned nothing
        if not assistant_content:
            from copilot.config import settings
            try:
                llm = get_chat_llm()
                system_msg = (
                    "你是一个专业的企业知识助手。请用中文回答用户的问题。"
                    "如果没有相关知识，请礼貌地说明并给出一般性建议。"
                    "回答要简洁、专业，控制在 200 字以内。"
                )
                from langchain_core.messages import SystemMessage, HumanMessage

                response = await llm.ainvoke([
                    SystemMessage(content=system_msg),
                    HumanMessage(content=message),
                ])
                assistant_content = extract_text(response)
                engine_name = "llm_fallback"
            except Exception as e:
                assistant_content = f"抱歉，服务暂时不可用。错误：{str(e)[:80]}"

        # 5. Save assistant message
        assistant_msg = ChatMessageModel(
            id=str(uuid4()),
            session_id=session_id,
            role="assistant",
            content=assistant_content,
        )
        await self.repo.add_message(assistant_msg)

        # 6. Update Redis cache
        await self._cache_message(session_id, user_msg)
        await self._cache_message(session_id, assistant_msg)

        return {
            "message_id": str(assistant_msg.id),
            "content": assistant_content,
            "session_id": session_id,
            "sources": sources,
            "trace_id": trace_id,
            "engine": engine_name,
        }

    async def stream_chat(self, session_id: str, message: str, user_id: str):
        """SSE streaming output with structured RAG pipeline events.

        Attempts RAG retrieval first; if the RAG engine fails (e.g. embedding
        model unavailable), falls back to a direct LLM conversation so the
        chat always returns a useful response.
        """
        from copilot.infrastructure.langchain.llm import get_chat_llm, extract_text

        # Save user message
        user_msg = ChatMessageModel(
            id=str(uuid4()), session_id=session_id, role="user", content=message
        )
        await self.repo.add_message(user_msg)
        await self._cache_message(session_id, user_msg)

        # Try RAG engine first
        answer_parts: list[str] = []
        final_trace_id = None
        rag_success = False

        try:
            from copilot.rag.engines import get_rag_engine
            from asyncio import wait_for

            engine = get_rag_engine()

            # Wrap each event in a timeout so the stream never hangs
            async def _rag_events():
                async for event in engine.stream_query(
                    question=message,
                    user_id=user_id,
                    session_id=session_id,
                ):
                    yield event

            agen = _rag_events()
            while True:
                try:
                    event = await wait_for(agen.__anext__(), timeout=30.0)
                except StopAsyncIteration:
                    break
                if event.type == "token":
                    answer_parts.append(event.data.get("content", ""))
                if event.type == "done":
                    final_trace_id = event.data.get("trace_id")
                yield {"event": event.type, "data": event.data}

            answer = "".join(answer_parts)
            rag_success = bool(answer.strip() and answer.strip().lower() not in ("empty response", "none", ""))
        except Exception as e:
            # RAG engine failed — fall back to direct LLM
            answer_parts = []
            rag_success = False
            yield {"event": "step", "data": {"name": "retrieval", "status": "error", "error": str(e)[:120]}}

        # Fallback: direct LLM if RAG returned nothing or errored
        if not rag_success:
            yield {"event": "step", "data": {"name": "generation", "status": "running"}}
            try:
                llm = get_chat_llm()
                # Build a friendly system prompt
                system_msg = (
                    "你是一个专业的企业知识助手。请用中文回答用户的问题。"
                    "如果没有相关知识，请礼貌地说明并给出一般性建议。"
                    "回答要简洁、专业，控制在 200 字以内。"
                )
                from langchain_core.messages import SystemMessage, HumanMessage

                response = await llm.ainvoke([
                    SystemMessage(content=system_msg),
                    HumanMessage(content=message),
                ])
                llm_answer = extract_text(response)

                # Stream the answer chunk-by-chunk (5 chars per token for CJK)
                chunk_size = 5
                for i in range(0, len(llm_answer), chunk_size):
                    yield {"event": "token", "data": {"content": llm_answer[i : i + chunk_size]}}

                answer = llm_answer
            except Exception as llm_err:
                answer = f"抱歉，服务暂时不可用。错误：{str(llm_err)[:80]}"
                yield {"event": "token", "data": {"content": answer}}

            yield {"event": "step", "data": {"name": "generation", "status": "done"}}

            # No trace_id for fallback
            if not final_trace_id:
                final_trace_id = str(uuid4())

        # Save assistant message
        assistant_msg = ChatMessageModel(
            id=str(uuid4()),
            session_id=session_id,
            role="assistant",
            content=answer,
        )
        await self.repo.add_message(assistant_msg)
        await self._cache_message(session_id, assistant_msg)

        yield {
            "event": "message_saved",
            "data": {"message_id": str(assistant_msg.id), "trace_id": final_trace_id},
        }

    async def _get_conversation_history(self, session_id: str) -> list[dict]:
        """Get conversation history from Redis cache, falling back to database.

        If a cached summary exists, it is prepended as a system message so the
        LLM retains long-term context even after history compression.
        """
        try:
            from copilot.infrastructure.redis.client import redis_client

            cached = await redis_client.get_chat_history(session_id)
            if cached:
                # Prepend summary if available and not already in history
                summary = await redis_client.get_chat_summary(session_id)
                if summary and not any(m.get("role") == "system" for m in cached[:1]):
                    return [{"role": "system", "content": f"[对话摘要] {summary}"}] + cached
                return cached
        except Exception:
            pass

        messages = await self.repo.get_messages(session_id)
        history = [{"role": m.role, "content": m.content} for m in messages]

        try:
            from copilot.infrastructure.redis.client import redis_client

            await redis_client.set_chat_history(session_id, history)
            # Prepend summary from DB if available
            chat_session = await self.repo.get_session(session_id)
            if chat_session and chat_session.summary:
                return [{"role": "system", "content": f"[对话摘要] {chat_session.summary}"}] + history
        except Exception:
            pass

        return history

    async def _cache_message(self, session_id: str, message: ChatMessageModel) -> None:
        """Append a new message to the Redis history cache."""
        try:
            from copilot.infrastructure.redis.client import redis_client

            key = f"chat:history:{session_id}"
            cached = await redis_client.client.get(key)
            history: list = json.loads(cached) if cached else []
            history.append({"role": message.role, "content": message.content})
            await redis_client.client.set(key, json.dumps(history), ex=3600)
        except Exception:
            pass

    async def _compress_history(self, session_id: str, history: list[dict]) -> None:
        """Compress conversation history using LLM summary.

        1. Generate a concise summary of the full conversation via LLM.
        2. Store summary in DB (chat_sessions.summary) + Redis cache.
        3. Extract key facts as conversation memory and cache.
        4. Keep only the most recent 10 turns in the history cache.
        """
        from copilot.infrastructure.redis.client import redis_client

        # 1. Generate LLM summary
        try:
            from copilot.infrastructure.langchain.llm import get_llm, extract_text

            recent = history[-20:]
            messages_text = "\n".join(
                f"[{m['role']}] {m['content'][:200]}" for m in recent
            )
            prompt = (
                "请用中文总结以下对话的关键事实，要求：\n"
                "1. 摘要不超过 200 字\n"
                "2. 保留用户提到的具体需求、偏好、关键数字\n"
                "3. 不要添加对话中没有的信息\n\n"
                f"对话内容：\n{messages_text}"
            )
            llm = get_llm()
            summary = extract_text(await llm.ainvoke(prompt))
        except Exception:
            # Fallback to simple truncation if LLM unavailable
            summary = " ".join(m["content"][:50] for m in history[:5])

        # 2. Save summary to DB + Redis
        await self.repo.update_session_summary(session_id, summary)
        try:
            redis_client.set_chat_summary(session_id, summary)
        except Exception:
            pass

        # 3. Extract conversation memory (key facts)
        try:
            memory_prompt = (
                "从以下对话中提取关键事实（如用户偏好、重要数字、具体需求），"
                "每条一行，不超过 5 条：\n\n"
                f"{messages_text}"
            )
            memory = extract_text(await llm.ainvoke(memory_prompt))
            try:
                redis_client.set_conversation_memory(session_id, memory)
            except Exception:
                pass
        except Exception:
            pass

        # 4. Keep only the most recent 10 turns
        compressed = history[-10:]
        try:
            await redis_client.client.set(
                f"chat:history:{session_id}", json.dumps(compressed), ex=3600
            )
        except Exception:
            pass
