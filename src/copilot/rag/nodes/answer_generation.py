"""Answer generation node — generates final answer from graded documents."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from copilot.config import settings
from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm
from copilot.rag.acl import filter_by_acl
from copilot.rag.context_builder import pack_context
from copilot.rag.security import detect_injection, mask_sensitive

logger = logging.getLogger(__name__)


def _gap_session_factory() -> Any:
    """Session factory for knowledge-gap persistence (lazy, infra-only path)."""
    from copilot.infrastructure.database.connection import async_session_factory

    return async_session_factory

ANSWER_PROMPT = """你是一个企业知识助手。严格基于检索到的文档内容回答用户问题。

要求：
1. 只根据提供的文档内容回答，严禁编造（流程、步骤、数据、规定、术语均不得推测）
2. 每个事实性陈述后用 [1] [2] 编号标记引用来源
3. 若文档仅部分覆盖：先答已覆盖部分（附 [N] 引用），再用“**未覆盖：**”列出未提及内容；不得推测
4. 若文档完全不覆盖：直接答“知识库未覆盖该问题”，不要编造通用答案
5. 使用结构化格式回答（编号列表、分段等）

文档内容：
{docs}

用户问题：{question}"""

# BC-015: when grading judged the retrieved docs insufficient but kept them as
# best-effort (status="partial"), reinforce the partial-coverage rules so the
# model cites what it has and explicitly marks the gap instead of hallucinating
# generic procedures/steps (the pre-fix fallback failure mode).
PARTIAL_COVERAGE_DIRECTIVE = """

【本次检索仅部分覆盖问题】检索到的文档不足以完整回答该问题，请严格遵守：
- 先回答文档已覆盖的部分，每条事实后附 [N] 引用
- 再用“**未覆盖：**”明确列出文档未提及的内容
- 严禁对未覆盖部分做任何推测、编造或通用经验补充
- 不要输出未经文档支持的流程、步骤或数据"""


class AnswerGenerationNode:
    def __init__(self) -> None:
        self.llm = get_chat_llm(temperature=0.2, streaming=True)
        # Judge LLM for post-generation conflict detection; created lazily so
        # the default path (detection disabled) costs nothing.
        self._judge: Any | None = None

    def _final_acl_filter(self, docs: list[dict[str, Any]], state: dict[str, Any]) -> list[dict[str, Any]]:
        """Final Context Guard: authorize every cited source before the LLM.

        Retrieval already applies the ACL as a pre-filter. This final,
        fail-closed guard protects against stale state, parent expansion, or an
        upstream implementation error without adding another DB query.

        Fails closed: if the snapshot is missing for a non-empty user and the
        docs cannot be authorized, no docs are returned.
        """
        user_id = state.get("user_id", "")
        metadata = state.get("metadata", {})

        # Anonymous (no user) requests have no ACL to enforce here - they are
        # gated upstream by the auth boundary. Nothing to re-filter.
        if not user_id:
            return docs

        acl_is_admin = metadata.get("acl_is_admin")
        # Admin snapshot -> principal may see everything; no re-filter.
        if acl_is_admin is True:
            return docs

        accessible = metadata.get("accessible_document_ids")
        # Admin sentinel carried as None from retrieval -> no filter.
        if accessible is None and acl_is_admin is None:
            # No snapshot at all for a non-empty user: cannot prove access.
            # Fail closed.
            return []

        # accessible is [] (access to nothing) or a list of ids.
        accessible_list: list[str] = list(accessible or [])
        department_id = metadata.get("acl_department_id")
        role_ids = list(metadata.get("acl_role_ids", []) or [])

        try:
            allowed, denied = filter_by_acl(
                docs,
                user_id,
                department_id,
                role_ids,
                accessible_list,
            )
        except Exception:
            # Any failure in the ACL computation -> fail closed.
            return []
        if denied:
            logger.warning(
                "Context Guard dropped %d unauthorized cited docs before LLM",
                len(denied),
            )
        return allowed

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        docs = state.get("graded_docs", [])
        question = state.get("rewritten_question") or state.get("question", "")

        # Security: detect prompt injection
        is_injection, reason = detect_injection(question)
        if is_injection:
            return {
                **state,
                "answer": "请求被拒绝：检测到潜在的安全风险。",
                "metadata": {
                    **state.get("metadata", {}),
                    "security_flag": reason or "injection_detected",
                },
            }

        # Context Guard: final source-level authorization of the docs that will
        # actually be cited. Drops anything the principal must not see. If the
        # ACL snapshot cannot authorize the docs, fails closed -> empty answer.
        docs = self._final_acl_filter(docs, state)

        if not docs:
            return {**state, "answer": "抱歉，未找到相关文档。"}

        # Context Builder: preserve rerank order, pack to budget, map citations.
        metadata = state.get("metadata", {})
        max_tokens = metadata.get("context_max_tokens", 3000)
        packed = pack_context(docs, question=question, max_tokens=max_tokens)

        # Store citations and context stats in metadata
        metadata["citations"] = [
            {
                "index": c.index,
                "chunk_id": c.chunk_id,
                "source": c.source,
                "doc_id": c.doc_id,
                "score": c.score,
            }
            for c in packed.citations
        ]
        metadata["context_tokens"] = packed.total_tokens
        metadata["context_dropped"] = packed.dropped_count

        prompt = ANSWER_PROMPT.format(docs=packed.text, question=question)

        # BC-015: reinforce partial-coverage honesty when grading kept
        # best-effort docs after retries were exhausted.
        grading = metadata.get("grading", {})
        if grading.get("status") == "partial":
            prompt = prompt + PARTIAL_COVERAGE_DIRECTIVE

        try:
            response = await self.llm.ainvoke(
                [
                    SystemMessage(content=prompt),
                    HumanMessage(content=question),
                ]
            )
            answer = extract_text(response)
        except Exception as exc:
            # Keep the user-facing response stable, but never make evaluation
            # or operations infer success from that fallback string. The type
            # and bounded message are carried in metadata and surfaced by the
            # quant runner's --require-success gate.
            logger.exception("Answer generation failed")
            metadata["generation_error"] = {
                "type": type(exc).__name__,
                "message": str(exc)[:500],
            }
            answer = "抱歉，生成回答时出现错误。"

        # Security: mask sensitive information in the answer
        answer = mask_sensitive(answer)

        # Post-generation conflict detection (fact-level governance net).
        # Only runs when the answer cites >=2 distinct documents; fail-open
        # (a detector failure never blocks the answer) and never rewrites the
        # answer - a warning line is prepended and a knowledge gap is queued
        # for KNOWLEDGE_MANAGER adjudication. Gated off entirely by config.
        if getattr(settings, "ANSWER_CONFLICT_DETECTION_ENABLED", False):
            from copilot.rag.conflict_detection import (
                build_conflict_warning,
                detect_answer_conflict,
            )

            verdict = await detect_answer_conflict(
                answer,
                metadata.get("citations", []),
                judge=self._conflict_judge(),
            )
            if verdict.has_conflict:
                answer = build_conflict_warning(verdict) + answer
                metadata["conflict"] = {
                    "subject": verdict.subject,
                    "reason": verdict.reason,
                    "sources": verdict.sources,
                }
                self._queue_conflict_gap(question, verdict, answer, metadata)

        return {**state, "answer": answer, "metadata": metadata}

    def _conflict_judge(self) -> Any:
        """Judge LLM for conflict detection (temperature 0, non-streaming)."""
        from copilot.rag.conflict_detection import ConflictJudgePort  # noqa: F401

        if self._judge is None:
            self._judge = get_chat_llm(temperature=0)
        return self._judge

    def _queue_conflict_gap(
        self,
        question: str,
        verdict: Any,
        answer: str,
        metadata: dict[str, Any],
    ) -> None:
        """Persist a conflict gap off the hot path; failures only log.

        Uses a fire-and-forget task on the running loop so a slow DB write
        never extends chat latency; the record call itself is already
        best-effort inside conflict_detection.record_conflict_gap.
        """
        import asyncio

        async def _record() -> None:
            from copilot.rag.conflict_detection import record_conflict_gap

            user_id = str(metadata.get("user_id") or "") or None
            tenant_id = str(metadata.get("tenant_id") or "default")
            await record_conflict_gap(
                session_factory=_gap_session_factory(),
                question=question,
                verdict=verdict,
                answer=answer,
                tenant_id=tenant_id,
                user_id=user_id,
            )

        def _log_failure(task: asyncio.Task[None]) -> None:
            if task.cancelled():
                return
            exc = task.exception()
            if exc is not None:
                logger.warning("conflict gap task failed: %s", exc)

        try:
            task = asyncio.create_task(_record())
            task.add_done_callback(_log_failure)
        except RuntimeError:
            # No running loop (sync caller in tests): record inline, still
            # best-effort.
            import asyncio as _asyncio

            _asyncio.get_event_loop().run_until_complete(_record())
