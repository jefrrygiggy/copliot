"""Answer generation node — generates final answer from graded documents."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from copilot.infrastructure.langchain.llm import extract_text, get_chat_llm
from copilot.rag.context_builder import pack_context
from copilot.rag.security import detect_injection, mask_sensitive

ANSWER_PROMPT = """你是一个企业知识助手。基于检索到的文档内容回答用户问题。

要求：
1. 只根据提供的文档内容回答，禁止编造
2. 引用来源时使用 [1] [2] 这样的编号标记
3. 如果文档内容不足以完全回答，明确标记不确定部分
4. 使用结构化格式回答（编号列表、分段等）

文档内容：
{docs}

用户问题：{question}"""


class AnswerGenerationNode:
    def __init__(self) -> None:
        self.llm = get_chat_llm(temperature=0.2)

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

        if not docs:
            return {**state, "answer": "抱歉，未找到相关文档。"}

        # Context Builder: MMR dedup + dynamic packing + citation mapping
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

        try:
            response = await self.llm.ainvoke(
                [
                    SystemMessage(content=prompt),
                    HumanMessage(content=question),
                ]
            )
            answer = extract_text(response)
        except Exception:
            answer = "抱歉，生成回答时出现错误。"

        # Security: mask sensitive information in the answer
        answer = mask_sensitive(answer)

        return {**state, "answer": answer, "metadata": metadata}
