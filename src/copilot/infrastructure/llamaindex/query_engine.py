"""LlamaIndex QueryEngine factory.

Assembles ``RetrieverQueryEngine`` from:
- ``HybridLlamaRetriever`` (Milvus + ES + RRF)
- ``BGERerankPostprocessor`` (cross-encoder rerank)
- Citation-aware ``ResponseSynthesizer``
"""

from __future__ import annotations

from llama_index.core import get_response_synthesizer
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers.type import ResponseMode

from copilot.infrastructure.llamaindex.reranker import BGERerankPostprocessor
from copilot.infrastructure.llamaindex.retriever import HybridLlamaRetriever


def build_query_engine(
    similarity_top_k: int = 20,
    rerank_top_n: int = 8,
    user_id: str = "",
    *,
    streaming: bool = False,
) -> RetrieverQueryEngine:
    """Build a LlamaIndex RetrieverQueryEngine with hybrid retrieval + rerank.

    Parameters
    ----------
    similarity_top_k : int
        Number of candidates fetched from Milvus and ES before merging.
    rerank_top_n : int
        Number of nodes kept after BGE reranking (these are sent to the LLM).
    user_id : str
        User ID for ACL-filtered retrieval.

    Returns
    -------
    RetrieverQueryEngine
        Ready-to-use query engine.
    """
    # Ensure LlamaIndex global settings are configured
    from copilot.infrastructure.llamaindex.settings import configure_llamaindex

    configure_llamaindex()

    retriever = HybridLlamaRetriever(
        similarity_top_k=similarity_top_k,
        user_id=user_id,
    )

    postprocessors = [BGERerankPostprocessor(top_n=rerank_top_n)]

    # Get LLM for synthesizer - use LangChainLLM wrapper
    from llama_index.llms.langchain import LangChainLLM

    from copilot.infrastructure.langchain.llm import get_chat_llm

    llm = LangChainLLM(llm=get_chat_llm(temperature=0, streaming=streaming))

    # COMPACT mode: packs multiple text chunks into a single prompt,
    # reducing token waste. Falls back to refine if context is too long.
    synthesizer = get_response_synthesizer(
        response_mode=ResponseMode.COMPACT,
        use_async=True,
        streaming=streaming,
        llm=llm,
    )

    return RetrieverQueryEngine(
        retriever=retriever,
        node_postprocessors=postprocessors,
        response_synthesizer=synthesizer,
    )
