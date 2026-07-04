"""BGERerankPostprocessor — LlamaIndex NodePostprocessor.

Wraps the project's existing BGE cross-encoder reranker as a LlamaIndex
``BaseNodePostprocessor`` so it can be plugged into any
``RetrieverQueryEngine`` pipeline.
"""

from __future__ import annotations

import asyncio
from typing import Any

from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from copilot.infrastructure.langchain.reranker import rerank_documents


class BGERerankPostprocessor(BaseNodePostprocessor):
    """Rerank retrieved nodes using BGE cross-encoder.

    Parameters
    ----------
    top_n : int
        Number of nodes to keep after reranking.
    """

    top_n: int = 8

    def __init__(self, top_n: int = 8) -> None:
        super().__init__(top_n=top_n)

    def _postprocess_nodes(
        self,
        nodes: list[NodeWithScore],
        query_bundle: QueryBundle | None = None,
    ) -> list[NodeWithScore]:
        """Rerank nodes by cross-encoder score and keep top_n."""
        if not nodes or not query_bundle:
            return nodes[: self.top_n]

        query_str = query_bundle.query_str

        # Convert NodeWithScore → dicts expected by rerank_documents
        docs_for_rerank = [
            {
                "id": node.node.id_,
                "content": node.node.get_content(),
                "source": node.node.metadata.get("source", ""),
                "score": node.score or 0.0,
            }
            for node in nodes
        ]

        # rerank_documents is async; the postprocessor is sync.
        # Use nest_asyncio-style safe_run to call it from sync context.
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # We're inside an already-running event loop (FastAPI).
            # Create a new thread to run the async call.
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(
                    asyncio.run,
                    rerank_documents(query_str, docs_for_rerank, top_k=self.top_n),
                )
                reranked = future.result(timeout=30)
        else:
            reranked = asyncio.run(
                rerank_documents(query_str, docs_for_rerank, top_k=self.top_n)
            )

        # Convert back to NodeWithScore
        result: list[NodeWithScore] = []
        for doc in reranked:
            node = TextNode(
                id_=doc["id"],
                text=doc["content"],
                metadata={"source": doc.get("source", "")},
            )
            result.append(NodeWithScore(node=node, score=doc.get("score", 0.0)))
        return result
