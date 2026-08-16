"""Unit tests for the in-process BM25 retriever (replaces Elasticsearch BM25).

Exercises:
* ``_tokenize`` - jieba segmentation, lowercasing, punctuation dropping.
* ``bm25_score_topk`` - sync scoring over a pre-built node list: tokenization
  hits, positive-score filter (ES semantics), ``top_k`` cap, empty inputs.
* ``bm25_aretrieve`` - async path with the DB session + repository mocked:
  ACL passthrough (``None`` / ``[ids]``), ranking, empty corpus, DB failure
  degradation, zero-score exclusion.

No real database, Milvus, or BGE is contacted.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from llama_index.core.schema import TextNode

from copilot.infrastructure.llamaindex.bm25 import (
    _BM25_CACHE,
    _tokenize,
    bm25_aretrieve,
    bm25_score_topk,
)

# ---------------------------------------------------------------------------
# Mock chunk / document objects (mirror the ingest builder's read surface)
# ---------------------------------------------------------------------------


class _ACL:
    def __init__(self, department_id: str | None, role_id: str | None) -> None:
        self.department_id = department_id
        self.role_id = role_id


class _Chunk:
    def __init__(
        self,
        chunk_id: str,
        chunk_text: str,
        chunk_index: int,
        chunk_hash: str,
        document_version: int = 1,
    ) -> None:
        self.id = chunk_id
        self.chunk_text = chunk_text
        self.chunk_index = chunk_index
        self.chunk_hash = chunk_hash
        self.document_version = document_version


class _Document:
    def __init__(
        self,
        doc_id: str,
        title: str,
        filename: str,
        chunks: list[_Chunk],
        acl_entries: list[_ACL] | None = None,
        status: str = "INDEXED",
    ) -> None:
        self.id = doc_id
        self.title = title
        self.filename = filename
        self.chunks = chunks
        self.acl_entries = acl_entries or []
        self.status = status


def _node(node_id: str, text: str) -> TextNode:
    return TextNode(id_=node_id, text=text)


# ---------------------------------------------------------------------------
# DB mock fixture
# ---------------------------------------------------------------------------


class _FakeSessionCM:
    """An async context manager standing in for ``async_session_factory()``."""

    async def __aenter__(self) -> MagicMock:
        return MagicMock(name="session")

    async def __aexit__(self, *exc: object) -> bool:
        return False


@pytest.fixture
def repo_mock(monkeypatch, request):
    """Patch the DB session factory + DocumentRepository so bm25_aretrieve is DB-free.

    Returns the repository mock; set ``list_documents_with_chunks_for_bm25.return_value``
    to program the corpus, and inspect ``.await_args`` for the ACL passthrough.
    """
    repo = MagicMock(name="DocumentRepository")
    repo.get_corpus_fingerprint = AsyncMock(return_value=(0, request.node.nodeid))
    repo.list_documents_with_chunks_for_bm25 = AsyncMock(return_value=[])
    _BM25_CACHE.clear()

    monkeypatch.setattr(
        "copilot.infrastructure.database.connection.async_session_factory",
        lambda: _FakeSessionCM(),
    )
    monkeypatch.setattr(
        "copilot.infrastructure.repositories.document.DocumentRepository",
        lambda session: repo,
    )
    yield repo
    _BM25_CACHE.clear()


# ---------------------------------------------------------------------------
# _tokenize
# ---------------------------------------------------------------------------


class TestTokenize:
    def test_empty_string_returns_empty(self) -> None:
        assert _tokenize("") == []

    def test_punctuation_only_returns_empty(self) -> None:
        assert _tokenize("！！？？。。。") == []

    def test_english_lowercased_and_split(self) -> None:
        # jieba keeps ASCII words; whitespace is dropped by the _KEEP filter.
        assert _tokenize("Hello World") == ["hello", "world"]

    def test_mixed_chinese_english_keeps_both(self) -> None:
        tokens = _tokenize("GPT模型")
        assert "gpt" in tokens
        assert any("模" in t or "型" in t for t in tokens)


# ---------------------------------------------------------------------------
# bm25_score_topk (sync, no DB)
# ---------------------------------------------------------------------------


class TestBm25ScoreTopk:
    def test_matching_node_scored_positive_nonmatching_excluded(self) -> None:
        # 5-doc corpus: the query term appears in 1/5 docs. BM25 idf is
        # log((N-n+0.5)/(n+0.5)); at n=N/2 it is exactly 0 (term in half the
        # docs scores nothing), so the corpus must keep matching docs a MINORITY.
        nodes = [
            _node("c1", "机器学习基础知识"),
            _node("c2", "今天天气晴朗"),
            _node("c3", "你好世界"),
            _node("c4", "美食烹饪"),
            _node("c5", "旅游攻略"),
        ]
        out = bm25_score_topk("机器学习", nodes, top_k=10)

        # Only the matching chunk survives (positive-score filter, ES semantics).
        assert len(out) == 1
        assert out[0].node.id_ == "c1"
        assert isinstance(out[0].score, float)
        assert out[0].score > 0.0

    def test_top_k_caps_result_count(self) -> None:
        # 2 of 5 docs match the query term -> minority -> positive idf.
        nodes = [
            _node("c1", "机器学习 模型"),
            _node("c2", "机器学习 算法"),
            _node("c3", "无关内容一"),
            _node("c4", "无关内容二"),
            _node("c5", "无关内容三"),
        ]
        out = bm25_score_topk("机器学习", nodes, top_k=1)
        # 2 match, but capped at top_k=1.
        assert len(out) == 1
        assert all(n.score > 0.0 for n in out)

    def test_results_sorted_by_score_desc(self) -> None:
        nodes = [
            _node("c1", "机器学习 模型"),
            _node("c2", "机器学习"),
            _node("c3", "无关内容一"),
            _node("c4", "无关内容二"),
            _node("c5", "无关内容三"),
        ]
        out = bm25_score_topk("机器学习", nodes, top_k=10)
        assert len(out) == 2  # only c1 + c2 match
        scores = [n.score for n in out]
        assert scores == sorted(scores, reverse=True)

    def test_empty_nodes_returns_empty(self) -> None:
        assert bm25_score_topk("机器学习", [], top_k=5) == []

    def test_query_with_no_usable_tokens_returns_empty(self) -> None:
        # All-punctuation query -> tokenized_query == [] -> no lexical match.
        nodes = [_node("c1", "机器学习")]
        assert bm25_score_topk("！！？？", nodes, top_k=5) == []

    def test_zero_scores_excluded(self) -> None:
        # No term overlap -> every BM25 score is 0 -> filtered out (ES semantics).
        nodes = [_node("c1", "天气晴朗"), _node("c2", "你好世界")]
        assert bm25_score_topk("机器学习", nodes, top_k=5) == []


# ---------------------------------------------------------------------------
# bm25_aretrieve (async, DB mocked)
# ---------------------------------------------------------------------------


class TestBm25Aretrieve:
    async def test_pending_document_is_excluded_from_corpus(self, repo_mock) -> None:
        doc = _Document(
            "doc-pending",
            title="T",
            filename="f.txt",
            chunks=[_Chunk("pending", "机器学习待发布内容", 0, "h1")],
            status="PARSED",
        )
        repo_mock.list_documents_with_chunks_for_bm25.return_value = [doc]

        out = await bm25_aretrieve(
            "机器学习",
            top_k=10,
            accessible_document_ids=None,
            active_document_versions={"doc-pending": 1},
        )

        assert out == []

    async def test_corpus_contains_only_active_version_chunks(self, repo_mock) -> None:
        doc = _Document(
            "doc-1",
            title="T",
            filename="f.txt",
            chunks=[
                _Chunk("active", "机器学习基础知识", 0, "h1", 2),
                _Chunk("old", "机器学习旧版内容", 0, "h0", 1),
                _Chunk("pending", "机器学习待发布内容", 0, "h3", 3),
                _Chunk("n1", "天气晴朗", 1, "n1", 2),
                _Chunk("n2", "美食烹饪", 2, "n2", 2),
                _Chunk("n3", "旅游攻略", 3, "n3", 2),
                _Chunk("n4", "你好世界", 4, "n4", 2),
            ],
        )
        repo_mock.list_documents_with_chunks_for_bm25.return_value = [doc]

        out = await bm25_aretrieve(
            "机器学习",
            top_k=10,
            accessible_document_ids=None,
            active_document_versions={"doc-1": 2},
        )

        assert [n.node.id_ for n in out] == ["active"]
        assert out[0].node.metadata["document_version"] == 2

    async def test_returns_ranked_nodes_for_matching_corpus(self, repo_mock) -> None:
        # 5-chunk corpus, 1 matching: query term in 1/5 chunks -> positive idf.
        doc = _Document(
            "doc-1",
            title="T",
            filename="f.txt",
            chunks=[
                _Chunk("c1", "机器学习基础知识", 0, "h1"),
                _Chunk("c2", "今天天气晴朗", 1, "h2"),
                _Chunk("c3", "你好世界", 2, "h3"),
                _Chunk("c4", "美食烹饪", 3, "h4"),
                _Chunk("c5", "旅游攻略", 4, "h5"),
            ],
        )
        repo_mock.list_documents_with_chunks_for_bm25.return_value = [doc]

        out = await bm25_aretrieve("机器学习", top_k=10, accessible_document_ids=None)

        assert out  # non-empty
        # The matching chunk ranks first.
        assert out[0].node.id_ == "c1"
        assert isinstance(out[0].score, float)
        assert out[0].score > 0.0
        # ref_doc_id is wired via the SOURCE relationship (same as the dense leg).
        assert out[0].node.ref_doc_id == "doc-1"

    async def test_top_k_respected(self, repo_mock) -> None:
        # 2 of 5 chunks match -> minority -> positive idf.
        doc = _Document(
            "doc-1",
            title="T",
            filename="f.txt",
            chunks=[
                _Chunk("c1", "机器学习 模型", 0, "h1"),
                _Chunk("c2", "机器学习 算法", 1, "h2"),
                _Chunk("c3", "无关内容一", 2, "h3"),
                _Chunk("c4", "无关内容二", 3, "h4"),
                _Chunk("c5", "无关内容三", 4, "h5"),
            ],
        )
        repo_mock.list_documents_with_chunks_for_bm25.return_value = [doc]

        out = await bm25_aretrieve("机器学习", top_k=1, accessible_document_ids=None)
        # 2 match, capped at top_k=1.
        assert len(out) == 1

    async def test_acl_none_passed_through_to_repo(self, repo_mock) -> None:
        repo_mock.list_documents_with_chunks_for_bm25.return_value = []

        await bm25_aretrieve("机器学习", top_k=5, accessible_document_ids=None)

        args, _ = repo_mock.list_documents_with_chunks_for_bm25.await_args
        assert args[0] is None  # admin -> no filter

    async def test_acl_ids_passed_through_to_repo(self, repo_mock) -> None:
        repo_mock.list_documents_with_chunks_for_bm25.return_value = []

        await bm25_aretrieve(
            "机器学习", top_k=5, accessible_document_ids=["doc-1", "doc-2"]
        )

        args, _ = repo_mock.list_documents_with_chunks_for_bm25.await_args
        assert args[0] == ["doc-1", "doc-2"]  # SQL IN pre-filter

    async def test_empty_corpus_returns_empty(self, repo_mock) -> None:
        repo_mock.list_documents_with_chunks_for_bm25.return_value = []

        out = await bm25_aretrieve("机器学习", top_k=5, accessible_document_ids=None)
        assert out == []

    async def test_db_failure_degrades_to_empty(self, repo_mock) -> None:
        repo_mock.list_documents_with_chunks_for_bm25.side_effect = RuntimeError("db down")

        out = await bm25_aretrieve("机器学习", top_k=5, accessible_document_ids=None)
        # Degrade to [] so the hybrid retriever falls back to dense-only.
        assert out == []

    async def test_zero_scores_excluded(self, repo_mock) -> None:
        # Corpus present but no term overlap with the query -> all-zero scores
        # are filtered out (matches ES's "only return hits" semantics).
        doc = _Document(
            "doc-1",
            title="T",
            filename="f.txt",
            chunks=[_Chunk("c1", "天气晴朗", 0, "h1")],
        )
        repo_mock.list_documents_with_chunks_for_bm25.return_value = [doc]

        out = await bm25_aretrieve("机器学习", top_k=5, accessible_document_ids=None)
        assert out == []
