"""Unit tests for HybridLlamaRetriever.aretrieve (CONTRACT B).

Mocks the two store seams (``_milvus_aretrieve`` / ``_lexical_aretrieve``) and
``aembed_query`` so no real Milvus / DB-BM25 / BGE is contacted.

Covers:
* exact output dict keys + types
* ACL pre-filter: ``[]`` -> ``[]`` immediately; ``None`` -> no filter (admin)
* degradation: Milvus failure -> BM25-only, BM25 failure -> dense-only,
  both fail -> ``[]``; ``degradation_events_total`` incremented with the
  right ``component`` label (``milvus`` / ``bm25``)
* RRF: a node present in BOTH retrievers outranks a node in only one
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from llama_index.core.schema import (
    NodeRelationship,
    NodeWithScore,
    RelatedNodeInfo,
    TextNode,
)

from copilot.infrastructure.llamaindex import retriever as rmod
from copilot.infrastructure.llamaindex.retriever import HybridLlamaRetriever

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _make_nws(
    node_id: str,
    doc_id: str,
    *,
    score: float = 1.0,
    content: str = "",
    department_ids: str = "d1,d2",
    role_ids: str = "r1",
    title: str = "T",
    filename: str = "f.txt",
    document_version: int = 1,
) -> NodeWithScore:
    """Build a NodeWithScore that _node_to_dict can map to the contract dict."""
    node = TextNode(
        id_=node_id,
        text=content or f"content-{node_id}",
        relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id=doc_id)},
        metadata={
            "department_ids": department_ids,
            "role_ids": role_ids,
            "title": title,
            "filename": filename,
            "document_version": document_version,
        },
    )
    return NodeWithScore(node=node, score=score)


@pytest.fixture
def patched_retriever():
    """Patch the three async seams; yield the mocks for per-test programming."""
    aembed = AsyncMock(return_value=[0.1, 0.2, 0.3])
    milvus = AsyncMock(return_value=[])
    bm25 = AsyncMock(return_value=[])
    active_versions = AsyncMock(
        return_value={
            "doc1": 1,
            "doc2": 1,
            "doc-shared": 1,
            "doc-m": 1,
            "doc-e": 1,
        }
    )
    with (
        patch.object(rmod, "aembed_query", new=aembed),
        patch.object(rmod, "_milvus_aretrieve", new=milvus),
        patch.object(rmod, "_lexical_aretrieve", new=bm25),
        patch.object(
            rmod,
            "_load_active_document_versions",
            new=active_versions,
        ),
    ):
        yield aembed, milvus, bm25


# ---------------------------------------------------------------------------
# Output shape
# ---------------------------------------------------------------------------


class TestAretrieveOutputShape:
    async def test_returns_dicts_with_exact_keys(self, patched_retriever) -> None:
        aembed, milvus, bm25 = patched_retriever
        milvus.return_value = [_make_nws("m1", "doc1", score=0.9, content="alpha")]
        bm25.return_value = []

        r = HybridLlamaRetriever()
        out = await r.aretrieve("query", top_k=10, accessible_document_ids=None)

        assert isinstance(out, list)
        assert len(out) == 1
        expected_keys = {
            "id",
            "content",
            "score",
            "source",
            "document_id",
            "document_version",
            "department_ids",
            "role_ids",
            "title",
            "filename",
            "chunk_type",
            "parent_chunk_id",
            "chunk_strategy",
            "section_title",
            "heading_path",
            "element_ids",
            "element_types",
            "page_start",
            "page_end",
            "token_count",
            "parser",
            "chunk_hash",
            "duplicate_doc_ids",
        }
        assert set(out[0].keys()) == expected_keys

        assert out[0]["id"] == "m1"
        assert out[0]["content"] == "alpha"
        assert isinstance(out[0]["score"], float)
        # source == document_id (CONTRACT B)
        assert out[0]["source"] == "doc1"
        assert out[0]["document_id"] == "doc1"
        assert out[0]["document_version"] == 1
        # department_ids / role_ids are lists, split from the comma-joined string
        assert out[0]["department_ids"] == ["d1", "d2"]
        assert out[0]["role_ids"] == ["r1"]
        assert out[0]["title"] == "T"
        assert out[0]["filename"] == "f.txt"

    async def test_empty_acl_string_yields_empty_list_field(self, patched_retriever) -> None:
        """``department_ids=""`` -> ``[]`` (split-on-comma of empty -> [])."""
        aembed, milvus, bm25 = patched_retriever
        milvus.return_value = [_make_nws("m1", "doc1", score=0.9, department_ids="", role_ids="")]
        bm25.return_value = []

        r = HybridLlamaRetriever()
        out = await r.aretrieve("query", top_k=10, accessible_document_ids=None)

        assert out[0]["department_ids"] == []
        assert out[0]["role_ids"] == []


class TestEvaluationRetrievalModes:
    async def test_bm25_only_skips_embedding_and_milvus(self, patched_retriever) -> None:
        aembed, milvus, bm25 = patched_retriever
        bm25.return_value = [_make_nws("e1", "doc1", score=9.0)]

        out = await HybridLlamaRetriever().aretrieve(
            "query",
            retrieval_mode="bm25",
        )

        assert [row["id"] for row in out] == ["e1"]
        assert out[0]["score"] == 9.0
        aembed.assert_not_awaited()
        milvus.assert_not_awaited()
        # The lexical seam is awaited twice (child query + parent query) and
        # the merged results are deduped by chunk id.
        assert bm25.await_count == 2

    async def test_dense_only_skips_bm25_and_rrf(self, patched_retriever) -> None:
        aembed, milvus, bm25 = patched_retriever
        milvus.return_value = [
            _make_nws("low", "doc1", score=0.2),
            _make_nws("high", "doc2", score=0.9),
        ]

        out = await HybridLlamaRetriever().aretrieve(
            "query",
            retrieval_mode="dense",
        )

        assert [row["id"] for row in out] == ["high", "low"]
        aembed.assert_awaited_once()
        milvus.assert_awaited_once()
        bm25.assert_not_awaited()

    async def test_invalid_mode_is_rejected_before_io(self, patched_retriever) -> None:
        aembed, milvus, bm25 = patched_retriever

        with pytest.raises(ValueError, match="unsupported retrieval mode"):
            await HybridLlamaRetriever().aretrieve(  # type: ignore[arg-type]
                "query",
                retrieval_mode="vectorish",
            )

        aembed.assert_not_awaited()
        milvus.assert_not_awaited()
        bm25.assert_not_awaited()


# ---------------------------------------------------------------------------
# ACL pre-filter
# ---------------------------------------------------------------------------


class TestACLPreFilter:
    async def test_empty_accessible_list_returns_empty_immediately(self, patched_retriever) -> None:
        aembed, milvus, bm25 = patched_retriever

        r = HybridLlamaRetriever()
        out = await r.aretrieve("query", top_k=10, accessible_document_ids=[])

        assert out == []
        # Must short-circuit before any I/O.
        aembed.assert_not_awaited()
        milvus.assert_not_awaited()
        bm25.assert_not_awaited()

    async def test_none_accessible_list_applies_no_filter(self, patched_retriever) -> None:
        """None == admin -> both retrievers invoked, no ACL set pushed."""
        aembed, milvus, bm25 = patched_retriever
        milvus.return_value = [_make_nws("m1", "doc1", score=0.5)]
        bm25.return_value = [_make_nws("e1", "doc2", score=0.4)]

        r = HybridLlamaRetriever()
        out = await r.aretrieve("query", top_k=10, accessible_document_ids=None)

        assert len(out) == 2  # m1 + e1 (different docs, no dedup)
        aembed.assert_awaited_once()
        milvus.assert_awaited_once()
        # lexical seam: child query + parent query
        assert bm25.await_count == 2
        # accessible_document_ids=None -> each helper receives None (no filter built)
        milvus_args, _ = milvus.await_args
        assert milvus_args[3] is None  # 4th positional arg
        bm25_args, _ = bm25.await_args
        assert bm25_args[2] is None  # 3rd positional arg

    async def test_accessible_list_is_pushed_to_both_retrievers(self, patched_retriever) -> None:
        aembed, milvus, bm25 = patched_retriever
        milvus.return_value = []
        bm25.return_value = []

        r = HybridLlamaRetriever()
        await r.aretrieve("query", top_k=10, accessible_document_ids=["doc1", "doc2"])

        milvus_args, _ = milvus.await_args
        assert milvus_args[3] == ["doc1", "doc2"]  # 4th positional arg
        bm25_args, _ = bm25.await_args
        assert bm25_args[2] == ["doc1", "doc2"]  # 3rd positional arg


# ---------------------------------------------------------------------------
# Active document version isolation
# ---------------------------------------------------------------------------


class TestActiveVersionIsolation:
    async def test_active_snapshot_requires_indexed_status_and_acl(self) -> None:
        session = AsyncMock()
        result = MagicMock()
        result.all.return_value = [("doc1", 2)]
        session.execute.return_value = result

        class SessionContext:
            async def __aenter__(self):
                return session

            async def __aexit__(self, *exc):
                return False

        with patch(
            "copilot.infrastructure.database.connection.async_session_factory",
            return_value=SessionContext(),
        ):
            versions = await rmod._load_active_document_versions(["doc1"])

        statement = session.execute.await_args.args[0]
        params = statement.compile().params
        assert versions == {"doc1": 2}
        assert set(params["status_1"]) == {"INDEXED", "READY"}
        assert params["id_1"] == ["doc1"]

    async def test_no_indexed_active_documents_short_circuits_fail_closed(
        self, patched_retriever
    ) -> None:
        aembed, milvus, bm25 = patched_retriever
        with patch.object(
            rmod,
            "_load_active_document_versions",
            new=AsyncMock(return_value={}),
        ):
            out = await HybridLlamaRetriever().aretrieve("query")

        assert out == []
        aembed.assert_not_awaited()
        milvus.assert_not_awaited()
        bm25.assert_not_awaited()

    async def test_old_and_pending_versions_are_removed_before_fusion(
        self, patched_retriever
    ) -> None:
        _aembed, milvus, bm25 = patched_retriever
        milvus.return_value = [
            _make_nws("active", "doc1", document_version=1),
            _make_nws("old", "doc1", document_version=0),
            _make_nws("pending", "doc1", document_version=2),
        ]
        bm25.return_value = [
            _make_nws("old-bm25", "doc1", document_version=0),
        ]

        out = await HybridLlamaRetriever().aretrieve("query")

        assert [row["id"] for row in out] == ["active"]

    async def test_missing_version_metadata_fails_closed(
        self, patched_retriever
    ) -> None:
        _aembed, milvus, _bm25 = patched_retriever
        node = _make_nws("unversioned", "doc1")
        node.node.metadata.pop("document_version")
        milvus.return_value = [node]

        out = await HybridLlamaRetriever().aretrieve("query")

        assert out == []


# ---------------------------------------------------------------------------
# Degradation
# ---------------------------------------------------------------------------


class TestDegradation:
    async def test_milvus_failure_returns_bm25_results_and_increments_counter(
        self, patched_retriever
    ) -> None:
        aembed, milvus, bm25 = patched_retriever
        milvus.side_effect = RuntimeError("milvus down")
        bm25.return_value = [_make_nws("e1", "doc1", score=4.0, content="bm25 content")]

        with patch.object(rmod, "degradation_events_total") as deg:
            r = HybridLlamaRetriever()
            out = await r.aretrieve("query", top_k=10, accessible_document_ids=None)

        # BM25 results still surface despite the Milvus failure.
        assert len(out) == 1
        assert out[0]["id"] == "e1"
        assert out[0]["content"] == "bm25 content"

        # The milvus degradation counter was incremented.
        deg.labels.assert_called_with(component="milvus")
        deg.labels.return_value.inc.assert_called()

    async def test_bm25_failure_returns_milvus_results_and_increments_counter(
        self, patched_retriever
    ) -> None:
        aembed, milvus, bm25 = patched_retriever
        milvus.return_value = [_make_nws("m1", "doc1", score=0.9, content="milvus content")]
        bm25.side_effect = RuntimeError("bm25 down")

        with patch.object(rmod, "degradation_events_total") as deg:
            r = HybridLlamaRetriever()
            out = await r.aretrieve("query", top_k=10, accessible_document_ids=None)

        assert len(out) == 1
        assert out[0]["id"] == "m1"
        # Lexical-leg (ES) failure is labeled "elasticsearch" — the label
        # follows the backend, not the scoring algorithm.
        deg.labels.assert_called_with(component="elasticsearch")
        deg.labels.return_value.inc.assert_called()

    async def test_both_fail_returns_empty_list(self, patched_retriever) -> None:
        aembed, milvus, bm25 = patched_retriever
        milvus.side_effect = RuntimeError("milvus down")
        bm25.side_effect = RuntimeError("bm25 down")

        with patch.object(rmod, "degradation_events_total"):
            r = HybridLlamaRetriever()
            out = await r.aretrieve("query", top_k=10, accessible_document_ids=None)

        assert out == []


# ---------------------------------------------------------------------------
# RRF fusion
# ---------------------------------------------------------------------------


class TestRRFFusion:
    async def test_overlapping_node_outranks_single_source_node(self, patched_retriever) -> None:
        """A doc in BOTH retrievers must get a higher fused score than one in only one."""
        aembed, milvus, bm25 = patched_retriever

        # "shared" appears in both lists; "milvus_only" and "bm25_only" appear once each.
        milvus.return_value = [
            _make_nws("shared", "doc-shared", score=0.95),
            _make_nws("milvus_only", "doc-m", score=0.80),
        ]
        bm25.return_value = [
            _make_nws("shared", "doc-shared", score=5.0),  # same node hash -> dedup+sum
            _make_nws("bm25_only", "doc-e", score=3.0),
        ]

        r = HybridLlamaRetriever()
        out = await r.aretrieve("query", top_k=10, accessible_document_ids=None)

        ids = [d["id"] for d in out]
        scores = {d["id"]: d["score"] for d in out}

        assert "shared" in ids
        # The overlapping node ranks first and has a strictly higher score than
        # either single-source node.
        assert ids[0] == "shared"
        assert scores["shared"] > scores["milvus_only"]
        assert scores["shared"] > scores["bm25_only"]

    async def test_overlap_score_is_sum_of_both_lists(self, patched_retriever) -> None:
        """An overlapping node's fused score equals the sum of its per-list RRF contributions."""
        aembed, milvus, bm25 = patched_retriever

        # Identical node (same id + same content -> same hash) in both lists.
        milvus.return_value = [_make_nws("shared", "doc1", score=0.9, content="x")]
        bm25.return_value = [_make_nws("shared", "doc1", score=5.0, content="x")]

        r = HybridLlamaRetriever()
        out = await r.aretrieve("query", top_k=10, accessible_document_ids=None)

        # Same node appears once (deduped by hash) with a combined score.
        assert [d["id"] for d in out] == ["shared"]
        # RRF: rank 0 (first) in each single-element list, k=60 -> 1/(60+0) twice.
        assert out[0]["score"] == pytest.approx(2.0 / 60.0, rel=1e-6)
