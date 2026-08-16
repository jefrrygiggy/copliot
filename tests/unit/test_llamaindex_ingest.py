"""Unit tests for the LlamaIndex-native ingestion layer (CONTRACT A).

Covers ``build_text_nodes`` (TextNode write schema), ``ingest_nodes``
(pipeline -> Milvus single-write; the BM25 leg now reads the corpus from
PostgreSQL directly so there is no ES double-write) and
``delete_document_from_stores`` (best-effort delete on the Milvus store).
Uses lightweight mock chunk/document objects so no DB session is required.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

from llama_index.core.schema import NodeRelationship

from copilot.infrastructure.llamaindex.ingest import (
    build_text_nodes,
    delete_document_from_stores,
    delete_document_version_from_stores,
    ingest_nodes,
)

# ---------------------------------------------------------------------------
# Mock chunk / document objects
# ---------------------------------------------------------------------------


class _ACL:
    """Mimics a DocumentACL row (only the attributes build_text_nodes reads)."""

    def __init__(self, department_id: str | None, role_id: str | None) -> None:
        self.department_id = department_id
        self.role_id = role_id


class _Chunk:
    """Mimics DocumentChunkModel (only the attributes build_text_nodes reads)."""

    def __init__(self, chunk_id: str, chunk_text: str, chunk_index: int, chunk_hash: str) -> None:
        self.id = chunk_id
        self.chunk_text = chunk_text
        self.chunk_index = chunk_index
        self.chunk_hash = chunk_hash
        self.document_version = 3


class _Document:
    """Mimics DocumentModel (only the attributes build_text_nodes reads)."""

    def __init__(
        self,
        doc_id: str,
        title: str,
        filename: str,
        acl_entries: list[_ACL] | None = None,
    ) -> None:
        self.id = doc_id
        self.title = title
        self.filename = filename
        self.acl_entries = acl_entries or []


# ---------------------------------------------------------------------------
# build_text_nodes
# ---------------------------------------------------------------------------


class TestBuildTextNodes:
    def test_sets_all_required_fields_and_metadata(self) -> None:
        chunk = _Chunk("chunk-1", "hello world", 0, "hash-abc")
        document = _Document(
            "doc-9",
            title="Onboarding Guide",
            filename="onboarding.pdf",
            acl_entries=[_ACL("dept-a", "role-x"), _ACL("dept-b", "role-y")],
        )
        embeddings = {"chunk-1": [0.1, 0.2, 0.3]}

        nodes = build_text_nodes([chunk], document, embeddings)

        assert len(nodes) == 1
        node = nodes[0]

        # Core TextNode fields
        assert node.id_ == "chunk-1"
        assert node.text == "hello world"
        assert node.embedding == [0.1, 0.2, 0.3]

        # SOURCE relationship is the ONLY way to set the document_id column
        # (node_to_metadata_dict derives document_id from ref_doc_id).
        source = node.relationships[NodeRelationship.SOURCE]
        assert source.node_id == "doc-9"
        assert node.ref_doc_id == "doc-9"

        # Metadata ACL + provenance fields
        md = node.metadata
        assert md["department_ids"] == "dept-a,dept-b"
        assert md["role_ids"] == "role-x,role-y"
        assert md["title"] == "Onboarding Guide"
        assert md["filename"] == "onboarding.pdf"
        assert md["chunk_index"] == 0
        assert isinstance(md["chunk_index"], int)
        assert md["chunk_hash"] == "hash-abc"
        assert md["document_version"] == 3

        # CRITICAL: document_id must NOT live in metadata - it is derived from
        # the SOURCE relationship (ref_doc_id). Putting it in metadata would be
        # a no-op (node_to_metadata_dict overwrites it).
        assert "document_id" not in md

    def test_empty_acl_produces_empty_comma_joined_strings(self) -> None:
        chunk = _Chunk("chunk-1", "text", 0, "h")
        document = _Document("doc-1", "t", "f.txt", acl_entries=[])

        nodes = build_text_nodes([chunk], document, {"chunk-1": [0.0]})

        md = nodes[0].metadata
        assert md["department_ids"] == ""
        assert md["role_ids"] == ""

    def test_multiple_chunks_each_get_own_node_and_embedding(self) -> None:
        c1 = _Chunk("c1", "first", 0, "h1")
        c2 = _Chunk("c2", "second", 1, "h2")
        document = _Document("doc-1", "t", "f.txt")
        embeddings = {"c1": [0.1], "c2": [0.2, 0.3]}

        nodes = build_text_nodes([c1, c2], document, embeddings)

        assert len(nodes) == 2
        assert nodes[0].id_ == "c1"
        assert nodes[0].embedding == [0.1]
        assert nodes[0].metadata["chunk_index"] == 0
        assert nodes[1].id_ == "c2"
        assert nodes[1].embedding == [0.2, 0.3]
        assert nodes[1].metadata["chunk_index"] == 1

    def test_missing_embedding_yields_none_embedding(self) -> None:
        chunk = _Chunk("c1", "text", 0, "h")
        document = _Document("doc-1", "t", "f.txt")

        nodes = build_text_nodes([chunk], document, {})  # no embedding for c1

        assert nodes[0].embedding is None


# ---------------------------------------------------------------------------
# ingest_nodes
# ---------------------------------------------------------------------------


class TestIngestNodes:
    async def test_empty_nodes_returns_early_without_calls(self) -> None:
        with patch(
            "copilot.infrastructure.llamaindex.ingest.get_milvus_vector_store"
        ) as gm, patch(
            "copilot.infrastructure.llamaindex.ingest.IngestionPipeline"
        ) as pipeline_cls:
            await ingest_nodes([])

            gm.assert_not_called()
            pipeline_cls.assert_not_called()

    async def test_calls_pipeline_arun_with_milvus_store(self) -> None:
        milvus_vs = MagicMock(name="milvus_vs")

        pipeline = MagicMock(name="pipeline")
        pipeline.arun = AsyncMock()

        with patch(
            "copilot.infrastructure.llamaindex.ingest.get_milvus_vector_store",
            return_value=milvus_vs,
        ), patch(
            "copilot.infrastructure.llamaindex.ingest.IngestionPipeline",
            return_value=pipeline,
        ) as pipeline_cls:
            nodes = build_text_nodes(
                [_Chunk("c1", "text", 0, "h")],
                _Document("doc-1", "t", "f.txt"),
                {"c1": [0.1]},
            )
            await ingest_nodes(nodes)

            # Pipeline constructed with the Milvus vector store + empty transforms.
            pipeline_cls.assert_called_once()
            _, kwargs = pipeline_cls.call_args
            assert kwargs["vector_store"] is milvus_vs
            assert kwargs["transformations"] == []

            pipeline.arun.assert_awaited_once()
            assert pipeline.arun.call_args.kwargs.get("nodes") is nodes


# ---------------------------------------------------------------------------
# delete_document_from_stores
# ---------------------------------------------------------------------------


class TestDeleteDocumentFromStores:
    async def test_calls_adelete_on_milvus_store_with_ref_doc_id(self) -> None:
        milvus_vs = MagicMock()
        milvus_vs.adelete = AsyncMock()

        with patch(
            "copilot.infrastructure.llamaindex.ingest.get_milvus_vector_store",
            return_value=milvus_vs,
        ):
            await delete_document_from_stores("doc-42")

        milvus_vs.adelete.assert_awaited_once_with(ref_doc_id="doc-42")

    async def test_milvus_failure_does_not_raise(self) -> None:
        """Best-effort delete: a Milvus adelete failure must not raise.

        (Previously this also asserted the ES store was still deleted; that leg
        was removed with the Elasticsearch -> in-process BM25 swap. BM25 reads
        its corpus from PostgreSQL, which is managed by the parse/delete
        pipeline, so there is no second vector store to clean up here.)
        """
        milvus_vs = MagicMock()
        milvus_vs.adelete = AsyncMock(side_effect=RuntimeError("milvus down"))

        with patch(
            "copilot.infrastructure.llamaindex.ingest.get_milvus_vector_store",
            return_value=milvus_vs,
        ):
            # Must not raise.
            await delete_document_from_stores("doc-42")

        milvus_vs.adelete.assert_awaited_once()

    async def test_version_delete_only_removes_matching_primary_keys(self) -> None:
        milvus_vs = MagicMock()
        milvus_vs.collection_name = "chunks_v2"
        milvus_vs.aclient.query = AsyncMock(return_value=[{"id": "c1"}, {"id": "c2"}])
        milvus_vs.aclient.delete = AsyncMock()
        milvus_vs.adelete = AsyncMock()

        with patch(
            "copilot.infrastructure.llamaindex.ingest.get_milvus_vector_store",
            return_value=milvus_vs,
        ):
            await delete_document_version_from_stores("doc-42", 3)

        milvus_vs.adelete.assert_not_awaited()
        milvus_vs.aclient.query.assert_awaited_once_with(
            collection_name="chunks_v2",
            filter='document_id == "doc-42" and document_version == 3',
            output_fields=["id"],
        )
        milvus_vs.aclient.delete.assert_awaited_once_with(
            collection_name="chunks_v2",
            pks=["c1", "c2"],
        )
