"""Unit tests for the Elasticsearch ingestion pipeline (write + delete side).

Covers node → ES document mapping (ACL arrays, provenance, document_id from
the SOURCE relationship), bulk failure semantics (partial errors raise so the
index consumer fails the stage like a Milvus failure), and version-scoped
deletes.
"""

from __future__ import annotations

import pytest
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode

from copilot.infrastructure.elasticsearch import pipeline as pmod


class FakeEsClient:
    def __init__(self, bulk_response: dict | None = None) -> None:
        self.bulk_calls: list[dict] = []
        self.bulk_response = bulk_response or {"errors": False, "items": []}
        self.delete_calls: list[dict] = []
        self.delete_response: dict = {"deleted": 2}

    async def bulk(self, **kwargs):
        self.bulk_calls.append(kwargs)
        return self.bulk_response

    async def delete_by_query(self, **kwargs):
        self.delete_calls.append(kwargs)
        return self.delete_response


def _node(chunk_id: str, doc_id: str, chunk_type: str = "child") -> TextNode:
    node = TextNode(
        id_=chunk_id,
        text=f"{chunk_id} text",
        metadata={
            "document_version": 2,
            "chunk_hash": f"hash-{chunk_id}",
            "chunk_type": chunk_type,
            "parent_chunk_id": "parent-9" if chunk_type == "child" else "",
            "department_ids": "d1,d2",
            "role_ids": "r1",
            "title": "考勤制度",
            "filename": "att.docx",
            "token_count": 123,
        },
    )
    node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(node_id=doc_id)
    return node


@pytest.fixture
def fake_es(monkeypatch: pytest.MonkeyPatch) -> FakeEsClient:
    client = FakeEsClient()

    async def _ensure() -> None:
        return None

    monkeypatch.setattr(
        "copilot.infrastructure.elasticsearch.client.get_elasticsearch_client",
        lambda: client,
    )
    monkeypatch.setattr(
        "copilot.infrastructure.elasticsearch.index.ensure_chunk_index", _ensure
    )
    return client


class TestEsIndexNodes:
    async def test_empty_nodes_no_bulk(self, fake_es: FakeEsClient) -> None:
        await pmod.es_index_nodes([])
        assert fake_es.bulk_calls == []

    async def test_bulk_operations_shape(self, fake_es: FakeEsClient) -> None:
        nodes = [_node("c1", "docA"), _node("p1", "docA", chunk_type="parent")]
        await pmod.es_index_nodes(nodes)

        assert len(fake_es.bulk_calls) == 1
        operations = fake_es.bulk_calls[0]["operations"]
        assert len(operations) == 4  # 2 nodes x (action + body)
        assert operations[0]["index"]["_id"] == "c1"
        body = operations[1]
        # document_id recovered from the SOURCE relationship.
        assert body["document_id"] == "docA"
        assert body["chunk_id"] == "c1"
        assert body["chunk_type"] == "child"
        # ACL stored as keyword arrays (not comma-joined) for terms filtering.
        assert body["department_ids"] == ["d1", "d2"]
        assert body["role_ids"] == ["r1"]
        assert body["chunk_text"] == "c1 text"
        # Parent node body.
        parent_body = operations[3]
        assert parent_body["chunk_type"] == "parent"
        assert parent_body["parent_chunk_id"] == ""
        # Write is immediately searchable (index stage is the pipeline end).
        assert fake_es.bulk_calls[0]["refresh"] is True

    async def test_partial_bulk_failure_raises(self, fake_es: FakeEsClient) -> None:
        fake_es.bulk_response = {
            "errors": True,
            "items": [
                {"index": {"error": {"type": "mapper_parsing_exception"}}},
                {"index": {"result": "created"}},
            ],
        }
        with pytest.raises(RuntimeError, match="bulk indexing failed"):
            await pmod.es_index_nodes([_node("c1", "docA")])


class TestEsDeleteDocumentVersion:
    async def test_delete_scoped_to_document_and_version(
        self, fake_es: FakeEsClient
    ) -> None:
        await pmod.es_delete_document_version("docA", 3)
        assert len(fake_es.delete_calls) == 1
        query = fake_es.delete_calls[0]["query"]
        assert query["bool"]["filter"] == [
            {"term": {"document_id": "docA"}},
            {"term": {"document_version": 3}},
        ]
        # Refresh so the re-index that follows sees a clean slate.
        assert fake_es.delete_calls[0]["refresh"] is True
