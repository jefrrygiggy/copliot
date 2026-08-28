"""Unit tests for the Elasticsearch lexical retrieval leg.

Exercises ``es_lexical_aretrieve`` against a fake ES client: query
construction (ACL terms filter, active-version OR-of-pairs, chunk_type),
positive-score-only ranking, contract short-circuits (empty query / empty
ACL), node reconstruction (SOURCE relationship so ``ref_doc_id`` works), and
failure propagation (the retriever seam owns degradation).
"""

from __future__ import annotations

from typing import Any

import pytest
from llama_index.core.schema import NodeWithScore

from copilot.infrastructure.elasticsearch import retrieval as rmod


class FakeEsClient:
    def __init__(self, response: dict[str, Any] | None = None) -> None:
        self.response = response or {"hits": {"hits": []}}
        self.search_calls: list[dict[str, Any]] = []

    async def search(self, **kwargs: Any) -> dict[str, Any]:
        self.search_calls.append(kwargs)
        return self.response


def _hit(chunk_id: str, doc_id: str, score: float, version: int = 1) -> dict[str, Any]:
    return {
        "_id": chunk_id,
        "_score": score,
        "_source": {
            "chunk_id": chunk_id,
            "document_id": doc_id,
            "document_version": version,
            "chunk_hash": f"hash-{chunk_id}",
            "chunk_type": "child",
            "parent_chunk_id": "parent-1",
            "chunk_strategy": "heading_aware_parent_child",
            "title": "考勤制度",
            "filename": "att.docx",
            "department_ids": ["d1", "d2"],
            "role_ids": ["r1"],
            "section_title": "3.2 年假",
            "heading_path": ["第一章", "3.2 年假"],
            "element_ids": ["e000001"],
            "element_types": ["paragraph"],
            "page_start": 2,
            "page_end": 3,
            "token_count": 312,
            "parser": "python-docx",
            "chunk_text": "第一章 > 3.2 年假\n\n员工年假15天",
        },
    }


@pytest.fixture
def fake_es(monkeypatch: pytest.MonkeyPatch) -> FakeEsClient:
    """Inject a fake client + skip the index bootstrap."""

    async def _ensure() -> None:
        return None

    client = FakeEsClient()
    monkeypatch.setattr(
        "copilot.infrastructure.elasticsearch.client.get_elasticsearch_client",
        lambda: client,
    )
    monkeypatch.setattr(
        "copilot.infrastructure.elasticsearch.index.ensure_chunk_index", _ensure
    )
    return client


class TestQueryConstruction:
    async def test_acl_and_version_filters_present(self, fake_es: FakeEsClient) -> None:
        fake_es.response = {"hits": {"hits": [_hit("c1", "docA", 3.2)]}}
        await rmod.es_lexical_aretrieve(
            "年假",
            5,
            ["docA", "docB"],
            {"docA": 2, "docB": 1},
        )

        query = fake_es.search_calls[0]["query"]
        filters = query["bool"]["filter"]

        # chunk_type filter is always present.
        assert {"term": {"chunk_type": "child"}} in filters
        # ACL becomes a terms filter on document_id.
        assert {"terms": {"document_id": ["docA", "docB"]}} in filters
        # Version filter is an OR of per-doc (id, version) pairs — a doc at
        # v2 must not recall its chunks at v1.
        version_block = next(
            f for f in filters if "bool" in f and "should" in f["bool"]
        )
        assert version_block["bool"]["minimum_should_match"] == 1
        assert {
            "bool": {
                "filter": [
                    {"term": {"document_id": "docA"}},
                    {"term": {"document_version": 2}},
                ]
            }
        } in version_block["bool"]["should"]
        # Full-text match on the rendered chunk text.
        assert query["bool"]["must"] == [
            {"match": {"chunk_text": {"query": "年假"}}}
        ]

    async def test_admin_none_skips_acl_terms_filter(self, fake_es: FakeEsClient) -> None:
        await rmod.es_lexical_aretrieve("年假", 5, None, {"docA": 1})
        filters = fake_es.search_calls[0]["query"]["bool"]["filter"]
        assert not any("terms" in f for f in filters)

    async def test_parent_chunk_type_filter(self, fake_es: FakeEsClient) -> None:
        await rmod.es_lexical_aretrieve("年假", 4, None, {"docA": 1}, chunk_type="parent")
        filters = fake_es.search_calls[0]["query"]["bool"]["filter"]
        assert {"term": {"chunk_type": "parent"}} in filters


class TestContractSemantics:
    async def test_positive_score_only(self, fake_es: FakeEsClient) -> None:
        fake_es.response = {
            "hits": {
                "hits": [
                    _hit("c1", "docA", 2.5),
                    _hit("c0", "docA", 0.0),  # zero score excluded
                ]
            }
        }
        nodes = await rmod.es_lexical_aretrieve("年假", 5, None, {"docA": 1})
        assert [n.node.id_ for n in nodes] == ["c1"]
        assert isinstance(nodes[0], NodeWithScore)
        assert nodes[0].score == 2.5

    async def test_empty_query_short_circuits(self, fake_es: FakeEsClient) -> None:
        nodes = await rmod.es_lexical_aretrieve("   ", 5, None, {"docA": 1})
        assert nodes == []
        assert fake_es.search_calls == []

    async def test_empty_acl_short_circuits(self, fake_es: FakeEsClient) -> None:
        nodes = await rmod.es_lexical_aretrieve("年假", 5, [], {"docA": 1})
        assert nodes == []
        assert fake_es.search_calls == []

    async def test_node_reconstruction_carries_provenance(
        self, fake_es: FakeEsClient
    ) -> None:
        fake_es.response = {"hits": {"hits": [_hit("c1", "docA", 2.5)]}}
        nodes = await rmod.es_lexical_aretrieve("年假", 5, None, {"docA": 1})
        node = nodes[0].node
        # ref_doc_id derives from the SOURCE relationship — the retriever's
        # _document_id/_filter_active_nodes depend on it.
        assert node.ref_doc_id == "docA"
        meta = node.metadata
        assert meta["chunk_hash"] == "hash-c1"
        assert meta["chunk_type"] == "child"
        assert meta["parent_chunk_id"] == "parent-1"
        assert meta["heading_path"] == ["第一章", "3.2 年假"]
        assert meta["department_ids"] == "d1,d2"  # comma-joined like the Milvus leg
        assert meta["page_start"] == 2
        assert node.get_content().startswith("第一章 > 3.2 年假")

    async def test_failure_propagates_to_retriever_seam(
        self, fake_es: FakeEsClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class BrokenClient:
            async def search(self, **kwargs: Any) -> dict[str, Any]:
                raise RuntimeError("es down")

        # Override the fixture's client with a broken one; ensure_chunk_index
        # stays patched so the failure comes from the search call itself.
        monkeypatch.setattr(
            "copilot.infrastructure.elasticsearch.client.get_elasticsearch_client",
            lambda: BrokenClient(),
        )
        with pytest.raises(RuntimeError, match="es down"):
            await rmod.es_lexical_aretrieve("年假", 5, None, {"docA": 1})
