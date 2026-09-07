"""Exactness tests for the disk-backed offline-evaluation BM25 index."""

from __future__ import annotations

import math
import random
from collections.abc import Iterator
from pathlib import Path

import pytest

# rank_bm25 was removed from runtime deps when Elasticsearch replaced the
# in-process BM25 fit; it only remains as a parity reference for these tests.
pytest.importorskip("rank_bm25", reason="rank_bm25 reference library not installed")
from rank_bm25 import BM25Okapi  # noqa: E402

from copilot.application.evaluation.disk_bm25 import SQLiteBM25Okapi  # noqa: E402
from copilot.infrastructure.textutils import tokenize_text as _tokenize  # noqa: E402


def _reference_ranking(
    corpus: list[list[str]], query: list[str]
) -> tuple[list[int], list[float]]:
    scores = [float(score) for score in BM25Okapi(corpus).get_scores(query)]
    # This is the stable ranking used by the project's BM25 retrieval helper.
    ranking = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    return ranking, scores


def test_full_ranking_and_scores_match_rank_bm25_with_project_tokenizer(
    tmp_path: Path,
) -> None:
    texts = [
        "员工报销流程需要直属主管审批，差旅发票应在三十天内提交。",
        "差旅申请必须提前提交，机票由行政部门统一预订。",
        "Redis 缓存用于会话和检索结果，不保存原始附件。",
        "员工可以通过知识库查询年假与调休政策。",
        "文档更新后仅激活索引成功的新版本。",
        "报销审批通过以后，财务会在五个工作日内付款。",
    ]
    corpus = [_tokenize(text) for text in texts]
    query = _tokenize("差旅报销审批流程")
    expected_ranking, expected_scores = _reference_ranking(corpus, query)

    index = SQLiteBM25Okapi.build(
        tmp_path / "bm25.sqlite",
        ((f"doc-{i}", tokens) for i, tokens in enumerate(corpus)),
    )
    with index:
        hits = index.search(query, top_k=len(corpus), positive_only=False)

    assert [hit.corpus_index for hit in hits] == expected_ranking
    assert [hit.document_id for hit in hits] == [
        f"doc-{i}" for i in expected_ranking
    ]
    for hit in hits:
        assert math.isclose(
            hit.score,
            expected_scores[hit.corpus_index],
            rel_tol=1e-15,
            abs_tol=1e-15,
        )


def test_positive_only_matches_project_retriever_semantics(tmp_path: Path) -> None:
    texts = [
        "机器学习 模型",
        "机器学习 算法 算法",
        "天气 晴朗",
        "美食 烹饪",
        "旅游 攻略",
    ]
    corpus = [_tokenize(text) for text in texts]
    query = _tokenize("机器学习 算法")
    expected_ranking, expected_scores = _reference_ranking(corpus, query)
    expected_positive = [i for i in expected_ranking if expected_scores[i] > 0.0]

    index_path = tmp_path / "positive.sqlite"
    with SQLiteBM25Okapi.build(
        index_path,
        ((str(i), tokens) for i, tokens in enumerate(corpus)),
    ) as index:
        hits = index.search(query, top_k=10)

    assert [hit.corpus_index for hit in hits] == expected_positive
    assert [hit.score for hit in hits] == pytest.approx(
        [expected_scores[i] for i in expected_positive], abs=1e-15
    )


def test_repeated_query_tokens_contribute_repeatedly(tmp_path: Path) -> None:
    corpus = [
        ["alpha", "alpha"],
        ["beta"],
        ["gamma"],
        ["delta"],
        ["epsilon"],
    ]
    query = ["alpha", "alpha", "alpha"]
    _, expected_scores = _reference_ranking(corpus, query)

    with SQLiteBM25Okapi.build(
        tmp_path / "repeat.sqlite",
        ((str(i), tokens) for i, tokens in enumerate(corpus)),
    ) as index:
        hits = index.search(query, top_k=5, positive_only=False)

    actual = {hit.corpus_index: hit.score for hit in hits}
    assert actual == pytest.approx(
        dict(enumerate(expected_scores)), rel=1e-15, abs=1e-15
    )


def test_negative_idf_floor_matches_rank_bm25(tmp_path: Path) -> None:
    # ``common`` occurs in four of five documents and exercises BM25Okapi's
    # epsilon * average_idf replacement for a negative raw IDF.
    corpus = [
        ["common", "alpha"],
        ["common", "beta"],
        ["common", "gamma"],
        ["common", "delta"],
        ["rare", "epsilon"],
    ]
    query = ["common"]
    expected_ranking, expected_scores = _reference_ranking(corpus, query)

    with SQLiteBM25Okapi.build(
        tmp_path / "idf.sqlite",
        ((str(i), tokens) for i, tokens in enumerate(corpus)),
    ) as index:
        hits = index.search(query, top_k=5, positive_only=False)

    assert [hit.corpus_index for hit in hits] == expected_ranking
    assert [hit.score for hit in hits] == pytest.approx(
        [expected_scores[i] for i in expected_ranking], abs=1e-15
    )


def test_deterministic_random_corpora_match_custom_okapi_parameters(
    tmp_path: Path,
) -> None:
    rng = random.Random(20260817)
    vocabulary = [f"term-{i}" for i in range(30)]
    corpus = [
        [rng.choice(vocabulary) for _ in range(rng.randint(1, 25))]
        for _ in range(60)
    ]
    queries = [
        [rng.choice([*vocabulary, "missing"]) for _ in range(rng.randint(1, 6))]
        for _ in range(15)
    ]
    reference = BM25Okapi(corpus, k1=1.2, b=0.61, epsilon=0.33)

    with SQLiteBM25Okapi.build(
        tmp_path / "random.sqlite",
        ((str(i), tokens) for i, tokens in enumerate(corpus)),
        k1=1.2,
        b=0.61,
        epsilon=0.33,
    ) as index:
        for query in queries:
            expected_scores = [float(score) for score in reference.get_scores(query)]
            expected_ranking = sorted(
                range(len(corpus)),
                key=expected_scores.__getitem__,
                reverse=True,
            )
            hits = index.search(query, top_k=len(corpus), positive_only=False)

            assert [hit.corpus_index for hit in hits] == expected_ranking
            for hit in hits:
                assert hit.score == expected_scores[hit.corpus_index]


def test_build_consumes_a_stream_once_and_index_can_be_reopened(tmp_path: Path) -> None:
    yielded: list[int] = []

    def documents() -> Iterator[tuple[str, list[str]]]:
        for index, tokens in enumerate((["one"], ["two"], ["three"])):
            yielded.append(index)
            yield str(index), tokens

    path = tmp_path / "stream.sqlite"
    built = SQLiteBM25Okapi.build(path, documents())
    built.close()
    assert yielded == [0, 1, 2]

    with SQLiteBM25Okapi(path) as reopened:
        assert reopened.corpus_size == 3
        assert reopened.search(["one"], top_k=1)[0].document_id == "0"


def test_zero_score_ties_preserve_original_corpus_order(tmp_path: Path) -> None:
    corpus = [["a"], ["b"], ["c"]]
    with SQLiteBM25Okapi.build(
        tmp_path / "ties.sqlite",
        ((str(i), tokens) for i, tokens in enumerate(corpus)),
    ) as index:
        hits = index.search(["not-in-corpus"], top_k=3, positive_only=False)
        positive_hits = index.search(["not-in-corpus"], top_k=3)

    assert [hit.corpus_index for hit in hits] == [0, 1, 2]
    assert [hit.score for hit in hits] == [0.0, 0.0, 0.0]
    assert positive_hits == []


@pytest.mark.parametrize("documents", [[], [("empty", [])]])
def test_degenerate_corpus_is_rejected_and_target_is_not_published(
    tmp_path: Path,
    documents: list[tuple[str, list[str]]],
) -> None:
    path = tmp_path / "invalid.sqlite"
    with pytest.raises(ValueError):
        SQLiteBM25Okapi.build(path, documents)
    assert not path.exists()
