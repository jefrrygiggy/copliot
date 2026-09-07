"""Pure/local tests for the full-corpus T2Retrieval evaluator."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "hf_t2_retrieval_eval.py"
SPEC = importlib.util.spec_from_file_location("hf_t2_retrieval_eval_test_module", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _row(index: int, document_id: str, text: str) -> object:
    tokens = MODULE._tokenize(text)
    return MODULE.CorpusRow(
        index=index,
        document_id=document_id,
        text=text,
        token_count=len(tokens),
        original_chars=len(text),
        truncated=False,
    )


def _complete_store(tmp_path: Path, texts: list[str]) -> object:
    store = MODULE.CorpusStore(tmp_path / "corpus.sqlite", "fixture-v1")
    store.add_rows([_row(index, f"d{index}", text) for index, text in enumerate(texts)])
    store.finalize(len(texts))
    return store


def test_execution_metadata_records_git_and_evaluator_hash_without_shell(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = tmp_path / "scripts" / "evaluator.py"
    script.parent.mkdir()
    script.write_bytes(b"print('reproducible')\n")
    calls: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: object) -> object:
        calls.append(command)
        assert kwargs["shell"] is False
        assert kwargs["check"] is False
        assert kwargs["stdin"] == MODULE.subprocess.DEVNULL
        if "rev-parse" in command:
            return MODULE.subprocess.CompletedProcess(
                command,
                0,
                stdout="a" * 40 + "\n",
                stderr="",
            )
        return MODULE.subprocess.CompletedProcess(
            command,
            0,
            stdout=" M secret-filename\n",
            stderr="",
        )

    monkeypatch.setattr(MODULE.subprocess, "run", fake_run)
    metadata = MODULE._execution_metadata(tmp_path, script)

    assert metadata["source_control"] == {
        "git_head": "a" * 40,
        "dirty": True,
        "error": None,
    }
    assert metadata["evaluator"] == {
        "path": "scripts/evaluator.py",
        "sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "error": None,
    }
    assert len(calls) == 2
    assert all(isinstance(command, list) and command[0] == "git" for command in calls)
    # Porcelain output establishes only the boolean; filenames are never kept.
    assert "secret-filename" not in json.dumps(metadata)


def test_execution_metadata_git_unavailable_is_explicit_and_nonfatal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = tmp_path / "evaluator.py"
    script.write_bytes(b"pass\n")

    def missing_git(*args: object, **kwargs: object) -> object:
        raise FileNotFoundError("git")

    monkeypatch.setattr(MODULE.subprocess, "run", missing_git)
    metadata = MODULE._execution_metadata(tmp_path, script)

    assert metadata["source_control"] == {
        "git_head": None,
        "dirty": None,
        "error": "git executable not found",
    }
    assert metadata["evaluator"]["sha256"] == hashlib.sha256(script.read_bytes()).hexdigest()
    assert metadata["evaluator"]["error"] is None


def test_execution_metadata_command_and_hash_failures_stay_report_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing_script = tmp_path / "missing.py"

    def failed_git(command: list[str], **kwargs: object) -> object:
        return MODULE.subprocess.CompletedProcess(
            command,
            128,
            stdout="",
            stderr="sensitive repository details must not be copied",
        )

    monkeypatch.setattr(MODULE.subprocess, "run", failed_git)
    metadata = MODULE._execution_metadata(tmp_path, missing_script)

    assert metadata["source_control"] == {
        "git_head": None,
        "dirty": None,
        "error": "git rev-parse exited 128",
    }
    assert metadata["evaluator"]["sha256"] is None
    assert metadata["evaluator"]["error"] == "evaluator hash failed: FileNotFoundError"
    assert "sensitive" not in json.dumps(metadata)


def test_clean_text_is_deterministic_and_reports_truncation() -> None:
    text, original_chars, truncated = MODULE._clean_text(
        "标题",
        "<p>第一行&nbsp; 内容</p><br/>第二行",
        8,
    )

    assert text == "标题 第一行 内"
    assert original_chars == len("标题 第一行 内容 第二行")
    assert truncated is True


def test_query_sample_is_seeded_and_only_uses_positive_qrels(tmp_path: Path) -> None:
    queries_path = tmp_path / "queries.parquet"
    qrels_path = tmp_path / "qrels.parquet"
    pq.write_table(
        pa.table({"_id": [f"q{i}" for i in range(8)], "text": [f"问题{i}" for i in range(8)]}),
        queries_path,
    )
    pq.write_table(
        pa.table(
            {
                "query-id": [f"q{i}" for i in range(8)] + ["q0"],
                "corpus-id": [f"d{i}" for i in range(8)] + ["negative"],
                "score": [1] * 8 + [0],
            }
        ),
        qrels_path,
    )

    first = MODULE._select_query_cases(queries_path, qrels_path, query_count=4, seed=42)
    second = MODULE._select_query_cases(queries_path, qrels_path, query_count=4, seed=42)

    assert [case.query_id for case in first] == [case.query_id for case in second]
    assert len({case.query_id for case in first}) == 4
    q0 = next((case for case in first if case.query_id == "q0"), None)
    if q0 is not None:
        assert "negative" not in q0.relevant_ids


def test_corpus_store_resumes_at_last_committed_row(tmp_path: Path) -> None:
    path = tmp_path / "resume.sqlite"
    with MODULE.CorpusStore(path, "same") as store:
        store.add_rows([_row(0, "a", "甲文档"), _row(1, "b", "乙文档")])
        assert store.next_document_index == 2
        assert not store.complete

    with MODULE.CorpusStore(path, "same") as resumed:
        assert resumed.next_document_index == 2
        resumed.add_rows([_row(2, "c", "丙文档")])
        resumed.finalize(3)
        assert resumed.complete
        assert resumed.document_ids([2, 0]) == {0: "a", 2: "c"}

    with pytest.raises(RuntimeError, match="fingerprint"):
        MODULE.CorpusStore(path, "different")


def test_shared_sqlite_bm25_build_is_cached_and_searchable(tmp_path: Path) -> None:
    texts = [
        "差旅 报销 审批 流程",
        "差旅 机票 预订",
        "缓存 会话 Redis",
        "年假 调休 政策",
        "文档 版本 更新",
    ]
    with _complete_store(tmp_path, texts) as store:
        path = tmp_path / "bm25.sqlite"
        metadata = tmp_path / "bm25.meta.json"
        built, cache_hit = MODULE._open_or_build_bm25(path, metadata, "fp", store)
        with built:
            hits = built.search(MODULE._tokenize("差旅 报销"), top_k=3)
        assert cache_hit is False
        assert hits[0].document_id == "d0"

        reopened, cache_hit = MODULE._open_or_build_bm25(path, metadata, "fp", store)
        with reopened:
            assert reopened.corpus_size == 5
        assert cache_hit is True


def test_float16_matrix_checkpoint_and_exact_dense_topk(tmp_path: Path) -> None:
    texts = ["甲", "乙", "丙"]
    with _complete_store(tmp_path, texts) as store:
        corpus = MODULE.ResumableFloat16Matrix(tmp_path / "corpus-vectors", 3, 2)
        corpus.write([0, 1, 2], [[1.0, 0.0], [0.8, 0.2], [0.0, 1.0]])
        corpus.flush()
        queries = MODULE.ResumableFloat16Matrix(tmp_path / "query-vectors", 2, 2)
        queries.write([0, 1], [[1.0, 0.0], [0.0, 1.0]])
        queries.flush()

        reopened = MODULE.ResumableFloat16Matrix(tmp_path / "corpus-vectors", 3, 2)
        assert reopened.completed == 3
        rankings = MODULE._exact_dense_topk(
            queries,
            reopened,
            store,
            top_k=2,
            block_size=2,
        )

    assert rankings == [["d0", "d1"], ["d2", "d1"]]


@pytest.mark.asyncio
async def test_embed_missing_checkpoints_only_successful_fake_batches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    class FakeClient:
        async def embed(self, texts: list[str]) -> list[list[float]]:
            calls.append(list(texts))
            return [[float(int(text) + 1), 1.0] for text in texts]

        async def close(self) -> None:
            return None

    monkeypatch.setattr(MODULE, "DashScopeEmbeddingClient", FakeClient)
    store = MODULE.ResumableFloat16Matrix(tmp_path / "embeddings", 5, 2)
    cache_hit, _ = await MODULE._embed_missing(
        ((index, str(index)) for index in range(5)),
        store,
        batch_size=2,
        concurrency=2,
        checkpoint_batches=1,
    )

    assert cache_hit is False
    assert store.complete
    assert sorted(len(batch) for batch in calls) == [1, 2, 2]

    calls.clear()
    cache_hit, seconds = await MODULE._embed_missing(
        ((index, str(index)) for index in range(5)),
        store,
        batch_size=2,
        concurrency=2,
    )
    assert cache_hit is True
    assert seconds == 0.0
    assert calls == []


@pytest.mark.asyncio
async def test_embedding_preflight_only_runs_for_missing_vectors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    class FakeClient:
        async def embed(self, texts: list[str]) -> list[list[float]]:
            calls.append(list(texts))
            return [[1.0, 0.0] for _ in texts]

        async def close(self) -> None:
            return None

    monkeypatch.setattr(MODULE, "DashScopeEmbeddingClient", FakeClient)
    queries = MODULE.ResumableFloat16Matrix(tmp_path / "preflight-query", 1, 2)
    corpus = MODULE.ResumableFloat16Matrix(tmp_path / "preflight-corpus", 2, 2)

    performed = await MODULE._embedding_preflight_if_needed(queries, corpus, "非空预检")
    assert performed is True
    assert calls == [["非空预检"]]
    # The probe response is never written into either resumable artifact.
    assert queries.completed == 0
    assert corpus.completed == 0

    queries.write([0], [[1.0, 0.0]])
    queries.flush()
    corpus.write([0, 1], [[1.0, 0.0], [0.0, 1.0]])
    corpus.flush()
    performed = await MODULE._embedding_preflight_if_needed(queries, corpus, "非空预检")
    assert performed is False
    assert calls == [["非空预检"]]


def test_dashscope_error_parser_handles_both_response_shapes_and_redacts_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(MODULE.settings, "DASHSCOPE_API_KEY", "super-secret-key")
    compatible = httpx.Response(
        400,
        json={
            "error": {
                "code": "Arrearage",
                "message": "balance missing for super-secret-key",
            },
            "request_id": "req-compatible",
        },
    )
    native = httpx.Response(
        403,
        json={"code": "Forbidden", "message": "denied", "request_id": "req-native"},
    )

    compatible_message = MODULE._dashscope_error_message(compatible)
    native_message = MODULE._dashscope_error_message(native)
    assert "code=Arrearage" in compatible_message
    assert "message=balance missing for [REDACTED]" in compatible_message
    assert "request_id=req-compatible" in compatible_message
    assert "super-secret-key" not in compatible_message
    assert "code=Forbidden" in native_message
    assert "request_id=req-native" in native_message


@pytest.mark.asyncio
async def test_embedding_non_429_4xx_fails_once_with_safe_provider_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(MODULE.settings, "DASHSCOPE_API_KEY", "do-not-leak")
    requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(
            400,
            json={
                "error": {
                    "code": "Arrearage",
                    "message": "account do-not-leak is in arrears",
                },
                "request_id": "req-400",
            },
            request=request,
        )

    client = MODULE.DashScopeEmbeddingClient()
    await client.client.aclose()
    client.client = httpx.AsyncClient(
        base_url="https://dashscope.test",
        transport=httpx.MockTransport(handler),
    )
    try:
        with pytest.raises(RuntimeError) as captured:
            await client.embed(["probe"])
    finally:
        await client.close()

    message = str(captured.value)
    assert requests == 1
    assert "code=Arrearage" in message
    assert "message=account [REDACTED] is in arrears" in message
    assert "request_id=req-400" in message
    assert "do-not-leak" not in message


@pytest.mark.asyncio
async def test_embedding_429_still_retries_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(MODULE.settings, "DASHSCOPE_API_KEY", "test-key")
    requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        if requests == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "0"},
                json={"code": "Throttling", "message": "slow down", "request_id": "req-429"},
                request=request,
            )
        return httpx.Response(
            200,
            json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]},
            request=request,
        )

    client = MODULE.DashScopeEmbeddingClient()
    await client.client.aclose()
    client.client = httpx.AsyncClient(
        base_url="https://dashscope.test",
        transport=httpx.MockTransport(handler),
    )
    try:
        vectors = await client.embed(["probe"])
    finally:
        await client.close()

    assert requests == 2
    assert vectors == [[1.0, 0.0]]


@pytest.mark.asyncio
async def test_rerank_non_429_4xx_also_fails_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(MODULE.settings, "DASHSCOPE_API_KEY", "test-key")
    requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(
            403,
            json={"code": "Forbidden", "message": "denied", "request_id": "rerank-403"},
            request=request,
        )

    client = MODULE.DashScopeRerankClient()
    await client.client.aclose()
    client.client = httpx.AsyncClient(
        base_url="https://dashscope.test",
        transport=httpx.MockTransport(handler),
    )
    try:
        with pytest.raises(RuntimeError, match="request_id=rerank-403"):
            await client.rerank("query", ["doc"], ["text"])
    finally:
        await client.close()
    assert requests == 1


def test_rrf_uses_project_zero_origin_and_dense_first_tie_policy() -> None:
    ranking = MODULE._rrf_order(
        ["dense-only", "shared", "dense-tail"],
        ["bm25-only", "shared", "bm25-tail"],
        output_k=5,
        rrf_k=60.0,
    )

    assert ranking[0] == "shared"
    # The two leg-specific rank-zero documents tie; dense was inserted first.
    assert ranking[1:3] == ["dense-only", "bm25-only"]


def test_metrics_and_paired_bootstrap_are_reproducible() -> None:
    cases = [
        MODULE.QueryCase("q1", "one", frozenset({"a"})),
        MODULE.QueryCase("q2", "two", frozenset({"b"})),
    ]
    baseline = {"q1": ["x", "a"], "q2": ["x", "b"]}
    candidate = {"q1": ["a", "x"], "q2": ["b", "x"]}
    baseline_aggregate, baseline_rows = MODULE._score_orders(cases, baseline, cutoffs=[1, 2])
    candidate_aggregate, candidate_rows = MODULE._score_orders(cases, candidate, cutoffs=[1, 2])

    first = MODULE._paired_bootstrap(baseline_rows, candidate_rows, samples=200, seed=42)
    second = MODULE._paired_bootstrap(baseline_rows, candidate_rows, samples=200, seed=42)

    assert baseline_aggregate["recall@2"] == 1.0
    assert candidate_aggregate["mrr@2"] == 1.0
    assert first == second
    assert first["mrr@2"]["mean_delta"] == 0.5


def test_retry_after_and_rerank_checkpoint_validation(tmp_path: Path) -> None:
    response = httpx.Response(429, headers={"Retry-After": "3.5"})
    assert MODULE._retry_after_seconds(response) == 3.5

    checkpoint = tmp_path / "rerank.jsonl"
    checkpoint.write_text(
        json.dumps({"query_id": "q", "ranking": ["b", "a"]}) + "\n",
        encoding="utf-8",
    )
    assert MODULE._load_rerank_checkpoint(checkpoint, {"q": ["a", "b"]}) == {
        "q": ["b", "a"]
    }

    checkpoint.write_text(
        json.dumps({"query_id": "q", "ranking": ["a"]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="does not match"):
        MODULE._load_rerank_checkpoint(checkpoint, {"q": ["a", "b"]})
