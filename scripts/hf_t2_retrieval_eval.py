"""Full-corpus, reproducible Chinese retrieval evaluation on T2Retrieval.

This evaluator is intentionally separate from the application's online stack:
it uses the exact 118,605-document ``mteb/T2Retrieval`` development corpus and
a deterministic 100-query sample, while mirroring the project's retrieval
policy:

    DashScope text-embedding-v4 top-20
      + jieba / BM25Okapi-semantics top-20
      -> RRF(k=60) top-20
      -> qwen3-rerank(first 16)
      -> Recall/MRR/NDCG@5 and @10

All expensive stages are resumable.  The three source Parquet files are pinned
to a commit and SHA-256 verified; the BM25 postings live in SQLite; normalized
embeddings are checkpointed as float16 memmaps plus completion bitmaps; and
remote rerank results are appended to JSONL after every successful query.

This is a full-corpus project benchmark, but not an official MTEB leaderboard
submission: it evaluates a seeded query sample, applies the project's text
cleanup/truncation, and uses the project's custom hybrid/rerank pipeline.

Example (the default command is the resume command too)::

    .venv/Scripts/python.exe scripts/hf_t2_retrieval_eval.py
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import html
import json
import math
import os
import random
import re
import sqlite3
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from copilot.application.evaluation.disk_bm25 import (  # noqa: E402
    SQLiteBM25Okapi,
)
from copilot.application.evaluation.metrics import (  # noqa: E402
    mrr_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
)
from copilot.config import settings  # noqa: E402
from copilot.infrastructure.textutils import tokenize_text as _tokenize  # noqa: E402

DATASET = "mteb/T2Retrieval"
REVISION = "921dd3af6e78d1ae7ee0368aa8d7eaee02c8f08e"
SPLIT = "dev"
EXPECTED_CORPUS_ROWS = 118_605
TEXT_CLEANUP_VERSION = "html_unescape_strip_tags_collapse_whitespace_v1"

# LFS object hashes at the pinned revision.  hf_hub_download verifies transport
# integrity; these checks additionally make the report independently auditable.
DATA_FILES: dict[str, tuple[str, str]] = {
    "corpus": (
        "corpus/dev-00000-of-00001.parquet",
        "8f0400530c6ba664e580e2ae7bb5ed41a908b8abc17c3b3934f42cc65992ac1e",
    ),
    "qrels": (
        "data/dev-00000-of-00001.parquet",
        "c4c6ffd715faf151e0832a26dfcf2d7ec1edc17d9620a9aa99e721cc2436d7d2",
    ),
    "queries": (
        "queries/dev-00000-of-00001.parquet",
        "186b4d0a13cc4d8339eccfc6d465d1b2d4d1f6572defa8d39f3c8da3b66b0210",
    ),
}

_TAG = re.compile(r"<[^>]+>")
_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
_SPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class DatasetPaths:
    """Verified local files and their content hashes."""

    corpus: Path
    qrels: Path
    queries: Path
    sha256: dict[str, str]


@dataclass(frozen=True)
class QueryCase:
    """One sampled query and its positive corpus judgments."""

    query_id: str
    query: str
    relevant_ids: frozenset[str]


@dataclass(frozen=True)
class CorpusRow:
    """One cleaned corpus row in immutable Parquet order."""

    index: int
    document_id: str
    text: str
    token_count: int
    original_chars: int
    truncated: bool


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _source_control_metadata(root: Path) -> dict[str, str | bool | None]:
    """Capture a safe Git snapshot without a shell or repository mutation."""
    base = ["git", "-C", str(root),]

    def run(*arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [*base, *arguments],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
            check=False,
            shell=False,
            stdin=subprocess.DEVNULL,
        )

    try:
        head_result = run("rev-parse", "--verify", "HEAD")
    except FileNotFoundError:
        return {"git_head": None, "dirty": None, "error": "git executable not found"}
    except subprocess.TimeoutExpired:
        return {"git_head": None, "dirty": None, "error": "git rev-parse timed out"}
    except OSError as exc:
        return {
            "git_head": None,
            "dirty": None,
            "error": f"git rev-parse failed: {type(exc).__name__}",
        }
    if head_result.returncode != 0:
        return {
            "git_head": None,
            "dirty": None,
            "error": f"git rev-parse exited {head_result.returncode}",
        }
    git_head = head_result.stdout.strip().lower()
    if re.fullmatch(r"[0-9a-f]{40,64}", git_head) is None:
        return {
            "git_head": None,
            "dirty": None,
            "error": "git rev-parse returned an invalid object id",
        }

    try:
        status_result = run("status", "--porcelain=v1", "--untracked-files=normal")
    except FileNotFoundError:
        return {"git_head": git_head, "dirty": None, "error": "git executable not found"}
    except subprocess.TimeoutExpired:
        return {"git_head": git_head, "dirty": None, "error": "git status timed out"}
    except OSError as exc:
        return {
            "git_head": git_head,
            "dirty": None,
            "error": f"git status failed: {type(exc).__name__}",
        }
    if status_result.returncode != 0:
        return {
            "git_head": git_head,
            "dirty": None,
            "error": f"git status exited {status_result.returncode}",
        }
    return {"git_head": git_head, "dirty": bool(status_result.stdout), "error": None}


def _evaluator_metadata(script_path: Path, root: Path) -> dict[str, str | None]:
    """Hash the evaluator loaded for this run; failures remain report data."""
    try:
        relative_path = script_path.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        relative_path = script_path.name
    try:
        digest = _sha256_file(script_path)
    except OSError as exc:
        return {
            "path": relative_path,
            "sha256": None,
            "error": f"evaluator hash failed: {type(exc).__name__}",
        }
    return {"path": relative_path, "sha256": digest, "error": None}


def _execution_metadata(
    root: Path = ROOT,
    script_path: Path | None = None,
) -> dict[str, dict[str, str | bool | None]]:
    """Best-effort provenance snapshot that can never affect evaluation IDs."""
    evaluator_path = script_path or Path(__file__).resolve()
    return {
        "source_control": _source_control_metadata(root),
        "evaluator": _evaluator_metadata(evaluator_path, root),
    }


def _clean_text(title: str, text: str, max_chars: int) -> tuple[str, int, bool]:
    """Apply the deterministic project-benchmark text normalization."""
    combined = f"{title}\n{text}" if title else text
    combined = html.unescape(combined)
    combined = _BR.sub("\n", combined)
    combined = _TAG.sub(" ", combined)
    combined = _SPACE.sub(" ", combined).strip()
    original_chars = len(combined)
    return combined[:max_chars], original_chars, original_chars > max_chars


def _download_dataset(cache_dir: Path) -> DatasetPaths:
    """Download exactly the three pinned Parquet files and verify SHA-256."""
    local_dir = cache_dir / "dataset" / REVISION
    local_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    hashes: dict[str, str] = {}
    for logical_name, (filename, expected_sha) in DATA_FILES.items():
        path = Path(
            hf_hub_download(
                repo_id=DATASET,
                filename=filename,
                repo_type="dataset",
                revision=REVISION,
                local_dir=local_dir,
            )
        )
        actual_sha = _sha256_file(path)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"SHA-256 mismatch for {filename}: expected {expected_sha}, got {actual_sha}"
            )
        paths[logical_name] = path
        hashes[logical_name] = actual_sha
    return DatasetPaths(
        corpus=paths["corpus"],
        qrels=paths["qrels"],
        queries=paths["queries"],
        sha256=hashes,
    )


def _select_query_cases(
    queries_path: Path,
    qrels_path: Path,
    *,
    query_count: int,
    seed: int,
) -> list[QueryCase]:
    """Sample judged queries deterministically from the pinned dev split."""
    query_table = pq.read_table(queries_path, columns=["_id", "text"])
    query_ids = query_table.column("_id").to_pylist()
    query_texts = query_table.column("text").to_pylist()
    query_by_id = {
        str(query_id): str(text or "")
        for query_id, text in zip(query_ids, query_texts, strict=True)
    }

    qrel_table = pq.read_table(qrels_path, columns=["query-id", "corpus-id", "score"])
    qrel_query_ids = qrel_table.column("query-id").to_pylist()
    qrel_document_ids = qrel_table.column("corpus-id").to_pylist()
    qrel_scores = qrel_table.column("score").to_pylist()
    relevant: dict[str, set[str]] = defaultdict(set)
    for query_id, document_id, score in zip(
        qrel_query_ids,
        qrel_document_ids,
        qrel_scores,
        strict=True,
    ):
        if int(score) > 0:
            relevant[str(query_id)].add(str(document_id))

    population = sorted(set(query_by_id).intersection(relevant))
    if query_count <= 0 or query_count > len(population):
        raise ValueError(
            f"query_count must be in [1, {len(population)}], got {query_count}"
        )
    sampled_ids = random.Random(seed).sample(population, query_count)
    return [
        QueryCase(
            query_id=query_id,
            query=query_by_id[query_id],
            relevant_ids=frozenset(relevant[query_id]),
        )
        for query_id in sampled_ids
    ]


def _iter_clean_corpus(
    path: Path,
    *,
    max_chars: int,
    batch_size: int = 512,
) -> Iterator[CorpusRow]:
    """Stream the full corpus without materializing it as Python objects."""
    index = 0
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(
        batch_size=batch_size,
        columns=["_id", "title", "text"],
    ):
        ids = batch.column(0).to_pylist()
        titles = batch.column(1).to_pylist()
        texts = batch.column(2).to_pylist()
        for document_id, title, text in zip(ids, titles, texts, strict=True):
            cleaned, original_chars, truncated = _clean_text(
                str(title or ""),
                str(text or ""),
                max_chars,
            )
            tokens = _tokenize(cleaned)
            yield CorpusRow(
                index=index,
                document_id=str(document_id),
                text=cleaned,
                token_count=len(tokens),
                original_chars=original_chars,
                truncated=truncated,
            )
            index += 1


class CorpusStore:
    """Resumable cleaned-text store shared by dense, BM25, and rerank stages."""

    def __init__(self, path: Path, fingerprint: str) -> None:
        self.path = path
        self.fingerprint = fingerprint
        path.parent.mkdir(parents=True, exist_ok=True)
        # Preprocessing runs in ``asyncio.to_thread`` so the CLI can keep
        # reporting progress while Parquet + jieba work is CPU-bound.  Access
        # remains strictly sequential even though it crosses that worker.
        self.connection = sqlite3.connect(
            path,
            timeout=120.0,
            check_same_thread=False,
        )
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.execute("PRAGMA temp_store=FILE")
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS documents (
                doc_index INTEGER PRIMARY KEY,
                document_id TEXT NOT NULL UNIQUE,
                text TEXT NOT NULL,
                doc_len INTEGER NOT NULL,
                original_chars INTEGER NOT NULL,
                truncated INTEGER NOT NULL
            );
            """
        )
        stored = self._meta("fingerprint")
        if stored is None:
            self._set_meta("fingerprint", fingerprint)
            self.connection.commit()
        elif stored != fingerprint:
            raise RuntimeError(f"corpus-store fingerprint mismatch: {path}")

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> CorpusStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _meta(self, key: str) -> str | None:
        row = self.connection.execute(
            "SELECT value FROM metadata WHERE key = ?", (key,)
        ).fetchone()
        return str(row[0]) if row else None

    def _set_meta(self, key: str, value: str | int) -> None:
        self.connection.execute(
            """
            INSERT INTO metadata(key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, str(value)),
        )

    @property
    def complete(self) -> bool:
        return self._meta("complete") == "1"

    @property
    def next_document_index(self) -> int:
        return int(self._meta("next_document_index") or 0)

    def add_rows(self, rows: Sequence[CorpusRow]) -> None:
        if not rows:
            return
        expected = self.next_document_index
        if rows[0].index != expected:
            raise RuntimeError(
                f"non-contiguous corpus checkpoint: expected {expected}, got {rows[0].index}"
            )
        with self.connection:
            self.connection.executemany(
                """
                INSERT INTO documents(
                    doc_index, document_id, text, doc_len, original_chars, truncated
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    (
                        row.index,
                        row.document_id,
                        row.text,
                        row.token_count,
                        row.original_chars,
                        int(row.truncated),
                    )
                    for row in rows
                ),
            )
            self._set_meta("next_document_index", rows[-1].index + 1)

    def finalize(self, expected_count: int) -> None:
        count = int(self.connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
        if count != expected_count:
            raise RuntimeError(f"expected {expected_count} corpus rows, stored {count}")
        with self.connection:
            self._set_meta("complete", 1)

    def iter_embedding_rows(self, fetch_size: int = 512) -> Iterator[tuple[int, str]]:
        cursor = self.connection.execute(
            "SELECT doc_index, text FROM documents ORDER BY doc_index"
        )
        while rows := cursor.fetchmany(fetch_size):
            yield from ((int(index), str(text)) for index, text in rows)

    def iter_bm25_documents(self, fetch_size: int = 512) -> Iterator[tuple[str, list[str]]]:
        cursor = self.connection.execute(
            "SELECT document_id, text FROM documents ORDER BY doc_index"
        )
        while rows := cursor.fetchmany(fetch_size):
            for document_id, text in rows:
                yield str(document_id), _tokenize(str(text))

    def document_ids(self, indices: Iterable[int]) -> dict[int, str]:
        unique = sorted(set(indices))
        out: dict[int, str] = {}
        for start in range(0, len(unique), 800):
            chunk = unique[start : start + 800]
            placeholders = ",".join("?" for _ in chunk)
            rows = self.connection.execute(
                f"SELECT doc_index, document_id FROM documents WHERE doc_index IN ({placeholders})",
                chunk,
            )
            out.update((int(index), str(document_id)) for index, document_id in rows)
        return out

    def document_texts(self, document_ids: Iterable[str]) -> dict[str, str]:
        unique = sorted(set(document_ids))
        out: dict[str, str] = {}
        for start in range(0, len(unique), 800):
            chunk = unique[start : start + 800]
            placeholders = ",".join("?" for _ in chunk)
            rows = self.connection.execute(
                f"SELECT document_id, text FROM documents WHERE document_id IN ({placeholders})",
                chunk,
            )
            out.update((str(document_id), str(text)) for document_id, text in rows)
        return out

    def stats(self) -> dict[str, int | float]:
        row = self.connection.execute(
            """
            SELECT COUNT(*), SUM(original_chars), SUM(LENGTH(text)), SUM(truncated),
                   MAX(original_chars), AVG(doc_len)
            FROM documents
            """
        ).fetchone()
        count = int(row[0] or 0)
        truncated = int(row[3] or 0)
        return {
            "corpus_documents": count,
            "original_characters": int(row[1] or 0),
            "cleaned_characters": int(row[2] or 0),
            "truncated_documents": truncated,
            "truncation_rate": round(truncated / count, 6) if count else 0.0,
            "max_original_document_characters": int(row[4] or 0),
            "average_document_tokens": round(float(row[5] or 0.0), 3),
        }


def _prepare_corpus_store(
    corpus_path: Path,
    store: CorpusStore,
    *,
    max_chars: int,
    checkpoint_rows: int = 250,
) -> bool:
    if store.complete:
        return True
    resume_at = store.next_document_index
    pending: list[CorpusRow] = []
    for row in _iter_clean_corpus(corpus_path, max_chars=max_chars):
        if row.index < resume_at:
            continue
        pending.append(row)
        if len(pending) >= checkpoint_rows:
            store.add_rows(pending)
            pending.clear()
            print(
                f"  preprocess checkpoint: {store.next_document_index:,}/{EXPECTED_CORPUS_ROWS:,}",
                flush=True,
            )
    store.add_rows(pending)
    store.finalize(EXPECTED_CORPUS_ROWS)
    return False


def _open_or_build_bm25(
    path: Path,
    metadata_path: Path,
    fingerprint: str,
    store: CorpusStore,
) -> tuple[SQLiteBM25Okapi, bool]:
    """Reuse an exact BM25 artifact, or atomically build it from the corpus store."""
    expected_count = int(store.stats()["corpus_documents"])
    if path.exists() or metadata_path.exists():
        if not path.exists() or not metadata_path.exists():
            raise RuntimeError("BM25 index/metadata artifact pair is incomplete")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("fingerprint") != fingerprint:
            raise RuntimeError("BM25 artifact fingerprint mismatch")
        index = SQLiteBM25Okapi(path)
        if (
            index.corpus_size != expected_count
            or int(metadata.get("corpus_size", -1)) != expected_count
        ):
            index.close()
            raise RuntimeError("BM25 artifact has an unexpected corpus size")
        return index, True

    index = SQLiteBM25Okapi.build(path, store.iter_bm25_documents())
    temporary = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            {
                "fingerprint": fingerprint,
                "corpus_size": index.corpus_size,
                "created_at": datetime.now(UTC).isoformat(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    os.replace(temporary, metadata_path)
    return index, False


class ResumableFloat16Matrix:
    """Float16 memmap plus a byte-per-row durable completion bitmap."""

    def __init__(self, prefix: Path, rows: int, dimensions: int) -> None:
        self.prefix = prefix
        self.rows = rows
        self.dimensions = dimensions
        prefix.parent.mkdir(parents=True, exist_ok=True)
        self.data_path = prefix.with_suffix(".f16")
        self.done_path = prefix.with_suffix(".done.u8")
        expected_data_bytes = rows * dimensions * np.dtype(np.float16).itemsize
        expected_done_bytes = rows * np.dtype(np.uint8).itemsize

        if self.data_path.exists() and self.data_path.stat().st_size != expected_data_bytes:
            raise RuntimeError(f"invalid memmap size: {self.data_path}")
        if self.done_path.exists() and self.done_path.stat().st_size != expected_done_bytes:
            raise RuntimeError(f"invalid completion bitmap size: {self.done_path}")

        data_mode = "r+" if self.data_path.exists() else "w+"
        done_mode = "r+" if self.done_path.exists() else "w+"
        self.data = np.memmap(
            self.data_path,
            dtype=np.float16,
            mode=data_mode,
            shape=(rows, dimensions),
        )
        self.done = np.memmap(
            self.done_path,
            dtype=np.uint8,
            mode=done_mode,
            shape=(rows,),
        )
        if done_mode == "w+":
            self.done[:] = 0
            self.done.flush()
        self._pending_done: set[int] = set()

    @property
    def completed(self) -> int:
        return int(np.count_nonzero(self.done))

    @property
    def complete(self) -> bool:
        return self.completed == self.rows

    def write(self, indices: Sequence[int], vectors: Sequence[Sequence[float]]) -> None:
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.shape != (len(indices), self.dimensions):
            raise RuntimeError(
                f"embedding shape mismatch: expected {(len(indices), self.dimensions)}, got {matrix.shape}"
            )
        if not np.isfinite(matrix).all():
            raise RuntimeError("embedding response contains NaN/Inf")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if np.any(norms <= 1e-12):
            raise RuntimeError("embedding response contains a zero vector")
        matrix /= norms
        self.data[np.asarray(indices, dtype=np.int64)] = matrix.astype(np.float16)
        self._pending_done.update(indices)

    def flush(self) -> None:
        # Do not even dirty the validity mmap until the corresponding data mmap
        # is durably flushed.  A crash can therefore only cause completed data
        # to be recomputed, never a false completion bit.
        self.data.flush()
        if self._pending_done:
            pending = np.fromiter(self._pending_done, dtype=np.int64)
            self.done[pending] = 1
            self.done.flush()
            self._pending_done.clear()


def _retry_after_seconds(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
            now = datetime.now(retry_at.tzinfo or UTC)
            return max(0.0, (retry_at - now).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def _safe_dashscope_field(value: object, *, limit: int = 500) -> str:
    """Render one provider error field without ever echoing the API key."""
    if value is None:
        return "unknown"
    # Provider fields should be scalar.  Avoid dumping an unexpected nested
    # body, which could contain request headers or submitted text.
    text = (
        str(value)
        if isinstance(value, (str, int, float, bool))
        else f"<{type(value).__name__}>"
    )
    api_key = str(settings.DASHSCOPE_API_KEY or "")
    if api_key:
        text = text.replace(api_key, "[REDACTED]")
    return _SPACE.sub(" ", text).strip()[:limit] or "unknown"


def _dashscope_error_message(response: httpx.Response) -> str:
    """Safely extract only code/message/request_id from a DashScope failure."""
    payload: object = None
    with suppress(TypeError, ValueError):
        payload = response.json()

    code: object = None
    message: object = None
    request_id: object = None
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            code = error.get("code") or error.get("type")
            message = error.get("message")
            request_id = error.get("request_id")
        code = code or payload.get("code")
        message = message or payload.get("message")
        request_id = request_id or payload.get("request_id") or payload.get("requestId")
    request_id = (
        request_id
        or response.headers.get("x-request-id")
        or response.headers.get("x-acs-request-id")
        or response.headers.get("x-dashscope-request-id")
    )
    return (
        f"DashScope HTTP {response.status_code}: "
        f"code={_safe_dashscope_field(code)}; "
        f"message={_safe_dashscope_field(message)}; "
        f"request_id={_safe_dashscope_field(request_id)}"
    )


class DashScopeEmbeddingClient:
    """Concurrent, retrying client for the project's embedding endpoint."""

    def __init__(self, timeout: float = 90.0) -> None:
        self.client = httpx.AsyncClient(
            base_url=settings.DASHSCOPE_BASE_URL.rstrip("/"),
            timeout=timeout,
            trust_env=False,
        )

    async def close(self) -> None:
        await self.client.aclose()

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if len(texts) > 10:
            raise ValueError("DashScope text-embedding-v4 accepts at most 10 texts per request")
        payload = {
            "model": settings.DASHSCOPE_EMBEDDING_MODEL,
            "input": list(texts),
            "dimensions": settings.DASHSCOPE_EMBEDDING_DIMENSIONS,
            "encoding_format": "float",
        }
        response: httpx.Response | None = None
        last_error = "unknown"
        for attempt in range(8):
            try:
                response = await self.client.post(
                    "/embeddings",
                    headers={"Authorization": f"Bearer {settings.DASHSCOPE_API_KEY}"},
                    json=payload,
                )
                if response.status_code < 400:
                    data = sorted(response.json()["data"], key=lambda item: item["index"])
                    return [item["embedding"] for item in data]
                last_error = _dashscope_error_message(response)
                # Authentication, quota/arrearage, validation and all other
                # non-429 client errors are deterministic.  Retrying them only
                # wastes time and hides the useful provider error body.
                if 400 <= response.status_code < 500 and response.status_code != 429:
                    raise RuntimeError(last_error)
                if attempt == 7:
                    break
                retry_after = _retry_after_seconds(response)
                delay = retry_after if retry_after is not None else min(30.0, 0.5 * 2**attempt)
                delay += random.SystemRandom().uniform(0.0, min(1.0, delay * 0.2))
                await asyncio.sleep(delay)
            except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
                last_error = _safe_dashscope_field(
                    f"{type(exc).__name__}: {exc}"
                )
                if attempt == 7:
                    break
                await asyncio.sleep(min(30.0, 0.5 * 2**attempt) + random.random() * 0.25)
        status = response.status_code if response is not None else "network"
        raise RuntimeError(f"DashScope embedding batch failed after retries ({status}): {last_error}")


async def _embedding_preflight_if_needed(
    query_store: ResumableFloat16Matrix,
    corpus_store: ResumableFloat16Matrix,
    probe_text: str,
) -> bool:
    """Probe billing/auth once before a resumable embedding run.

    The returned vector is deliberately discarded: preflight must not mutate
    either completion bitmap, cached vectors, or the run fingerprint.
    """
    if query_store.complete and corpus_store.complete:
        return False
    if not probe_text.strip():
        raise ValueError("embedding preflight requires non-empty text")
    if query_store.dimensions != corpus_store.dimensions:
        raise RuntimeError("query/corpus embedding dimensions differ")

    client = DashScopeEmbeddingClient()
    try:
        vectors = await client.embed([probe_text])
    finally:
        await client.close()
    matrix = np.asarray(vectors, dtype=np.float32)
    expected_shape = (1, query_store.dimensions)
    if matrix.shape != expected_shape or not np.isfinite(matrix).all():
        raise RuntimeError(
            f"embedding preflight returned invalid shape/data: expected {expected_shape}, got {matrix.shape}"
        )
    if float(np.linalg.norm(matrix[0])) <= 1e-12:
        raise RuntimeError("embedding preflight returned a zero vector")
    print("  DashScope embedding preflight: ok", flush=True)
    return True


async def _embed_missing(
    rows: Iterable[tuple[int, str]],
    store: ResumableFloat16Matrix,
    *,
    batch_size: int,
    concurrency: int,
    checkpoint_batches: int = 20,
) -> tuple[bool, float]:
    """Embed missing rows concurrently; checkpoint only successful batches."""
    if batch_size <= 0 or batch_size > 10:
        raise ValueError("embedding batch_size must be in [1, 10]")
    if concurrency <= 0:
        raise ValueError("embedding concurrency must be positive")
    cache_hit = store.complete
    if cache_hit:
        return True, 0.0
    started = time.perf_counter()
    client = DashScopeEmbeddingClient()
    pending: set[asyncio.Task[tuple[list[int], list[list[float]]]]] = set()
    completed_batches = 0

    async def request(indices: list[int], texts: list[str]) -> tuple[list[int], list[list[float]]]:
        vectors = await client.embed(texts)
        if len(vectors) != len(indices):
            raise RuntimeError(
                f"embedding backend returned {len(vectors)} vectors for {len(indices)} inputs"
            )
        return indices, vectors

    async def consume_done(done: set[asyncio.Task[tuple[list[int], list[list[float]]]]]) -> None:
        nonlocal completed_batches
        for task in done:
            indices, vectors = await task
            store.write(indices, vectors)
            completed_batches += 1
            if completed_batches % checkpoint_batches == 0:
                store.flush()
                print(f"  embedding checkpoint: {store.completed:,}/{store.rows:,}", flush=True)

    batch_indices: list[int] = []
    batch_texts: list[str] = []
    try:
        for index, text in rows:
            if store.done[index]:
                continue
            batch_indices.append(index)
            batch_texts.append(text)
            if len(batch_indices) < batch_size:
                continue
            pending.add(asyncio.create_task(request(batch_indices, batch_texts)))
            batch_indices, batch_texts = [], []
            if len(pending) >= concurrency:
                done, pending = await asyncio.wait(
                    pending,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                await consume_done(done)
        if batch_indices:
            pending.add(asyncio.create_task(request(batch_indices, batch_texts)))
        while pending:
            done, pending = await asyncio.wait(
                pending,
                return_when=asyncio.FIRST_COMPLETED,
            )
            await consume_done(done)
    except BaseException:
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        store.flush()
        raise
    finally:
        await client.close()
    store.flush()
    if not store.complete:
        raise RuntimeError(f"embedding checkpoint incomplete: {store.completed}/{store.rows}")
    return cache_hit, time.perf_counter() - started


def _exact_dense_topk(
    query_store: ResumableFloat16Matrix,
    corpus_store: ResumableFloat16Matrix,
    document_store: CorpusStore,
    *,
    top_k: int,
    block_size: int = 4096,
) -> list[list[str]]:
    """Brute-force cosine top-k over every corpus vector (no ANN/index loss)."""
    if not query_store.complete or not corpus_store.complete:
        raise RuntimeError("cannot score incomplete embedding memmaps")
    queries = np.asarray(query_store.data, dtype=np.float32)
    queries /= np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12)
    query_count = queries.shape[0]
    best_scores = np.full((query_count, top_k), -np.inf, dtype=np.float32)
    best_indices = np.full((query_count, top_k), -1, dtype=np.int64)

    for start in range(0, corpus_store.rows, block_size):
        stop = min(start + block_size, corpus_store.rows)
        corpus = np.asarray(corpus_store.data[start:stop], dtype=np.float32)
        corpus /= np.maximum(np.linalg.norm(corpus, axis=1, keepdims=True), 1e-12)
        scores = queries @ corpus.T
        block_indices = np.arange(start, stop, dtype=np.int64)
        for query_index in range(query_count):
            candidate_scores = np.concatenate((best_scores[query_index], scores[query_index]))
            candidate_indices = np.concatenate((best_indices[query_index], block_indices))
            valid = candidate_indices >= 0
            candidate_scores = candidate_scores[valid]
            candidate_indices = candidate_indices[valid]
            order = np.lexsort((candidate_indices, -candidate_scores))[:top_k]
            selected_count = len(order)
            best_scores[query_index, :selected_count] = candidate_scores[order]
            best_indices[query_index, :selected_count] = candidate_indices[order]
        if stop % (block_size * 5) == 0 or stop == corpus_store.rows:
            print(f"  dense exact scan: {stop:,}/{corpus_store.rows:,}", flush=True)

    flat_indices = [int(value) for value in best_indices.ravel() if value >= 0]
    ids_by_index = document_store.document_ids(flat_indices)
    return [
        [ids_by_index[int(value)] for value in row if value >= 0]
        for row in best_indices
    ]


def _rrf_order(
    dense: Sequence[str],
    bm25: Sequence[str],
    *,
    output_k: int,
    rrf_k: float = 60.0,
) -> list[str]:
    """Mirror the project's zero-origin LlamaIndex-style RRF implementation."""
    scores: dict[str, float] = {}
    for ranking in (dense, bm25):
        seen: set[str] = set()
        for rank, document_id in enumerate(ranking):
            if document_id in seen:
                continue
            seen.add(document_id)
            scores[document_id] = scores.get(document_id, 0.0) + 1.0 / (rrf_k + rank)
    # dict insertion order + stable sorted reproduces the online implementation
    # tie policy: first appearance (dense leg is inserted first) wins.
    return sorted(scores, key=scores.__getitem__, reverse=True)[:output_k]


class DashScopeRerankClient:
    """Retrying qwen3-rerank client shared across sampled queries."""

    def __init__(self, timeout: float = 90.0) -> None:
        self.client = httpx.AsyncClient(
            base_url=settings.DASHSCOPE_RERANK_BASE_URL.rstrip("/"),
            timeout=timeout,
            trust_env=False,
        )

    async def close(self) -> None:
        await self.client.aclose()

    async def rerank(self, query: str, ids: Sequence[str], texts: Sequence[str]) -> list[str]:
        response: httpx.Response | None = None
        last_error = "unknown"
        for attempt in range(8):
            try:
                response = await self.client.post(
                    "/api/v1/services/rerank/text-rerank/text-rerank",
                    headers={
                        "Authorization": f"Bearer {settings.DASHSCOPE_API_KEY}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": settings.DASHSCOPE_RERANK_MODEL,
                        "input": {"query": query, "documents": list(texts)},
                        "parameters": {"return_documents": False, "top_n": len(ids)},
                    },
                )
                if response.status_code < 400:
                    results = response.json()["output"]["results"]
                    ranked = [str(ids[int(item["index"])]) for item in results]
                    if len(ranked) != len(ids) or set(ranked) != set(ids):
                        raise RuntimeError("reranker lost or duplicated candidates")
                    return ranked
                last_error = _dashscope_error_message(response)
                if 400 <= response.status_code < 500 and response.status_code != 429:
                    raise RuntimeError(last_error)
                if attempt == 7:
                    break
                retry_after = _retry_after_seconds(response)
                delay = retry_after if retry_after is not None else min(30.0, 0.5 * 2**attempt)
                delay += random.SystemRandom().uniform(0.0, min(1.0, delay * 0.2))
                await asyncio.sleep(delay)
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
                last_error = _safe_dashscope_field(
                    f"{type(exc).__name__}: {exc}"
                )
                if attempt == 7:
                    break
                await asyncio.sleep(min(30.0, 0.5 * 2**attempt) + random.random() * 0.25)
        status = response.status_code if response is not None else "network"
        raise RuntimeError(f"DashScope rerank failed after retries ({status}): {last_error}")


def _load_rerank_checkpoint(path: Path, expected: dict[str, list[str]]) -> dict[str, list[str]]:
    completed: dict[str, list[str]] = {}
    if not path.exists():
        return completed
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            query_id = str(item["query_id"])
            ranking = [str(value) for value in item["ranking"]]
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"invalid rerank checkpoint line {line_number}: {exc}") from exc
        candidates = expected.get(query_id)
        if candidates is None or len(ranking) != len(candidates) or set(ranking) != set(candidates):
            raise RuntimeError(f"rerank checkpoint does not match candidates for {query_id}")
        completed[query_id] = ranking
    return completed


async def _rerank_with_checkpoint(
    cases: Sequence[QueryCase],
    candidate_orders: dict[str, list[str]],
    document_store: CorpusStore,
    checkpoint_path: Path,
    *,
    candidate_limit: int,
    concurrency: int,
) -> tuple[dict[str, list[str]], list[float], bool]:
    expected = {
        case.query_id: candidate_orders[case.query_id][:candidate_limit]
        for case in cases
    }
    completed = _load_rerank_checkpoint(checkpoint_path, expected)
    cache_hit = len(completed) == len(cases)
    if cache_hit:
        return completed, [], True

    all_ids = {document_id for ids in expected.values() for document_id in ids}
    texts = document_store.document_texts(all_ids)
    if set(texts) != all_ids:
        raise RuntimeError(f"missing {len(all_ids - texts.keys())} rerank candidate texts")
    case_by_id = {case.query_id: case for case in cases}
    semaphore = asyncio.Semaphore(concurrency)
    client = DashScopeRerankClient()
    latencies: list[float] = []

    async def run(query_id: str) -> tuple[str, list[str], float]:
        case = case_by_id[query_id]
        ids = expected[query_id]
        async with semaphore:
            started = time.perf_counter()
            ranking = await client.rerank(
                case.query,
                ids,
                [texts[document_id] for document_id in ids],
            )
            return query_id, ranking, (time.perf_counter() - started) * 1000

    tasks = [
        asyncio.create_task(run(case.query_id))
        for case in cases
        if case.query_id not in completed
    ]
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with checkpoint_path.open("a", encoding="utf-8") as stream:
            for task in asyncio.as_completed(tasks):
                query_id, ranking, latency_ms = await task
                completed[query_id] = ranking
                latencies.append(latency_ms)
                stream.write(_canonical_json({"query_id": query_id, "ranking": ranking}) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                print(
                    f"  rerank checkpoint: {len(completed):,}/{len(cases):,}",
                    flush=True,
                )
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    finally:
        await client.close()
    return completed, latencies, False


def _score_orders(
    cases: Sequence[QueryCase],
    orders: dict[str, list[str]],
    *,
    cutoffs: Sequence[int],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    unique_cutoffs = sorted(set(cutoffs))
    if not unique_cutoffs or unique_cutoffs[0] <= 0:
        raise ValueError("metric cutoffs must be positive")
    per_query: dict[str, dict[str, float]] = {}
    for case in cases:
        ranking = orders[case.query_id]
        relevant = list(case.relevant_ids)
        row: dict[str, float] = {}
        for k in unique_cutoffs:
            row.update(
                {
                    f"recall@{k}": recall_at_k(ranking, relevant, k),
                    f"mrr@{k}": mrr_at_k(ranking, relevant, k),
                    f"ndcg@{k}": ndcg_at_k(ranking, relevant, k),
                }
            )
        per_query[case.query_id] = row
    aggregate = {
        metric: round(statistics.fmean(row[metric] for row in per_query.values()), 6)
        for metric in next(iter(per_query.values()))
    }
    return aggregate, per_query


def _paired_bootstrap(
    baseline: dict[str, dict[str, float]],
    candidate: dict[str, dict[str, float]],
    *,
    samples: int = 5000,
    seed: int = 42,
) -> dict[str, dict[str, float | int | list[float]]]:
    """Query-paired non-parametric bootstrap confidence intervals."""
    if baseline.keys() != candidate.keys() or not baseline:
        raise ValueError("paired bootstrap requires identical non-empty query sets")
    query_ids = list(baseline)
    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, float | int | list[float]]] = {}
    for metric in next(iter(baseline.values())):
        deltas = np.asarray(
            [candidate[query_id][metric] - baseline[query_id][metric] for query_id in query_ids],
            dtype=np.float64,
        )
        bootstrap_means = rng.choice(
            deltas,
            size=(samples, len(deltas)),
            replace=True,
        ).mean(axis=1)
        out[metric] = {
            "mean_delta": round(float(deltas.mean()), 6),
            "bootstrap_95ci": [
                round(float(np.percentile(bootstrap_means, 2.5)), 6),
                round(float(np.percentile(bootstrap_means, 97.5)), 6),
            ],
            "wins": int(np.count_nonzero(deltas > 1e-12)),
            "losses": int(np.count_nonzero(deltas < -1e-12)),
            "ties": int(np.count_nonzero(np.abs(deltas) <= 1e-12)),
            "bootstrap_samples": samples,
            "bootstrap_seed": seed,
        }
    return out


def _save_rankings(path: Path, rankings: dict[str, list[str]]) -> None:
    path.write_text(_canonical_json(rankings), encoding="utf-8")


def _load_rankings(path: Path, query_ids: Sequence[str], top_k: int) -> dict[str, list[str]] | None:
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        rankings = {str(key): [str(item) for item in items] for key, items in value.items()}
    except (AttributeError, TypeError, ValueError, json.JSONDecodeError):
        return None
    if set(rankings) != set(query_ids) or any(len(items) > top_k for items in rankings.values()):
        return None
    return rankings


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-doc-chars", type=int, default=1600)
    parser.add_argument("--metric-k", type=int, default=5)
    parser.add_argument("--secondary-metric-k", type=int, default=10)
    parser.add_argument("--dense-leg-k", type=int, default=20)
    parser.add_argument("--bm25-leg-k", type=int, default=20)
    parser.add_argument("--rrf-output-k", type=int, default=20)
    parser.add_argument("--rrf-k", type=float, default=60.0)
    parser.add_argument("--rerank-candidates", type=int, default=16)
    parser.add_argument("--embedding-batch-size", type=int, default=10)
    parser.add_argument("--embedding-concurrency", type=int, default=20)
    parser.add_argument("--rerank-concurrency", type=int, default=4)
    parser.add_argument("--dense-block-size", type=int, default=4096)
    parser.add_argument("--skip-rerank", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "runs" / "hf_cache" / "t2_retrieval")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    positive_names = (
        "query_count",
        "max_doc_chars",
        "metric_k",
        "secondary_metric_k",
        "dense_leg_k",
        "bm25_leg_k",
        "rrf_output_k",
        "rerank_candidates",
        "embedding_batch_size",
        "embedding_concurrency",
        "rerank_concurrency",
        "dense_block_size",
    )
    for name in positive_names:
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.embedding_batch_size > 10:
        raise ValueError("--embedding-batch-size cannot exceed DashScope's limit of 10")
    if max(args.metric_k, args.secondary_metric_k) > min(
        args.dense_leg_k,
        args.rrf_output_k,
        args.rerank_candidates,
    ):
        raise ValueError("metric cutoffs must fit every evaluated strategy")
    if args.rerank_candidates > args.rrf_output_k:
        raise ValueError("rerank candidate count cannot exceed RRF output count")
    if settings.EMBEDDING_PROVIDER != "dashscope":
        raise RuntimeError("full public evaluator requires EMBEDDING_PROVIDER=dashscope")
    if not args.skip_rerank and settings.RERANK_PROVIDER != "dashscope":
        raise RuntimeError("full public evaluator requires RERANK_PROVIDER=dashscope")
    if not settings.DASHSCOPE_API_KEY:
        raise RuntimeError("DASHSCOPE_API_KEY is required")


async def _main(args: argparse.Namespace) -> Path:
    _validate_args(args)
    overall_started = time.perf_counter()
    timings: dict[str, float] = {}
    # Snapshot the executing source before this long-running evaluation.  It
    # is report-only metadata: deliberately excluded from run_configuration,
    # run_fingerprint, artifact paths and every cache key.
    execution_metadata = await asyncio.to_thread(_execution_metadata)

    print(f"Downloading/verifying {DATASET}@{REVISION[:12]} ...", flush=True)
    started = time.perf_counter()
    dataset = await asyncio.to_thread(_download_dataset, args.cache_dir)
    timings["download_and_sha256_seconds"] = time.perf_counter() - started
    data_fingerprint = _sha256_bytes(
        _canonical_json(
            {"dataset": DATASET, "revision": REVISION, "files": dataset.sha256}
        ).encode("utf-8")
    )

    cases = _select_query_cases(
        dataset.queries,
        dataset.qrels,
        query_count=args.query_count,
        seed=args.seed,
    )
    sample_payload = [
        {
            "query_id": case.query_id,
            "query": case.query,
            "relevant_ids": sorted(case.relevant_ids),
        }
        for case in cases
    ]
    sample_fingerprint = _sha256_bytes(_canonical_json(sample_payload).encode("utf-8"))
    run_configuration = {
        "data_fingerprint": data_fingerprint,
        "sample_fingerprint": sample_fingerprint,
        "query_count": args.query_count,
        "seed": args.seed,
        "text_cleanup": TEXT_CLEANUP_VERSION,
        "max_doc_chars": args.max_doc_chars,
        "embedding_model": settings.DASHSCOPE_EMBEDDING_MODEL,
        "embedding_dimensions": settings.DASHSCOPE_EMBEDDING_DIMENSIONS,
        "dense_leg_k": args.dense_leg_k,
        "bm25_leg_k": args.bm25_leg_k,
        "rrf_output_k": args.rrf_output_k,
        "rrf_k": args.rrf_k,
        "rrf_rank_origin": 0,
        "rerank_model": None if args.skip_rerank else settings.DASHSCOPE_RERANK_MODEL,
        "rerank_candidates": args.rerank_candidates,
        "metric_k": args.metric_k,
        "secondary_metric_k": args.secondary_metric_k,
    }
    run_fingerprint = _sha256_bytes(_canonical_json(run_configuration).encode("utf-8"))
    artifact_dir = args.cache_dir / "artifacts" / run_fingerprint[:20]
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "configuration.json").write_text(
        json.dumps(run_configuration, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    bm25_fingerprint = _sha256_bytes(
        _canonical_json(
            {
                "data_fingerprint": data_fingerprint,
                "max_doc_chars": args.max_doc_chars,
                "text_cleanup": TEXT_CLEANUP_VERSION,
                "tokenizer": "copilot.infrastructure.llamaindex.bm25._tokenize",
                "rank_bm25_version": "0.2.2",
            }
        ).encode("utf-8")
    )
    with ExitStack() as stack:
        document_store = stack.enter_context(
            CorpusStore(artifact_dir / "corpus_store.sqlite3", bm25_fingerprint)
        )
        started = time.perf_counter()
        corpus_store_cache_hit = await asyncio.to_thread(
            _prepare_corpus_store,
            dataset.corpus,
            document_store,
            max_chars=args.max_doc_chars,
        )
        timings["corpus_preprocess_seconds"] = time.perf_counter() - started
        corpus_stats = document_store.stats()

        started = time.perf_counter()
        bm25_index, bm25_cache_hit = _open_or_build_bm25(
            artifact_dir / "corpus_bm25.sqlite3",
            artifact_dir / "corpus_bm25.metadata.json",
            bm25_fingerprint,
            document_store,
        )
        stack.enter_context(bm25_index)
        timings["bm25_index_seconds"] = time.perf_counter() - started

        dimensions = settings.DASHSCOPE_EMBEDDING_DIMENSIONS
        corpus_store = ResumableFloat16Matrix(
            artifact_dir / "corpus_embeddings",
            EXPECTED_CORPUS_ROWS,
            dimensions,
        )
        query_store = ResumableFloat16Matrix(
            artifact_dir / "query_embeddings",
            len(cases),
            dimensions,
        )
        probe_text = next(
            (case.query for case in cases if case.query.strip()),
            "企业知识检索预检",
        )
        started = time.perf_counter()
        embedding_preflight_performed = await _embedding_preflight_if_needed(
            query_store,
            corpus_store,
            probe_text,
        )
        timings["embedding_preflight_seconds"] = time.perf_counter() - started
        query_rows = ((position, case.query) for position, case in enumerate(cases))
        query_embedding_cache_hit, query_embedding_seconds = await _embed_missing(
            query_rows,
            query_store,
            batch_size=args.embedding_batch_size,
            concurrency=min(args.embedding_concurrency, math.ceil(len(cases) / args.embedding_batch_size)),
        )
        corpus_embedding_cache_hit, corpus_embedding_seconds = await _embed_missing(
            document_store.iter_embedding_rows(),
            corpus_store,
            batch_size=args.embedding_batch_size,
            concurrency=args.embedding_concurrency,
        )
        timings["query_embedding_seconds"] = query_embedding_seconds
        timings["corpus_embedding_seconds"] = corpus_embedding_seconds

        query_ids = [case.query_id for case in cases]
        dense_path = artifact_dir / "dense_top20.json"
        dense_orders = _load_rankings(dense_path, query_ids, args.dense_leg_k)
        dense_cache_hit = dense_orders is not None
        started = time.perf_counter()
        if dense_orders is None:
            dense_rankings = await asyncio.to_thread(
                _exact_dense_topk,
                query_store,
                corpus_store,
                document_store,
                top_k=args.dense_leg_k,
                block_size=args.dense_block_size,
            )
            dense_orders = dict(zip(query_ids, dense_rankings, strict=True))
            _save_rankings(dense_path, dense_orders)
        timings["dense_exact_scoring_seconds"] = time.perf_counter() - started

        bm25_path = artifact_dir / "bm25_top20.json"
        bm25_orders = _load_rankings(bm25_path, query_ids, args.bm25_leg_k)
        bm25_ranking_cache_hit = bm25_orders is not None
        started = time.perf_counter()
        if bm25_orders is None:
            bm25_orders = {}
            for number, case in enumerate(cases, start=1):
                hits = bm25_index.search(
                    _tokenize(case.query),
                    args.bm25_leg_k,
                    positive_only=True,
                )
                bm25_orders[case.query_id] = [hit.document_id for hit in hits]
                if number % 10 == 0:
                    print(f"  BM25 queries: {number}/{len(cases)}", flush=True)
            _save_rankings(bm25_path, bm25_orders)
        timings["bm25_scoring_seconds"] = time.perf_counter() - started

        rrf_orders = {
            case.query_id: _rrf_order(
                dense_orders[case.query_id],
                bm25_orders[case.query_id],
                output_k=args.rrf_output_k,
                rrf_k=args.rrf_k,
            )
            for case in cases
        }
        strategies: dict[str, dict[str, list[str]]] = {
            "dense_only": dense_orders,
            "bm25_only": bm25_orders,
            "hybrid_rrf": rrf_orders,
        }
        rerank_latencies: list[float] = []
        rerank_cache_hit = False
        timings["rerank_seconds"] = 0.0
        if not args.skip_rerank:
            started = time.perf_counter()
            reranked, rerank_latencies, rerank_cache_hit = await _rerank_with_checkpoint(
                cases,
                rrf_orders,
                document_store,
                artifact_dir / "qwen3_rerank.jsonl",
                candidate_limit=args.rerank_candidates,
                concurrency=args.rerank_concurrency,
            )
            timings["rerank_seconds"] = time.perf_counter() - started
            strategies["hybrid_rrf_qwen3_rerank"] = reranked

    metrics: dict[str, dict[str, float]] = {}
    per_query: dict[str, dict[str, dict[str, float]]] = {}
    for strategy, orders in strategies.items():
        aggregate, details = _score_orders(
            cases,
            orders,
            cutoffs=[args.metric_k, args.secondary_metric_k],
        )
        metrics[strategy] = aggregate
        per_query[strategy] = details

    comparisons = {
        "dense_only_to_hybrid_rrf": _paired_bootstrap(
            per_query["dense_only"], per_query["hybrid_rrf"]
        )
    }
    if "hybrid_rrf_qwen3_rerank" in per_query:
        comparisons["dense_only_to_hybrid_rrf_qwen3_rerank"] = _paired_bootstrap(
            per_query["dense_only"], per_query["hybrid_rrf_qwen3_rerank"]
        )
        comparisons["hybrid_rrf_to_hybrid_rrf_qwen3_rerank"] = _paired_bootstrap(
            per_query["hybrid_rrf"], per_query["hybrid_rrf_qwen3_rerank"]
        )

    now = datetime.now(UTC)
    output = args.output or ROOT / "runs" / "public_eval" / f"t2-retrieval-{now:%Y%m%dT%H%M%SZ}.json"
    timings["total_seconds"] = time.perf_counter() - overall_started
    relevant_counts = [len(case.relevant_ids) for case in cases]
    report = {
        "schema_version": 1,
        "created_at": now.isoformat(),
        "source_control": execution_metadata["source_control"],
        "evaluator": execution_metadata["evaluator"],
        "evaluation_scope": "full_118605_corpus_seeded_100_query_project_benchmark_not_official_mteb_submission",
        "dataset": {
            "name": DATASET,
            "split": SPLIT,
            "revision": REVISION,
            "license": "apache-2.0",
            "annotation": "human-annotated per dataset card",
            "files_sha256": dataset.sha256,
            "data_fingerprint_sha256": data_fingerprint,
            "query_population": 22_812,
            "selection": "sorted_eligible_query_ids_then_python_random_sample_without_replacement",
            "selection_seed": args.seed,
            "sample_query_count": len(cases),
            "sample_fingerprint_sha256": sample_fingerprint,
            "average_relevant_documents": round(statistics.fmean(relevant_counts), 4),
            "min_relevant_documents": min(relevant_counts),
            "max_relevant_documents": max(relevant_counts),
            **corpus_stats,
        },
        "configuration": {
            **run_configuration,
            "run_fingerprint_sha256": run_fingerprint,
            "embedding_provider": "dashscope",
            "embedding_batch_size": args.embedding_batch_size,
            "embedding_concurrency": args.embedding_concurrency,
            "embedding_checkpoint": "row_normalized_float16_memmap_plus_uint8_completion_bitmap",
            "dense_search": "exact_brute_force_cosine_over_all_118605_documents",
            "dense_block_size": args.dense_block_size,
            "bm25": {
                "tokenizer": "project_jieba_lowercase_punctuation_filter",
                "semantics": "rank_bm25.BM25Okapi_0.2.2_positive_scores_only",
                "k1": 1.5,
                "b": 0.75,
                "epsilon": 0.25,
                "storage": "sqlite_postings",
            },
            "rerank_concurrency": args.rerank_concurrency,
            "standard_profile_match": {
                "dense_leg_k": args.dense_leg_k == 20,
                "bm25_leg_k": args.bm25_leg_k == 20,
                "rrf_k": args.rrf_k == 60.0,
                "rrf_output_k": args.rrf_output_k == 20,
                "rerank_candidates": args.rerank_candidates == 16,
                "metric_k": args.metric_k == 5,
                "secondary_metric_k": args.secondary_metric_k == 10,
            },
        },
        "cache": {
            "artifact_directory": str(artifact_dir),
            "corpus_store_hit": corpus_store_cache_hit,
            "bm25_index_hit": bm25_cache_hit,
            "embedding_preflight_performed": embedding_preflight_performed,
            "query_embeddings_hit": query_embedding_cache_hit,
            "corpus_embeddings_hit": corpus_embedding_cache_hit,
            "dense_rankings_hit": dense_cache_hit,
            "bm25_rankings_hit": bm25_ranking_cache_hit,
            "rerank_checkpoint_complete_on_entry": rerank_cache_hit,
        },
        "metrics": metrics,
        "paired_bootstrap_comparisons": comparisons,
        "timing": {
            key: round(value, 3) for key, value in timings.items()
        }
        | {
            "rerank_latency_p50_ms_this_invocation": round(percentile(rerank_latencies, 50), 3),
            "rerank_latency_p95_ms_this_invocation": round(percentile(rerank_latencies, 95), 3),
        },
        "queries": [
            {
                "query_id": case.query_id,
                "query": case.query,
                "relevant_ids": sorted(case.relevant_ids),
                "rankings": {
                    strategy: orders[case.query_id]
                    for strategy, orders in strategies.items()
                },
                "metrics": {
                    strategy: per_query[strategy][case.query_id]
                    for strategy in strategies
                },
            }
            for case in cases
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    print(json.dumps(comparisons, ensure_ascii=False, indent=2), flush=True)
    print(f"Report: {output}", flush=True)
    return output


if __name__ == "__main__":
    asyncio.run(_main(_parse_args()))
