"""Disk-backed BM25Okapi index for large offline evaluation corpora.

The production retriever intentionally keeps ``rank_bm25.BM25Okapi`` in
memory because an ACL-filtered enterprise corpus is normally bounded.  Public
retrieval benchmarks can contain millions of passages, however, and the
``list[dict[str, int]]`` representation used by ``rank_bm25`` is then the
dominant memory cost.

This module implements the same BM25Okapi scoring semantics on a SQLite
inverted index.  It accepts *pre-tokenized* documents so callers can use the
project tokenizer (``copilot.infrastructure.llamaindex.bm25._tokenize``)
without making the application layer depend on infrastructure.  During index
construction only one document-frequency counter is resident in memory.  At
query time accumulated scores are kept in a disk-backed SQLite temporary
table rather than a corpus-sized NumPy array.

Compatibility details mirrored from ``rank_bm25==0.2.2``:

* ``k1=1.5``, ``b=0.75`` and ``epsilon=0.25`` defaults;
* ATIRE IDF ``log(N-df+0.5) - log(df+0.5)``;
* negative IDFs are replaced with ``epsilon * average_idf``;
* repeated query tokens contribute repeatedly;
* ties are resolved by original corpus order (the behaviour of the project's
  stable ``sorted(..., reverse=True)`` ranking).

The utility is synchronous by design: it is used by command-line evaluation
jobs, not request handlers, and depends only on the Python standard library.
"""

from __future__ import annotations

import math
import os
import sqlite3
import uuid
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

_SCHEMA_VERSION = "1"
_INDEX_WRITE_BATCH_SIZE = 20_000
_POSTING_BATCH_SIZE = 2_000
_TERM_UPDATE_BATCH_SIZE = 2_000


@dataclass(frozen=True, slots=True)
class DiskBM25Hit:
    """One ranked BM25 result."""

    document_id: str
    score: float
    corpus_index: int


class SQLiteBM25Okapi:
    """A read-only, disk-backed BM25Okapi index.

    Use :meth:`build` to atomically create an index, then :meth:`search` for
    scoring.  One instance owns one SQLite connection and therefore must not
    be shared concurrently across threads.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)

        self._connection = sqlite3.connect(self.path)
        self._connection.execute("PRAGMA temp_store=FILE")
        self._connection.execute("PRAGMA query_only=OFF")
        self._metadata = self._load_and_validate_metadata()
        self.corpus_size = int(self._metadata["corpus_size"])
        self.average_document_length = float(self._metadata["avgdl"])
        self.k1 = float(self._metadata["k1"])
        self.b = float(self._metadata["b"])
        self.epsilon = float(self._metadata["epsilon"])

        # TEMP deliberately remains writable even though the persistent index
        # is immutable.  SQLite may spill this table to disk for common terms.
        self._connection.execute(
            """
            CREATE TEMP TABLE IF NOT EXISTS bm25_query_scores (
                doc_index INTEGER PRIMARY KEY,
                score REAL NOT NULL
            )
            """
        )

    @classmethod
    def build(
        cls,
        path: str | Path,
        documents: Iterable[tuple[str, Iterable[str]]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
        overwrite: bool = False,
        commit_every: int = 10_000,
    ) -> SQLiteBM25Okapi:
        """Build an index from ``(document_id, tokens)`` pairs.

        ``documents`` is consumed once and need not be a sequence.  The target
        is written through a sibling temporary file and atomically replaced
        only after all corpus statistics and IDFs are complete.
        """
        target = Path(path)
        if target.exists() and not overwrite:
            raise FileExistsError(target)
        if commit_every <= 0:
            raise ValueError("commit_every must be positive")
        if k1 < 0:
            raise ValueError("k1 must be non-negative")
        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")
        if epsilon < 0:
            raise ValueError("epsilon must be non-negative")

        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        connection: sqlite3.Connection | None = None
        try:
            connection = sqlite3.connect(temporary)
            _create_schema(connection)
            _build_corpus(
                connection,
                documents,
                k1=k1,
                b=b,
                epsilon=epsilon,
                commit_every=commit_every,
            )
            # Ensure no sidecar journal survives the atomic hand-off.
            connection.execute("PRAGMA optimize")
            connection.commit()
            connection.close()
            connection = None
            os.replace(temporary, target)
        except BaseException:
            if connection is not None:
                connection.close()
            temporary.unlink(missing_ok=True)
            raise

        return cls(target)

    def search(
        self,
        query_tokens: Iterable[str],
        top_k: int,
        *,
        positive_only: bool = True,
    ) -> list[DiskBM25Hit]:
        """Rank documents for a pre-tokenized query.

        ``positive_only=True`` matches the enterprise retriever, which drops
        zero/negative lexical hits before RRF.  Set it to ``False`` to match a
        full ``BM25Okapi.get_scores`` ranking, including zero-score documents.
        """
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        if top_k == 0:
            return []

        tokens = list(query_tokens)
        if any(not isinstance(token, str) for token in tokens):
            raise TypeError("query tokens must be strings")

        self._connection.execute("DELETE FROM bm25_query_scores")
        for token in tokens:
            self._accumulate_token(token)

        if positive_only:
            rows = self._connection.execute(
                """
                SELECT d.document_id, s.score, d.doc_index
                FROM bm25_query_scores AS s
                JOIN documents AS d USING (doc_index)
                WHERE s.score > 0.0
                ORDER BY s.score DESC, d.doc_index ASC
                LIMIT ?
                """,
                (top_k,),
            )
        else:
            rows = self._connection.execute(
                """
                SELECT d.document_id, COALESCE(s.score, 0.0), d.doc_index
                FROM documents AS d
                LEFT JOIN bm25_query_scores AS s USING (doc_index)
                ORDER BY COALESCE(s.score, 0.0) DESC, d.doc_index ASC
                LIMIT ?
                """,
                (top_k,),
            )
        return [
            DiskBM25Hit(
                document_id=str(document_id),
                score=float(score),
                corpus_index=int(doc_index),
            )
            for document_id, score, doc_index in rows
        ]

    def close(self) -> None:
        """Close the owned SQLite connection."""
        self._connection.close()

    def __enter__(self) -> SQLiteBM25Okapi:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _load_and_validate_metadata(self) -> dict[str, str]:
        try:
            metadata = dict(self._connection.execute("SELECT key, value FROM metadata"))
        except sqlite3.DatabaseError as exc:
            self._connection.close()
            raise ValueError(f"not a disk BM25 index: {self.path}") from exc
        if metadata.get("schema_version") != _SCHEMA_VERSION:
            self._connection.close()
            raise ValueError(
                f"unsupported disk BM25 schema: {metadata.get('schema_version')!r}"
            )
        if metadata.get("build_complete") != "1":
            self._connection.close()
            raise ValueError(f"incomplete disk BM25 index: {self.path}")
        return metadata

    def _accumulate_token(self, token: str) -> None:
        term_row = self._connection.execute(
            "SELECT idf FROM terms WHERE term = ?", (token,)
        ).fetchone()
        if term_row is None:
            return
        idf = float(term_row[0] or 0.0)
        if idf == 0.0:
            return

        postings = self._connection.execute(
            """
            SELECT p.doc_index, p.term_frequency, d.document_length
            FROM postings AS p
            JOIN documents AS d USING (doc_index)
            WHERE p.term = ?
            ORDER BY p.doc_index ASC
            """,
            (token,),
        )
        while batch := postings.fetchmany(_POSTING_BATCH_SIZE):
            contributions = [
                (
                    int(doc_index),
                    idf
                    * (
                        int(term_frequency)
                        * (self.k1 + 1.0)
                        / (
                            int(term_frequency)
                            + self.k1
                            * (
                                1.0
                                - self.b
                                + self.b
                                * int(document_length)
                                / self.average_document_length
                            )
                        )
                    ),
                )
                for doc_index, term_frequency, document_length in batch
            ]
            self._connection.executemany(
                """
                INSERT INTO bm25_query_scores (doc_index, score)
                VALUES (?, ?)
                ON CONFLICT(doc_index) DO UPDATE
                SET score = bm25_query_scores.score + excluded.score
                """,
                contributions,
            )


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA journal_mode=DELETE;
        PRAGMA synchronous=NORMAL;
        PRAGMA temp_store=FILE;

        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        ) WITHOUT ROWID;

        CREATE TABLE documents (
            doc_index INTEGER PRIMARY KEY,
            document_id TEXT NOT NULL UNIQUE,
            document_length INTEGER NOT NULL CHECK (document_length >= 0)
        );

        CREATE TABLE terms (
            term TEXT PRIMARY KEY,
            document_frequency INTEGER NOT NULL,
            idf REAL,
            first_seen INTEGER NOT NULL UNIQUE
        ) WITHOUT ROWID;

        CREATE TABLE postings (
            term TEXT NOT NULL,
            doc_index INTEGER NOT NULL,
            term_frequency INTEGER NOT NULL CHECK (term_frequency > 0),
            PRIMARY KEY (term, doc_index)
        ) WITHOUT ROWID;
        """
    )


def _build_corpus(
    connection: sqlite3.Connection,
    documents: Iterable[tuple[str, Iterable[str]]],
    *,
    k1: float,
    b: float,
    epsilon: float,
    commit_every: int,
) -> None:
    corpus_size = 0
    total_tokens = 0
    term_encounter_index = 0
    document_rows: list[tuple[int, str, int]] = []
    term_rows: list[tuple[str, int]] = []
    posting_rows: list[tuple[str, int, int]] = []

    for corpus_index, (document_id, document_tokens) in enumerate(documents):
        if not isinstance(document_id, str):
            raise TypeError("document ids must be strings")
        tokens = list(document_tokens)
        if any(not isinstance(token, str) for token in tokens):
            raise TypeError("document tokens must be strings")

        frequencies = Counter(tokens)
        document_rows.append((corpus_index, document_id, len(tokens)))
        for term, frequency in frequencies.items():
            term_rows.append((term, term_encounter_index))
            posting_rows.append((term, corpus_index, frequency))
            term_encounter_index += 1
            if len(posting_rows) >= _INDEX_WRITE_BATCH_SIZE:
                _flush_index_rows(
                    connection, document_rows, term_rows, posting_rows
                )

        corpus_size += 1
        total_tokens += len(tokens)
        if corpus_size % commit_every == 0:
            _flush_index_rows(connection, document_rows, term_rows, posting_rows)
            connection.commit()

    _flush_index_rows(connection, document_rows, term_rows, posting_rows)

    if corpus_size == 0:
        raise ValueError("cannot build BM25 over an empty corpus")
    if term_encounter_index == 0:
        raise ValueError("cannot build BM25 when every document is empty")

    avgdl = total_tokens / corpus_size
    average_idf = _calculate_and_store_idfs(connection, corpus_size, epsilon)
    metadata = {
        "schema_version": _SCHEMA_VERSION,
        "build_complete": "1",
        "corpus_size": str(corpus_size),
        "total_tokens": str(total_tokens),
        "avgdl": repr(avgdl),
        "average_idf": repr(average_idf),
        "k1": repr(k1),
        "b": repr(b),
        "epsilon": repr(epsilon),
    }
    connection.executemany(
        "INSERT INTO metadata (key, value) VALUES (?, ?)", metadata.items()
    )
    connection.commit()


def _flush_index_rows(
    connection: sqlite3.Connection,
    document_rows: list[tuple[int, str, int]],
    term_rows: list[tuple[str, int]],
    posting_rows: list[tuple[str, int, int]],
) -> None:
    """Write bounded construction buffers with three bulk DB-API calls."""
    if document_rows:
        connection.executemany(
            """
            INSERT INTO documents (doc_index, document_id, document_length)
            VALUES (?, ?, ?)
            """,
            document_rows,
        )
        document_rows.clear()
    if term_rows:
        connection.executemany(
            """
            INSERT INTO terms (term, document_frequency, idf, first_seen)
            VALUES (?, 1, NULL, ?)
            ON CONFLICT(term) DO UPDATE
            SET document_frequency = terms.document_frequency + 1
            """,
            term_rows,
        )
        term_rows.clear()
    if posting_rows:
        connection.executemany(
            """
            INSERT INTO postings (term, doc_index, term_frequency)
            VALUES (?, ?, ?)
            """,
            posting_rows,
        )
        posting_rows.clear()


def _calculate_and_store_idfs(
    connection: sqlite3.Connection, corpus_size: int, epsilon: float
) -> float:
    idf_sum = 0.0
    term_count = 0
    updates: list[tuple[float, str]] = []
    rows: Iterator[tuple[str, int]] = iter(
        connection.execute(
            """
            SELECT term, document_frequency
            FROM terms
            ORDER BY first_seen ASC
            """
        )
    )
    for term, document_frequency in rows:
        raw_idf = math.log(corpus_size - document_frequency + 0.5) - math.log(
            document_frequency + 0.5
        )
        idf_sum += raw_idf
        term_count += 1
        updates.append((raw_idf, term))
        if len(updates) >= _TERM_UPDATE_BATCH_SIZE:
            connection.executemany("UPDATE terms SET idf = ? WHERE term = ?", updates)
            updates.clear()
    if updates:
        connection.executemany("UPDATE terms SET idf = ? WHERE term = ?", updates)

    average_idf = idf_sum / term_count
    connection.execute(
        "UPDATE terms SET idf = ? WHERE idf < 0.0", (epsilon * average_idf,)
    )
    return average_idf
