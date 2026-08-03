"""Targeted migration test for c2d5e8f1a3b7 (document status CHECK constraint).

The project's normal unit test suite creates tables directly from
``Base.metadata`` via ``tests/conftest.py`` (in-memory SQLite). Table DDL
generated from the ORM metadata does NOT include the ``ck_documents_status_valid``
CHECK constraint, because that constraint lives only in the Alembic migration
and is intentionally not expressed on the ORM model (the column stays
VARCHAR(50); the enum lives in domain code). Therefore the CHECK constraint is
NOT enforced in the ordinary unit suite - by design.

This test module applies the migration to a throwaway on-disk SQLite database
via Alembic's ``MigrationContext`` (bypassing the async ``env.py``, which is
wired for Postgres) and asserts that:

1. ``upgrade`` installs the constraint and a legal status row inserts cleanly,
2. an illegal status string is rejected by the database CHECK constraint,
3. ``downgrade`` removes the constraint so an illegal status inserts again.

This is the only place the constraint is actually exercised at the DB layer.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import Connection, Engine, create_engine, text

import migrations.versions.c2d5e8f1a3b7_document_status_and_size as migration
from copilot.infrastructure.database import models  # noqa: F401  (register models)
from copilot.infrastructure.database.models.base import Base

MIGRATION_REVISION = migration.revision


_INSERT_SQL = (
    "INSERT INTO documents "
    "(id, tenant_id, title, filename, object_key, file_size, file_type, "
    "document_hash, status, version, retry_count) "
    "VALUES (:id, :tenant_id, :title, :filename, :object_key, :file_size, "
    ":file_type, :document_hash, :status, :version, :retry_count)"
)


def _insert_document(conn: Connection, *, id: str, status: str) -> None:
    """Insert a documents row with the given status, all other fields fixed.

    Uses raw parameter-bound SQL so the test is dialect-agnostic and does not
    depend on the ORM insert() construct accepting a text() subject (which
    SQLAlchemy 2.0 rejects).
    """
    conn.execute(
        text(_INSERT_SQL),
        {
            "id": id,
            "tenant_id": "tenant",
            "title": "t",
            "filename": "f.pdf",
            "object_key": "tenant/user/uuid/f.pdf",
            "file_size": 10,
            "file_type": "pdf",
            "document_hash": "abc",
            "status": status,
            "version": 1,
            "retry_count": 0,
        },
    )


@pytest.fixture()
def sqlite_db(tmp_path: Path) -> str:
    """A fresh on-disk SQLite DB URL for a throwaway database."""
    db_file = tmp_path / "migration_test.db"
    return f"sqlite:///{db_file.as_posix()}"


def _create_all_tables_from_metadata(db_url: str) -> None:
    """Create every ORM table on a fresh SQLite DB from Base.metadata.

    This mirrors what ``tests/conftest.py`` does (so the migration runs against
    the same table shape the application expects) but against a real on-disk
    SQLite DB so the CHECK constraint is persisted and enforced.
    """
    engine = create_engine(db_url)
    Base.metadata.create_all(engine)
    engine.dispose()


def _documents_create_sql(engine: Engine) -> str:
    """Return the persisted CREATE statement for the documents table.

    SQLite stores CHECK constraints inside the table's CREATE statement in
    ``sqlite_master``; reading it back is how we confirm the constraint was
    persisted (the reflection API does not surface CHECK clauses).
    """
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT sql FROM sqlite_master WHERE type='table' AND name='documents'")
        ).fetchone()
    return row[0] if row else ""


def _run_migration(db_url: str, *, forward: bool) -> None:
    """Apply the migration's upgrade() or downgrade() to the given DB.

    Uses a synchronous connection bound to a fresh Alembic MigrationContext /
    Operations pair, bypassing the async ``env.py`` (which is wired for
    Postgres). The connection is committed so DDL persists and closed afterward.
    """
    engine = create_engine(db_url)
    conn = engine.connect()
    # Alembic installs its own transactional begin; provide a transactional
    # connection so the DDL commits when the transaction ends.
    trans = conn.begin()
    ctx = MigrationContext.configure(conn)
    ops = Operations(ctx)
    # Bind the migration's module-level ``op`` calls to this Operations instance.
    migration.op = ops  # type: ignore[attr-defined]
    if forward:
        migration.upgrade()
    else:
        migration.downgrade()
    trans.commit()
    conn.close()
    engine.dispose()


def _apply_upgrade(db_url: str) -> None:
    _run_migration(db_url, forward=True)


def _apply_downgrade(db_url: str) -> None:
    _run_migration(db_url, forward=False)


def test_upgrade_applies_cleanly_on_fresh_db(sqlite_db: str) -> None:
    """upgrade() runs without error against tables built from Base.metadata."""
    _create_all_tables_from_metadata(sqlite_db)
    _apply_upgrade(sqlite_db)

    engine = create_engine(sqlite_db)
    sql = _documents_create_sql(engine)
    engine.dispose()
    # SQLite stores CHECK constraints inside the table's CREATE statement; the
    # constraint name must appear in the reflected SQL for the documents table.
    assert "ck_documents_status_valid" in sql
    assert "status IN" in sql


def test_legal_status_inserts_after_upgrade(sqlite_db: str) -> None:
    """A row whose status is a valid DocumentStatus literal inserts cleanly."""
    _create_all_tables_from_metadata(sqlite_db)
    _apply_upgrade(sqlite_db)

    engine = create_engine(sqlite_db)
    with engine.begin() as conn:
        _insert_document(
            conn, id="00000000-0000-0000-0000-000000000001", status="UPLOADING"
        )
    engine.dispose()


def test_illegal_status_rejected_after_upgrade(sqlite_db: str) -> None:
    """An out-of-enum status violates the CHECK constraint at the DB layer."""
    _create_all_tables_from_metadata(sqlite_db)
    _apply_upgrade(sqlite_db)

    engine = create_engine(sqlite_db)
    with (
        pytest.raises(Exception) as exc_info,  # noqa: PT011 - DB-specific exc
        engine.begin() as conn,
    ):
        _insert_document(
            conn,
            id="00000000-0000-0000-0000-000000000002",
            status="PUBLISHED",  # not a DocumentStatus literal
        )
    engine.dispose()
    # The error must mention the constraint, not a column/type problem.
    msg = str(exc_info.value).lower()
    assert "ck_documents_status_valid" in msg or "check constraint" in msg


def test_downgrade_removes_constraint(sqlite_db: str) -> None:
    """After downgrade, an illegal status inserts again (constraint gone)."""
    _create_all_tables_from_metadata(sqlite_db)
    _apply_upgrade(sqlite_db)
    _apply_downgrade(sqlite_db)

    engine = create_engine(sqlite_db)
    sql = _documents_create_sql(engine)
    assert "ck_documents_status_valid" not in sql

    # Illegal status now succeeds because the constraint was dropped.
    with engine.begin() as conn:
        _insert_document(
            conn, id="00000000-0000-0000-0000-000000000003", status="PUBLISHED"
        )
    engine.dispose()


def test_all_document_status_literals_accepted(sqlite_db: str) -> None:
    """Every canonical DocumentStatus value must pass the constraint."""
    _create_all_tables_from_metadata(sqlite_db)
    _apply_upgrade(sqlite_db)

    statuses = [
        "UPLOADING",
        "PROCESSING",
        "INDEXING",
        "INDEXED",
        "READY",
        "FAILED",
        "DELETED",
    ]
    engine = create_engine(sqlite_db)
    with engine.begin() as conn:
        for idx, status in enumerate(statuses, start=1):
            _insert_document(
                conn, id=f"00000000-0000-0000-0000-{idx:012d}", status=status
            )
    engine.dispose()
    # Sanity: the migration's valid set matches what we tested.
    assert set(statuses) == set(migration.VALID_STATUSES)
