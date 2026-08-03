"""add pipeline constraints

Revision ID: e8f1a3b7c9d2
Revises: d7e9f0a2c4b1
Create Date: 2026-07-16 00:00:00.000000

Adds the uniqueness / index constraints that make the
parse -> embed -> index pipeline at-least-once, observable, and idempotent at
the database level:

* ``documents``:
    - ``ix_documents_status``                       (status scans / dashboards)
    - ``ix_documents_upload_user_hash``             (find_by_hash lookup)
* ``document_chunks``:
    - ``uq_document_chunks_doc_index``              UNIQUE(document_id, chunk_index)
    - ``ix_document_chunks_document_id``            INDEX(document_id)
* ``document_acl``:
    - ``uq_document_acl_doc_dept_role``             UNIQUE(document_id, department_id, role_id)

This migration is SEPARATE from the outbox / processed_events schema owned by t1
(revision ``d7e9f0a2c4b1``). It does NOT touch the outbox tables and does NOT
change any primary-key type: the ``String(36)`` PKs are intentionally kept. A
native-UUID migration is a separate future plan documented in ``docs/DATABASE.md``
by the synthesis agent (out of scope here - changing String(36) PKs in place is
unsafe due to FK cascades and the asyncpg UUID codec).

REVISION CHAIN:
    ``c2d5e8f1a3b7`` (status CHECK) -> ``d7e9f0a2c4b1`` (t1 outbox) -> this
    migration. ``down_revision`` points at t1's outbox revision so the outbox
    tables exist before these constraints land; this migration drops/recreates
    no constraint owned by ``c2d5e8f1a3b7``, so the ordering relative to the
    outbox migration is not load-bearing - it simply keeps a single linear head.

STATUS CHECK CONSTRAINT - DECISION (reconciled with t4):
    The phase-3 contract offered two options: WIDEN ``ck_documents_status_valid``
    to include the legacy PARSING/PARSED/EMBEDDING/EMBEDDED literals the
    consumers used to write, OR (PREFERRED, lower-risk) have t4 NORMALIZE the
    consumers to the canonical ``DocumentStatus`` enum and leave the CHECK as-is.

    t4 HAS normalized. The consumers in
    ``src/copilot/infrastructure/rabbitmq/consumers/{parse,embedding,index}.py``
    now write only canonical enum members via ``update_status_transitioned``
    (UPLOADING/PROCESSING/INDEXING/INDEXED/READY/FAILED/DELETED). A repo-wide
    search for the literal strings "PARSING"/"PARSED"/"EMBEDDING"/"EMBEDDED" in
    ``src/copilot`` returns ZERO matches - no code path writes the legacy
    literals. The CHECK constraint introduced by ``c2d5e8f1a3b7`` therefore
    already accepts every status the consumers write.

    Per the contract's PREFERRED approach, this migration does NOT widen (or
    otherwise touch) ``ck_documents_status_valid``. The narrow enum-only CHECK is
    retained as the source of truth: a stray legacy literal write would now be
    rejected at the DB boundary, which is the desired failure mode post-
    normalization. If a future consumer regression reintroduces a legacy literal,
    the CHECK will surface it immediately rather than silently persisting it.

PORTABILITY / IDEMPOTENCY:
    All DDL is emitted via ``op.create_index`` (and the dialect-aware partial-index
    branch) so the migration applies on both PostgreSQL (production) and SQLite
    (the targeted in-memory migration test). Every ``create_index`` is guarded by
    an existence check so the migration is IDEMPOTENT: it can be applied to a
    database that already carries the indexes (e.g. one built from
    ``Base.metadata.create_all`` where the ORM model declares the same
    indexes/unique constraints via ``__table_args__``) without raising
    "index already exists". This matters because the repo's migration-test
    pattern (see ``tests/unit/test_migration_document_status_check.py``) builds
    the schema from ``Base.metadata.create_all`` and THEN applies the migration;
    a non-idempotent ``create_index`` would fail on the pre-existing index.
    Existence is checked via SQLAlchemy's ``inspect(bind).get_indexes()`` /
    ``get_unique_constraints()`` so the guard works on both dialects without
    relying on ``IF NOT EXISTS`` (which Alembic does not emit portably for
    PostgreSQL unique indexes). Known intentional divergences are documented
    inline at each branch:

    * The ``ix_documents_upload_user_hash`` index is PARTIAL on PostgreSQL
      (``WHERE status <> 'DELETED'``) and a PLAIN composite index on SQLite.
      SQLite supports partial-index predicates on modern versions, but the test
      target uses a non-partial index for parity with the ORM model, which
      cannot express a partial index in ``__table_args__`` portably. The ORM
      model therefore declares a plain composite index; the divergence is
      documented and acceptable because ``DocumentRepository.find_by_hash``
      already filters ``status != DELETED`` in its WHERE clause - the partial
      predicate is a storage optimisation, not a correctness requirement.
    * The ACL unique index uses plain
      ``UNIQUE(document_id, department_id, role_id)``. On PostgreSQL NULLs are
      treated as DISTINCT inside a UNIQUE index, so a ``(doc, NULL dept, NULL
      role)`` row is allowed multiple times; on SQLite the same distinct-NULL
      semantics apply. Both the model and migration therefore rely on
      application code (``DocumentService.update_acl`` replaces the full ACL set
      per document) to avoid logically-duplicate NULL-bearing rows. A coalesced-
      expression unique index was considered and rejected because it is not
      portable to ``Base.metadata.create_all`` (SQLite) without raw DDL.
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "e8f1a3b7c9d2"
# t1's outbox migration revision id. Reconciled against the landed migration
# ``d7e9f0a2c4b1_add_outbox_and_processed_events.py`` (down_revision of that
# migration is ``c2d5e8f1a3b7``). Chain: c2d5e8f1a3b7 -> d7e9f0a2c4b1 -> this.
down_revision: str | None = "d7e9f0a2c4b1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _is_postgresql() -> bool:
    return op.get_bind().dialect.name == "postgresql"


def _existing_index_names(table_name: str) -> set[str]:
    """Return the names of plain indexes already present on ``table_name``.

    Only entries surfaced by ``inspect(bind).get_indexes()`` are returned. This
    is the set of names that ``op.drop_index`` can safely remove. UNIQUE
    constraints declared at table level (reported by
    ``get_unique_constraints``) are intentionally EXCLUDED here because on
    SQLite they are part of the ``CREATE TABLE`` text and cannot be dropped via
    ``DROP INDEX`` - they must be removed via ``batch_alter_table``. Use
    :func:`_existing_unique_constraint_names` for those.
    """
    names: set[str] = set()
    try:
        insp = sa.inspect(op.get_bind())
        for idx in insp.get_indexes(table_name):
            name = idx.get("name")
            if name:
                names.add(name)
    except Exception:
        # Table missing or reflection unsupported - treat as "no indexes"; the
        # subsequent create_index will surface a clearer error if the table is
        # genuinely absent.
        pass
    return names


def _existing_unique_constraint_names(table_name: str) -> set[str]:
    """Return the names of UNIQUE constraints already present on ``table_name``.

    These are table-level constraints reported by
    ``inspect(bind).get_unique_constraints()``. They must be dropped via
    ``batch_alter_table`` (which recreates the table on SQLite) rather than
    ``op.drop_index``, because on SQLite they live inside the ``CREATE TABLE``
    text and are not standalone indexes.
    """
    names: set[str] = set()
    try:
        insp = sa.inspect(op.get_bind())
        for uq in insp.get_unique_constraints(table_name):
            name = uq.get("name")
            if name:
                names.add(name)
    except Exception:
        pass
    return names


def _existing_table_names() -> set[str]:
    """Return the set of table names the bind currently knows about."""
    bind = op.get_bind()
    try:
        return set(sa.inspect(bind).get_table_names())
    except Exception:
        return set()


def _create_index_if_absent(
    index_name: str,
    table_name: str,
    columns: list[str],
    *,
    unique: bool,
    postgresql_where: object | None = None,
) -> None:
    """Create ``index_name`` on ``table_name`` only if it is not already present.

    ``postgresql_where`` is an optional partial-index predicate (a
    ``sa.text(...)``, e.g. ``sa.text("status <> 'DELETED'")``) attached ONLY on
    the PostgreSQL form of the ``ix_documents_upload_user_hash`` index; it is
    ``None`` (and therefore omitted) for every other index. ``postgresql_where``
    is a dialect-specific option that SQLite rejects, so it is only forwarded
    when explicitly supplied (and on the test dialect it is never supplied).

    Idempotency is essential because the ORM model declares the same indexes via
    ``__table_args__`` and the migration-test harness runs
    ``Base.metadata.create_all`` before the migration; a non-guarded
    ``create_index`` would raise "index already exists" there. The existence
    check consults BOTH plain indexes and table-level UNIQUE constraints: on
    SQLite a ``UniqueConstraint`` from ``create_all`` is reported by
    ``get_unique_constraints`` (not ``get_indexes``), and a unique index created
    by an earlier run of this same migration is reported by ``get_indexes`` -
    either form means the name is already present and must not be re-created.
    """
    already_present = (
        index_name in _existing_index_names(table_name)
        or index_name in _existing_unique_constraint_names(table_name)
    )
    if already_present:
        return
    if postgresql_where is not None:
        # Partial-index predicate on PostgreSQL only (e.g. for
        # ix_documents_upload_user_hash). ``postgresql_where`` is a
        # dialect-specific option that SQLite rejects, so it is only forwarded
        # when explicitly supplied (and on the SQLite test dialect it never is).
        op.create_index(
            index_name,
            table_name,
            columns,
            unique=unique,
            postgresql_where=postgresql_where,
        )
    else:
        op.create_index(
            index_name,
            table_name,
            columns,
            unique=unique,
        )


# ---------------------------------------------------------------------------
# upgrade / downgrade
# ---------------------------------------------------------------------------


def upgrade() -> None:
    # ---- documents: status scan index ----
    _create_index_if_absent(
        "ix_documents_status",
        "documents",
        ["status"],
        unique=False,
    )

    # ---- documents: (upload_user_id, document_hash) lookup index ----
    # Partial on Postgres (exclude soft-deleted rows from the index to keep it
    # tight for find_by_hash); plain composite on SQLite for ORM/create_all
    # parity. find_by_hash filters status != DELETED in its WHERE clause, so the
    # partial predicate is a storage optimisation only. The partial predicate is
    # supplied ONLY for this index (and only used on PostgreSQL) - it is never
    # passed on the SQLite branch because SQLite rejects ``postgresql_where``.
    _create_index_if_absent(
        "ix_documents_upload_user_hash",
        "documents",
        ["upload_user_id", "document_hash"],
        unique=False,
        postgresql_where=(
            sa.text("status <> 'DELETED'") if _is_postgresql() else None
        ),
    )

    # ---- document_chunks: chunk ordering idempotency + doc lookup ----
    _create_index_if_absent(
        "uq_document_chunks_doc_index",
        "document_chunks",
        ["document_id", "chunk_index"],
        unique=True,
    )
    _create_index_if_absent(
        "ix_document_chunks_document_id",
        "document_chunks",
        ["document_id"],
        unique=False,
    )

    # ---- document_acl: dedup (document_id, department_id, role_id) ----
    # NULL-distinct semantics on both Postgres and SQLite: a row with NULL
    # department_id/role_id does not collide with another NULL-bearing row.
    # Application code (update_acl replaces the full set) prevents logically
    # duplicate NULL rows; the constraint guards the common non-NULL case.
    _create_index_if_absent(
        "uq_document_acl_doc_dept_role",
        "document_acl",
        ["document_id", "department_id", "role_id"],
        unique=True,
    )


def _drop_index_if_present(index_name: str, table_name: str) -> None:
    """Drop a PLAIN index by name if it is present as a standalone index.

    Only consults ``get_indexes`` (not ``get_unique_constraints``): on SQLite a
    table-level UNIQUE constraint is NOT a standalone index and cannot be
    dropped via ``DROP INDEX`` - it is handled separately by
    :func:`_drop_unique_constraint_if_present`` via ``batch_alter_table``.
    """
    if index_name not in _existing_index_names(table_name):
        return
    op.drop_index(index_name, table_name=table_name)


def _drop_unique_constraint_if_present(constraint_name: str, table_name: str) -> None:
    """Drop a UNIQUE constraint by name if present, via batch_alter_table.

    On SQLite a UNIQUE constraint declared at table level (the form produced by
    ``Base.metadata.create_all`` from a ``UniqueConstraint`` in the ORM model)
    lives inside the ``CREATE TABLE`` text and cannot be dropped via
    ``DROP INDEX``; ``batch_alter_table`` transparently recreates the table
    without it. On PostgreSQL ``batch_alter_table`` emits a plain
    ``ALTER TABLE ... DROP CONSTRAINT``. A unique INDEX (as opposed to a table
    constraint) created by an earlier run of THIS migration is reported by
    ``get_indexes`` and is dropped via :func:`_drop_index_if_present`; this
    helper only handles the table-constraint form reported by
    ``get_unique_constraints``.
    """
    if constraint_name not in _existing_unique_constraint_names(table_name):
        return
    with op.batch_alter_table(table_name, schema=None) as batch_op:
        batch_op.drop_constraint(constraint_name, type_="unique")


def downgrade() -> None:
    # Reverse of upgrade: drop the indexes/constraints added by this migration,
    # IF present. The existence guards mirror upgrade's idempotency so downgrade
    # is safe to run against a DB built purely from ``Base.metadata.create_all``
    # (where the unique constraints exist as table-level constraints) as well as
    # one built purely from migrations (where they exist as unique indexes).
    # The status CHECK constraint is NOT touched here (see module docstring: this
    # migration never widened it), so downgrade only removes what upgrade created.
    #
    # UNIQUE constraints/indexes: try BOTH drop paths. On a ``create_all`` DB the
    # unique constraint is a table-level constraint (dropped via
    # batch_alter_table); on a migration-only DB it is a unique index (dropped
    # via op.drop_index). Calling the absent-path helper is a safe no-op, so
    # invoking both is harmless and covers either lineage.
    existing_tables = _existing_table_names()

    if "document_acl" in existing_tables:
        _drop_unique_constraint_if_present(
            "uq_document_acl_doc_dept_role", "document_acl"
        )
        _drop_index_if_present("uq_document_acl_doc_dept_role", "document_acl")

    if "document_chunks" in existing_tables:
        _drop_index_if_present(
            "ix_document_chunks_document_id", "document_chunks"
        )
        _drop_unique_constraint_if_present(
            "uq_document_chunks_doc_index", "document_chunks"
        )
        _drop_index_if_present("uq_document_chunks_doc_index", "document_chunks")

    if "documents" in existing_tables:
        _drop_index_if_present("ix_documents_upload_user_hash", "documents")
        _drop_index_if_present("ix_documents_status", "documents")
