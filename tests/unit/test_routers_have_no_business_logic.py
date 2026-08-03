"""Routers-contain-no-business-logic guard (static AST scan).

Companion to ``test_dependency_direction.py`` (t6). This file narrows in on a
single acceptance criterion from the phase-5 (Architecture) goal:

    "routers contain no commits and no domain decisions"
    (CLAUDE.md / AGENTS.md: "Business logic must not be placed inside routers",
     "Routers only handle HTTP concerns (validation, serialization, DI)")

Concretely, a router is allowed to: parse/validate the request, resolve the
current user + a UnitOfWork via FastAPI dependencies, call an application
service, and map the returned DTO to a Pydantic response model. A router is
NOT allowed to:

* directly construct a concrete repository (``AuthRepository(...)``,
  ``ChatRepository(...)``, ``DocumentRepository(...)``) - that is the service's
  job, through its injected UnitOfWork;
* run raw SQL by calling ``select(...)`` or ``await db.execute(...)`` /
  ``await session.execute(...)`` - persistence queries belong in the
  repository layer, not the HTTP layer.

The scan is purely static (``ast.parse`` + ``pathlib``); no app startup, no
network, no DB. On failure the message names the offending file + line + the
construct that leaked into the router, so the regression is attributable.

Scope
-----
Only the three core routers that move business logic into services are
scanned here:

* ``interfaces/auth/router.py``
* ``interfaces/chat/router.py``
* ``interfaces/documents/router.py``

(The ``users``/``rag`` routers are covered for transactions in
``test_dependency_direction.py``; ``health`` legitimately runs a ``SELECT 1``
probe and is intentionally out of scope. ``AuditLogService(...)`` inline calls
are intentionally NOT asserted here - audit logging is a cross-cutting concern
synthesis may relocate, so asserting it now would be brittle; the focused
guards are repository construction and SQL execution.)
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

import pytest

# --- path bootstrap --------------------------------------------------------
# Tests run with ``pythonpath = ["src"]`` (see pyproject.toml), so ``copilot``
# is importable. Derive the source root from the installed package so the scan
# is robust to the current working directory.
import copilot  # noqa: E402

_COPILOT_ROOT = Path(copilot.__file__).resolve().parent  # .../src/copilot

# Concrete repository classes that must never be instantiated inside a router.
# Match the class name as a word boundary so ``MyChatRepository`` is not a
# false positive for ``ChatRepository``.
_REPO_CLASS_PATTERN = re.compile(r"\b(AuthRepository|ChatRepository|DocumentRepository)\b")

# The three core routers scoped by this guard.
_BUSINESS_LOGIC_ROUTERS = (
    "interfaces/auth/router.py",
    "interfaces/chat/router.py",
    "interfaces/documents/router.py",
)


@dataclass(frozen=True)
class Violation:
    """One leaked business-logic construct found in a router."""

    file: str
    lineno: int
    kind: str  # "repository_construction" | "sql_select" | "sql_execute"
    snippet: str


def _router_path(router_rel: str) -> Path:
    return _COPILOT_ROOT / router_rel


def _collect_router_violations(path: Path) -> list[Violation]:
    """Statically scan ``path`` for business logic that belongs in a service.

    Detected constructs:

    * ``<RepoClass>(...)`` - a Call whose ``func`` is a ``Name`` whose id is one
      of the concrete repository classes (covers ``AuthRepository(session)`` as
      well as inline ``from ... import ChatRepository; repo = ChatRepository(db)``).
    * ``select(...)`` - a Call to a bare ``select`` name (SQLAlchemy query
      construction) - the presence of an unresolved ``select`` call in a router
      means SQL is being authored in the HTTP layer.
    * ``await <var>.execute(...)`` - executing a statement on a DB handle named
      ``db``/``session`` (covers ``db.execute`` and ``session.execute``).
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError:
        # A syntax error is a different problem; don't mask it as a business-
        # logic violation. The offending file is caught by ruff/mypy gates.
        return []

    violations: list[Violation] = []
    db_handle_names = {"db", "session"}

    for node in ast.walk(tree):
        # (1) direct repository construction: Name(id=RepoClass)(...)
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and _REPO_CLASS_PATTERN.fullmatch(func.id):
                rel = path.relative_to(_COPILOT_ROOT).as_posix()
                violations.append(
                    Violation(
                        file=rel,
                        lineno=node.lineno,
                        kind="repository_construction",
                        snippet=f"{func.id}(...)",
                    )
                )
            # (2) bare select(...) -> SQLAlchemy query authored in the router
            if isinstance(func, ast.Name) and func.id == "select":
                rel = path.relative_to(_COPILOT_ROOT).as_posix()
                violations.append(
                    Violation(
                        file=rel,
                        lineno=node.lineno,
                        kind="sql_select",
                        snippet="select(...)",
                    )
                )

        # (3) await <db|session>.execute(...)  -- running SQL on a DB handle
        if isinstance(node, ast.Await) and isinstance(node.value, ast.Call):
            func = node.value.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "execute"
                and isinstance(func.value, ast.Name)
                and func.value.id in db_handle_names
            ):
                rel = path.relative_to(_COPILOT_ROOT).as_posix()
                violations.append(
                    Violation(
                        file=rel,
                        lineno=node.lineno,
                        kind="sql_execute",
                        snippet=f"await {func.value.id}.execute(...)",
                    )
                )

    return violations


def _format_violations(violations: list[Violation]) -> str:
    return "\n  - ".join(
        f"{v.file}:{v.lineno} [{v.kind}] {v.snippet}" for v in violations
    )


# --------------------------------------------------------------------------
# Routers must not instantiate concrete repositories
# --------------------------------------------------------------------------


@pytest.mark.parametrize("router_rel", _BUSINESS_LOGIC_ROUTERS, ids=lambda p: p)
def test_routers_do_not_instantiate_repositories(router_rel: str) -> None:
    """Auth/chat/documents routers must not directly construct
    ``AuthRepository`` / ``ChatRepository`` / ``DocumentRepository``.

    Repository construction is the application service's responsibility (via its
    injected UnitOfWork). A router building a repo means a use case leaked into
    the HTTP layer.
    """
    path = _router_path(router_rel)
    assert path.exists(), f"expected router file missing: {path}"
    repo_violations = [
        v for v in _collect_router_violations(path) if v.kind == "repository_construction"
    ]
    assert not repo_violations, (
        f"Router {router_rel} constructs concrete repositories directly "
        "(business logic must live in the service, not the router). "
        "Offenders:\n  - " + _format_violations(repo_violations)
    )


# --------------------------------------------------------------------------
# Routers must not author or execute raw SQL
# --------------------------------------------------------------------------


@pytest.mark.parametrize("router_rel", _BUSINESS_LOGIC_ROUTERS, ids=lambda p: p)
def test_routers_do_not_run_sql(router_rel: str) -> None:
    """Auth/chat/documents routers must not call ``select(...)`` or
    ``await db.execute(...)`` / ``await session.execute(...)``.

    Persistence queries belong in the repository layer. The presence of either
    in a router means a domain decision (data retrieval/filtering) leaked into
    the HTTP layer.
    """
    path = _router_path(router_rel)
    assert path.exists(), f"expected router file missing: {path}"
    sql_violations = [
        v
        for v in _collect_router_violations(path)
        if v.kind in {"sql_select", "sql_execute"}
    ]
    assert not sql_violations, (
        f"Router {router_rel} authors or executes SQL directly "
        "(queries belong in the repository layer). "
        "Offenders:\n  - " + _format_violations(sql_violations)
    )
