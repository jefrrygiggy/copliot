"""Dependency-direction guard tests (static AST scan).

These tests are the executable equivalent of an import-linter rule for the
clean-architecture boundaries described in CLAUDE.md / AGENTS.md:

* (a) The domain layer is pure Python: nothing under ``src/copilot/domain``
  may import from ``copilot.application``, ``copilot.infrastructure``,
  ``copilot.interfaces``, or ``sqlalchemy``.
* (b) The three core application services (auth/chat/document) depend only on
  ports + a UnitOfWork abstraction, never on SQLAlchemy, the async session
  type, concrete repositories, or ORM models.
* (c) Routers contain no raw-session commits / rollbacks: the listed router
  files must not call ``.commit()`` / ``.rollback()`` on a ``db``/``session``
  variable. A single ``await uow.commit()`` (the UnitOfWork transaction
  boundary) is the permitted commit point per the phase-2 contract.
* (d) ``application/ports.py`` (the ports home owned by subtask t1) imports
  no SQLAlchemy, ORM, or concrete-repository symbols.

The scan is purely static (``ast.parse`` + ``pathlib``); no application
startup, no network, no DB. A failure message names the offending file and
the offending import so the regression is immediately attributable.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import pytest

# --- path bootstrap --------------------------------------------------------
# Tests run with ``pythonpath = ["src"]`` (see pyproject.toml), so ``copilot``
# is importable. We derive the source root from the installed package so the
# scan is robust to the current working directory.
import copilot  # noqa: E402

_SRC_ROOT = Path(copilot.__file__).resolve().parent.parent  # .../src
_COPILOT_ROOT = Path(copilot.__file__).resolve().parent  # .../src/copilot
DOMAIN_DIR = _COPILOT_ROOT / "domain"
APPLICATION_DIR = _COPILOT_ROOT / "application"
INTERFACES_DIR = _COPILOT_ROOT / "interfaces"

# Modules roots the domain layer must never reach into.
_DOMAIN_FORBIDDEN_ROOTS = (
    "copilot.application",
    "copilot.infrastructure",
    "copilot.interfaces",
    "sqlalchemy",
)

# Modules roots the three core services must never reach into.
_SERVICE_FORBIDDEN_ROOTS = (
    "sqlalchemy",
    "copilot.infrastructure.repositories",
    "copilot.infrastructure.database.models",
)

# Router files that must contain zero commit/rollback calls.
_NO_COMMIT_ROUTERS = (
    "interfaces/auth/router.py",
    "interfaces/chat/router.py",
    "interfaces/documents/router.py",
    "interfaces/users/router.py",
    "interfaces/rag/router.py",
)


@dataclass(frozen=True)
class ImportInfo:
    """One import statement extracted from a source file."""

    file: Path
    module: str | None  # ``ImportFrom.module`` or ``Import.names`` joined root
    names: tuple[str, ...]
    lineno: int


def _iter_python_files(root: Path) -> list[Path]:
    """Yield every ``.py`` file under ``root`` (excluding ``__pycache__``)."""
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _collect_imports(path: Path) -> list[ImportInfo]:
    """Parse ``path`` and return every ``Import``/``ImportFrom`` node."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError:
        # A syntax error is a different problem; don't mask it as a direction
        # violation. The offending file will be caught by ruff/mypy gates.
        return []

    imports: list[ImportInfo] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(
                    ImportInfo(
                        file=path,
                        module=alias.name,
                        names=(),
                        lineno=node.lineno,
                    )
                )
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            imports.append(
                ImportInfo(
                    file=path,
                    module=module,
                    names=tuple(a.name for a in node.names),
                    lineno=node.lineno,
                )
            )
    return imports


def _module_starts_with(module: str | None, roots: tuple[str, ...]) -> str | None:
    """Return the matching forbidden root, or ``None``.

    A module matches a root if it equals the root or is a submodule of it
    (``copilot.infrastructure.repositories.chat`` starts with
    ``copilot.infrastructure.repositories``). Plain ``sqlalchemy`` matches
    the ``sqlalchemy`` root and also ``sqlalchemy.ext.asyncio``.
    """
    if not module:
        return None
    for root in roots:
        if module == root or module.startswith(root + "."):
            return root
    return None


def _contains_commit_or_rollback(path: Path) -> list[tuple[int, str]]:
    """Return ``(lineno, snippet)`` for every raw-session commit/rollback call.

    Phase-2 transaction-ownership contract (planner): the ROUTER commits exactly
    once at the end of the request via ``await uow.commit()`` (the UnitOfWork
    transaction boundary), and the service flushes but never commits. Routers
    MUST NOT reach into a raw ``db``/``session`` handle to commit/rollback --
    that bypasses the UoW and is the violation this guard catches. A
    ``uow.commit()`` / ``uow.rollback()`` call is the legitimate single commit
    point and is permitted; only ``db``/``session`` handles are flagged. The UoW
    adapter that owns the real ``session.commit()`` lives under
    ``infrastructure`` and is not scanned here.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError:
        return []

    # Raw DB/session handles a router must never commit/rollback on directly.
    # ``uow`` is the permitted transaction-boundary handle.
    raw_handle_names = {"db", "session"}
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Await) or not isinstance(node.value, ast.Call):
            continue
        call = node.value
        func = call.func
        if not isinstance(func, ast.Attribute):
            continue
        if func.attr not in {"commit", "rollback"}:
            continue
        value = func.value
        if isinstance(value, ast.Name) and value.id in raw_handle_names:
            hits.append(
                (node.lineno, f"await {value.id}.{func.attr}()")
            )
    return hits


# --------------------------------------------------------------------------
# (a) domain purity
# --------------------------------------------------------------------------


def test_domain_imports_no_application_infrastructure_or_sqlalchemy() -> None:
    """No ``.py`` under ``src/copilot/domain`` may import application /
    infrastructure / interfaces modules or SQLAlchemy."""
    offenders: list[str] = []
    for py in _iter_python_files(DOMAIN_DIR):
        rel = py.relative_to(_COPILOT_ROOT).as_posix()
        for imp in _collect_imports(py):
            root = _module_starts_with(imp.module, _DOMAIN_FORBIDDEN_ROOTS)
            if root is None:
                continue
            offenders.append(
                f"{rel}:{imp.lineno} imports '{imp.module}' (forbidden root '{root}')"
            )
    assert not offenders, (
        "Domain layer is no longer pure. These domain modules reach into "
        "application/infrastructure/interfaces/sqlalchemy:\n  - "
        + "\n  - ".join(offenders)
    )


# --------------------------------------------------------------------------
# (b) core services depend on ports, not concrete infra
# --------------------------------------------------------------------------

_CORE_SERVICES = (
    APPLICATION_DIR / "auth" / "service.py",
    APPLICATION_DIR / "chat" / "service.py",
    APPLICATION_DIR / "document" / "service.py",
)


@pytest.mark.parametrize("service_path", _CORE_SERVICES, ids=lambda p: p.name)
def test_core_services_import_no_sqlalchemy_or_concrete_repos(
    service_path: Path,
) -> None:
    """AuthService/ChatService/DocumentService must not import SQLAlchemy,
    ``sqlalchemy.ext.asyncio``, concrete repositories, or ORM models."""
    assert service_path.exists(), f"expected service file missing: {service_path}"
    rel = service_path.relative_to(_COPILOT_ROOT).as_posix()
    offenders: list[str] = []
    for imp in _collect_imports(service_path):
        root = _module_starts_with(imp.module, _SERVICE_FORBIDDEN_ROOTS)
        if root is None:
            continue
        offenders.append(
            f"{rel}:{imp.lineno} imports '{imp.module}' (forbidden root '{root}')"
        )
    assert not offenders, (
        f"Core service {rel} depends on concrete infrastructure rather than "
        "ports/UnitOfWork:\n  - " + "\n  - ".join(offenders)
    )


# --------------------------------------------------------------------------
# (c) routers contain no commits / rollbacks
# --------------------------------------------------------------------------


@pytest.mark.parametrize("router_rel", _NO_COMMIT_ROUTERS, ids=lambda p: p)
def test_routers_contain_no_commit_or_rollback(router_rel: str) -> None:
    """The five core routers must not call ``await db.commit()`` /
    ``await session.commit()`` / ``.rollback()``; transaction ownership lives
    in the UnitOfWork, not the router. A single ``await uow.commit()`` is the
    permitted commit point (phase-2 contract)."""
    router_path = _COPILOT_ROOT / router_rel
    assert router_path.exists(), f"expected router file missing: {router_path}"
    rel = router_path.relative_to(_COPILOT_ROOT).as_posix()
    hits = _contains_commit_or_rollback(router_path)
    assert not hits, (
        f"Router {rel} still owns transactions (must move to UnitOfWork). "
        "Found commit/rollback calls:\n  - "
        + "\n  - ".join(f"line {ln}: {snippet}" for ln, snippet in hits)
    )


# --------------------------------------------------------------------------
# (d) application/ports.py imports no SQLAlchemy / ORM / concrete repos
# --------------------------------------------------------------------------

_PORTS_FILE = APPLICATION_DIR / "ports.py"


def test_application_ports_module_imports_no_infrastructure() -> None:
    """``application/ports.py`` is the ports home: it must not import
    SQLAlchemy, the async session, concrete repositories, or ORM models.

    If t1 has not yet created this file the assertion is skipped (the file is
    owned by another subtask); once it exists it is enforced strictly.
    """
    if not _PORTS_FILE.exists():
        pytest.skip(
            "application/ports.py not created yet (owned by subtask t1); "
            "assertion enforced once the file lands."
        )
    offenders: list[str] = []
    rel = _PORTS_FILE.relative_to(_COPILOT_ROOT).as_posix()
    forbidden = _SERVICE_FORBIDDEN_ROOTS + ("copilot.infrastructure",)
    for imp in _collect_imports(_PORTS_FILE):
        # Allow re-export of the authoritative storage/messaging ports that
        # already live under infrastructure (StoragePort/PublishPort). Those
        # are Protocol definitions, not concrete adapters, and the shared
        # contract explicitly permits ``application/ports.py`` to re-export
        # them. Everything else from infrastructure is forbidden.
        if imp.module in {
            "copilot.infrastructure.storage.ports",
            "copilot.infrastructure.messaging.ports",
        }:
            continue
        root = _module_starts_with(imp.module, forbidden)
        if root is None:
            continue
        offenders.append(
            f"{rel}:{imp.lineno} imports '{imp.module}' (forbidden root '{root}')"
        )
    assert not offenders, (
        "application/ports.py must stay infrastructure-free (except the two "
        "authoritative storage/messaging Protocol re-exports). Offenders:\n  - "
        + "\n  - ".join(offenders)
    )
