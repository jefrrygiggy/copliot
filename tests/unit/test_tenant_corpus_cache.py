from __future__ import annotations

from typing import Any

from copilot.application.rag.service import RAGApplicationService
from copilot.domain.auth.value_objects import SecurityContext
from copilot.rag.engines.base import RAGResult


class _DocumentRepo:
    def __init__(self, value: int | Exception) -> None:
        self.value = value

    async def get_corpus_version(self, tenant_id: str) -> int:
        assert tenant_id == "tenant-1"
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


class _Uow:
    def __init__(self, repo: _DocumentRepo) -> None:
        self.document_repo = repo


class _Engine:
    def __init__(self) -> None:
        self.kwargs: dict[str, Any] = {}

    async def query(self, **kwargs: Any) -> RAGResult:
        self.kwargs = kwargs
        return RAGResult(answer="ok")


async def test_rag_query_uses_transactional_tenant_corpus_generation() -> None:
    engine = _Engine()
    service = RAGApplicationService(
        _Uow(_DocumentRepo(7)), engine_factory=lambda: engine
    )

    await service.query(
        "question",
        "session-1",
        SecurityContext(user_id="user-1", tenant_id="tenant-1"),
    )

    assert engine.kwargs["corpus_version"] == "7"


async def test_corpus_generation_failure_forces_one_shot_cache_namespace() -> None:
    engine = _Engine()
    service = RAGApplicationService(
        _Uow(_DocumentRepo(RuntimeError("db unavailable"))),
        engine_factory=lambda: engine,
    )

    await service.query(
        "question",
        "session-1",
        SecurityContext(user_id="user-1", tenant_id="tenant-1"),
    )

    assert engine.kwargs["corpus_version"].startswith("unavailable-")
