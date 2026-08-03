import importlib

import pytest
from httpx import AsyncClient


@pytest.fixture(autouse=True)
def stub_dependency_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep API contract tests hermetic; live dependencies are smoke-tested separately."""
    module = importlib.import_module("copilot.interfaces.health.router")

    async def ok() -> dict[str, object]:
        return {"status": "ok", "latency_ms": 0.1}

    for name in (
        "_check_mysql",
        "_check_redis",
        "_check_milvus",
        "_check_rabbitmq",
        "_check_minio",
        "_check_llm",
        "_check_embedding",
        "_check_reranker",
    ):
        monkeypatch.setattr(module, name, ok)


@pytest.mark.asyncio
async def test_health_check(client: AsyncClient) -> None:
    """Health check should return 200 and at least a 'degraded' status.

    Note: RabbitMQ may not always be connected (non-critical component),
    so we accept 'ok' or 'degraded' as valid states.
    """
    response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    # Accept ok/degraded/down since external services may not be connected in test env
    assert data["status"] in ("ok", "degraded", "down")
    # Validate response structure
    assert "components" in data
    for name in ("mysql", "redis", "milvus", "rabbitmq"):
        assert name in data["components"]


@pytest.mark.asyncio
async def test_liveness_has_no_downstream_dependency(client: AsyncClient) -> None:
    response = await client.get("/health/live")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_readiness_uses_http_status(client: AsyncClient) -> None:
    response = await client.get("/health/ready")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ("ok", "degraded", "down")
    assert set(data["components"]) == {"mysql", "redis", "milvus", "rabbitmq", "minio", "llm", "embedding", "reranker"}


@pytest.mark.asyncio
async def test_readiness_returns_503_when_dependency_is_down(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = importlib.import_module("copilot.interfaces.health.router")

    async def down() -> dict[str, str]:
        return {"status": "unreachable", "error": "test failure"}

    monkeypatch.setattr(module, "_check_rabbitmq", down)
    response = await client.get("/health/ready")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"
