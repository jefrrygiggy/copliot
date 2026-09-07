"""Regression tests for resume-quant benchmark tooling."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str) -> ModuleType:
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_nearest_rank_percentile_retains_small_sample_semantics() -> None:
    module = _load_script("pipeline_benchmark")

    assert module._percentile([], 0.95) == 0.0
    assert module._percentile([10.0], 0.95) == 10.0
    assert module._percentile([1.0, 2.0, 3.0, 4.0], 0.50) == 2.0
    assert module._percentile(list(map(float, range(1, 21))), 0.95) == 19.0


@pytest.mark.asyncio
async def test_login_retries_transient_error_without_exposing_password() -> None:
    module = _load_script("pipeline_benchmark")
    request = httpx.Request("POST", "http://test/api/v1/auth/login")

    class FakeClient:
        calls = 0

        async def post(self, path: str, json: dict[str, str]) -> Any:
            del path
            self.calls += 1
            if self.calls == 1:
                raise httpx.ConnectError("transient", request=request)
            return httpx.Response(200, json={"access_token": "safe-token"}, request=request)

    client = FakeClient()
    token = await module._login_with_retry(
        client,
        username="benchmark-user",
        password="must-not-appear",
        attempts=2,
    )

    assert token == "safe-token"
    assert client.calls == 2


def test_generated_corpus_has_four_formats_and_unique_hashes(tmp_path: Path) -> None:
    module = _load_script("generate_pipeline_benchmark_corpus")

    manifest = module.generate(tmp_path, run_id="unit", count_per_format=1)

    assert manifest["documents"] == 4
    assert manifest["all_hashes_unique"] is True
    assert {record["format"] for record in manifest["records"]} == {
        "txt",
        "md",
        "docx",
        "pdf",
    }
    assert all(Path(record["path"]).is_file() for record in manifest["records"])
