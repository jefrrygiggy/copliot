"""Record a secret-safe environment snapshot for resume quantification runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
DATASETS = (
    ROOT / "tests" / "evaluation" / "datasets" / "golden_dataset.jsonl",
    ROOT / "tests" / "evaluation" / "datasets" / "chunking_dataset.jsonl",
    ROOT / "tests" / "evaluation" / "datasets" / "rag_topics_100.jsonl",
    ROOT / "tests" / "evaluation" / "datasets" / "langgraph_intent_routes_125.jsonl",
    ROOT / "tests" / "evaluation" / "datasets" / "document_grading_120.jsonl",
    ROOT / "tests" / "evaluation" / "datasets" / "faithfulness_citation_100.jsonl",
    ROOT / "tests" / "evaluation" / "datasets" / "multi_agent_capability_routes_120.jsonl",
    ROOT / "tests" / "evaluation" / "datasets" / "multi_agent_complex_40.jsonl",
)
MIDDLEWARE_COMPOSE = ROOT / "docker-compose.middleware.yml"
REQUIRED_SERVICES = {
    "mysql",
    "redis",
    "rabbitmq",
    "minio",
    "etcd",
    "minio-milvus",
    "milvus",
    "elasticsearch",
}
ENDPOINTS = {
    "mysql": ("127.0.0.1", 23306),
    "redis": ("127.0.0.1", 26379),
    "rabbitmq": ("127.0.0.1", 25672),
    "minio": ("127.0.0.1", 29000),
    "milvus": ("127.0.0.1", 29530),
    "elasticsearch": ("127.0.0.1", 29200),
}
SECRET_KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "DASHSCOPE_API_KEY")


def _run(command: list[str], *, timeout: float = 15.0) -> tuple[int, str]:
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, f"{type(exc).__name__}: {exc}"
    output = completed.stdout.strip() or completed.stderr.strip()
    return completed.returncode, output


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_snapshot() -> dict[str, Any]:
    sha_rc, sha = _run(["git", "rev-parse", "HEAD"])
    status_rc, status = _run(["git", "status", "--porcelain"])
    diff_rc, diff = _run(["git", "diff", "--binary", "HEAD", "--"], timeout=30.0)
    untracked_rc, untracked = _run(["git", "ls-files", "--others", "--exclude-standard"])
    status_lines = [line for line in status.splitlines() if line]
    untracked_lines = sorted(line for line in untracked.splitlines() if line)
    return {
        "sha": sha if sha_rc == 0 else "unknown",
        "dirty": status_rc != 0 or bool(status_lines),
        "changed_path_count": len(status_lines),
        "tracked_diff_sha256": _sha256(diff.encode()) if diff_rc == 0 else None,
        "untracked_path_count": len(untracked_lines),
        "untracked_paths_sha256": (
            _sha256("\n".join(untracked_lines).encode()) if untracked_rc == 0 else None
        ),
    }


def _dataset_snapshot(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"path": path.relative_to(ROOT).as_posix(), "exists": False}
    content = path.read_bytes()
    case_ids: list[str] = []
    for line in content.decode("utf-8").splitlines():
        if line.strip():
            case_ids.append(str(json.loads(line)["id"]))
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "exists": True,
        "sha256": _sha256(content),
        "case_count": len(case_ids),
        "case_ids_sha256": _sha256("\n".join(case_ids).encode()),
    }


def _retrieval_index_snapshot(endpoints: dict[str, bool]) -> dict[str, Any]:
    """Require non-empty child, parent, and lexical indexes before evaluation."""
    from copilot.config import settings

    result: dict[str, Any] = {
        "milvus_child": {"ready": False, "row_count": None},
        "milvus_parent": {"ready": False, "row_count": None},
        "elasticsearch": {"ready": False, "row_count": None},
    }
    if endpoints.get("milvus"):
        try:
            from pymilvus import MilvusClient

            client = MilvusClient(uri=f"http://{settings.MILVUS_HOST}:{settings.MILVUS_PORT}")
            for key, collection in (
                ("milvus_child", settings.LLAMAINDEX_MILVUS_COLLECTION),
                ("milvus_parent", settings.LLAMAINDEX_MILVUS_PARENT_COLLECTION),
            ):
                stats = client.get_collection_stats(collection_name=collection)
                count = int(stats.get("row_count", 0))
                result[key] = {"ready": count > 0, "row_count": count, "collection": collection}
            client.close()
        except Exception as exc:  # noqa: BLE001 - diagnostic boundary
            result["milvus_child"]["error"] = f"{type(exc).__name__}: {exc}"
            result["milvus_parent"]["error"] = f"{type(exc).__name__}: {exc}"

    if endpoints.get("elasticsearch"):
        try:
            url = (
                f"{settings.ELASTICSEARCH_URL.rstrip('/')}"
                f"/{settings.ELASTICSEARCH_INDEX}/_count"
            )
            with urllib.request.urlopen(url, timeout=5.0) as response:  # noqa: S310
                payload = json.loads(response.read().decode("utf-8"))
            count = int(payload.get("count", 0))
            result["elasticsearch"] = {
                "ready": count > 0,
                "row_count": count,
                "index": settings.ELASTICSEARCH_INDEX,
            }
        except Exception as exc:  # noqa: BLE001 - diagnostic boundary
            result["elasticsearch"]["error"] = f"{type(exc).__name__}: {exc}"

    result["ready"] = all(item.get("ready") for item in result.values())
    return result


def _middleware_snapshot() -> dict[str, Any]:
    rc, output = _run(
        ["docker", "compose", "-f", str(MIDDLEWARE_COMPOSE), "ps", "--format", "json"],
        timeout=30.0,
    )
    services: dict[str, dict[str, Any]] = {}
    if rc == 0:
        for line in output.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            name = str(row.get("Service") or row.get("Name") or "unknown")
            services[name] = {
                "state": row.get("State"),
                "health": row.get("Health"),
                "status": row.get("Status"),
            }
    missing = sorted(REQUIRED_SERVICES - services.keys())
    unhealthy = sorted(
        name
        for name in REQUIRED_SERVICES & services.keys()
        if services[name].get("state") != "running"
        or services[name].get("health") not in {"", None, "healthy"}
    )
    return {
        "command_ok": rc == 0,
        "services": services,
        "missing": missing,
        "unhealthy": unhealthy,
        "ready": rc == 0 and not missing and not unhealthy,
    }


def _endpoint_snapshot() -> dict[str, bool]:
    result: dict[str, bool] = {}
    for name, (host, port) in ENDPOINTS.items():
        try:
            with socket.create_connection((host, port), timeout=2.0):
                result[name] = True
        except OSError:
            result[name] = False
    return result


def _redis_search_snapshot() -> dict[str, Any]:
    """Check the RediSearch command required by langgraph-checkpoint-redis."""

    rc, output = _run(
        [
            "docker",
            "compose",
            "-f",
            str(MIDDLEWARE_COMPOSE),
            "exec",
            "-T",
            "redis",
            "redis-cli",
            "--raw",
            "FT._LIST",
        ],
        timeout=30.0,
    )
    lowered = output.lower()
    ready = rc == 0 and "unknown command" not in lowered and not lowered.startswith("err ")
    return {
        "ready": ready,
        "probe": "FT._LIST",
        "detail": "available" if ready else output[:500],
    }


def _configuration_snapshot() -> dict[str, Any]:
    raw = {**dotenv_values(ROOT / ".env"), **os.environ}
    configured = {key: bool(str(raw.get(key) or "").strip()) for key in SECRET_KEYS}
    # Provider/model names are not secrets; key values are never serialized.
    from copilot.config import settings

    return {
        "secrets_configured": configured,
        "llm_provider": settings.LLM_PROVIDER,
        "llm_model": (
            settings.ANTHROPIC_MODEL
            if str(settings.LLM_PROVIDER).lower() == "anthropic"
            else settings.OPENAI_MODEL
        ),
        "embedding_provider": settings.EMBEDDING_PROVIDER,
        "embedding_model": (
            settings.DASHSCOPE_EMBEDDING_MODEL
            if str(settings.EMBEDDING_PROVIDER).lower() == "dashscope"
            else settings.EMBEDDING_MODEL
        ),
        "embedding_dimensions": settings.EMBEDDING_DIMENSION,
        "rerank_provider": settings.RERANK_PROVIDER,
        "rerank_model": (
            settings.DASHSCOPE_RERANK_MODEL
            if str(settings.RERANK_PROVIDER).lower() == "dashscope"
            else "BAAI/bge-reranker-large"
        ),
        "hybrid_retrieval_enabled": settings.HYBRID_RETRIEVAL_ENABLED,
        "rag_corpus_version": settings.RAG_CORPUS_VERSION,
    }


def build_snapshot() -> dict[str, Any]:
    middleware = _middleware_snapshot()
    endpoints = _endpoint_snapshot()
    configuration = _configuration_snapshot()
    redis_search = _redis_search_snapshot()
    datasets = [_dataset_snapshot(path) for path in DATASETS]
    datasets_ready = all(item.get("exists") and item.get("case_count", 0) > 0 for item in datasets)
    retrieval_indexes = _retrieval_index_snapshot(endpoints)
    endpoint_ready = all(endpoints.values())
    generation_key_ready = (
        configuration["secrets_configured"]["ANTHROPIC_API_KEY"]
        if str(configuration["llm_provider"]).lower() == "anthropic"
        else configuration["secrets_configured"]["OPENAI_API_KEY"]
    )
    model_keys_ready = generation_key_ready and configuration["secrets_configured"]["DASHSCOPE_API_KEY"]
    blockers: list[str] = []
    if not middleware["ready"]:
        blockers.append("middleware compose stack is not fully healthy")
    if not endpoint_ready:
        blockers.append("one or more shifted host endpoints are unreachable")
    if not model_keys_ready:
        blockers.append("one or more configured model providers lack a key")
    if not datasets_ready:
        blockers.append("one or more selected evaluation datasets are missing or empty")
    if not retrieval_indexes["ready"]:
        blockers.append("Milvus child/parent or Elasticsearch index is empty/unavailable")
    if not redis_search["ready"]:
        blockers.append("RediSearch is unavailable; LangGraph checkpoint recovery falls back to memory")
    return {
        "schema_version": 2,
        "created_at": datetime.now(UTC).isoformat(),
        "system": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "git": _git_snapshot(),
        "datasets": datasets,
        "middleware": middleware,
        "endpoints": endpoints,
        "configuration": configuration,
        "capabilities": {
            "redis_search": redis_search,
            "retrieval_indexes": retrieval_indexes,
        },
        "readiness": {
            "middleware_tests": middleware["ready"] and endpoint_ready,
            "retrieval_eval": (
                middleware["ready"]
                and endpoint_ready
                and datasets_ready
                and retrieval_indexes["ready"]
            ),
            "online_rag": (
                middleware["ready"]
                and endpoint_ready
                and model_keys_ready
                and datasets_ready
                and retrieval_indexes["ready"]
            ),
            "persistent_langgraph_checkpoint": redis_search["ready"],
            "blockers": blockers,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    snapshot = build_snapshot()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(snapshot["readiness"], ensure_ascii=False, indent=2))
    return 0 if snapshot["readiness"]["retrieval_eval"] else 2


if __name__ == "__main__":
    sys.exit(main())
