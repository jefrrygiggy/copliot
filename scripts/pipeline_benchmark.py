"""Measure real document upload ACK and searchable-index latency.

This runner talks to the live FastAPI app, then verifies MySQL child chunks
against Milvus vectors. It never records the login password or access token.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import mimetypes
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from copilot.infrastructure.database.connection import async_session_factory
from copilot.infrastructure.llamaindex.vector_stores import get_milvus_vector_store
from copilot.infrastructure.repositories.document import DocumentRepository

ROOT = Path(__file__).resolve().parents[1]
SEARCHABLE_STATUSES = {"INDEXED", "READY"}
TERMINAL_STATUSES = SEARCHABLE_STATUSES | {"FAILED", "DELETED"}
MEDIA_TYPES = {
    ".md": "text/markdown",
    ".txt": "text/plain",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pdf": "application/pdf",
}


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    # Nearest-rank percentile. This is deliberately simple and deterministic for
    # small benchmark samples; reports must always retain the sample size.
    index = max(0, min(math.ceil(len(ordered) * percentile) - 1, len(ordered) - 1))
    return round(ordered[index], 1)


async def _login_with_retry(
    client: httpx.AsyncClient,
    *,
    username: str,
    password: str,
    attempts: int,
) -> str:
    """Return an access token while tolerating bounded transient gateway errors."""

    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            response = await client.post(
                "/api/v1/auth/login",
                json={"username": username, "password": password},
            )
            response.raise_for_status()
            return str(response.json()["access_token"])
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            last_error = exc
            if attempt < attempts:
                await asyncio.sleep(0.5 * (2 ** (attempt - 1)))

    raise RuntimeError(
        f"login failed after {attempts} attempts: {type(last_error).__name__}: {last_error}"
    ) from last_error


def _git_snapshot() -> dict[str, Any]:
    def _run(args: list[str]) -> str:
        result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=False)
        return result.stdout.strip()

    status = _run(["git", "status", "--porcelain"])
    return {
        "sha": _run(["git", "rev-parse", "HEAD"]) or "unknown",
        "dirty": bool(status),
        "changed_path_count": len([line for line in status.splitlines() if line]),
    }


async def _verify_storage(document_id: str, version: int) -> dict[str, Any]:
    async with async_session_factory() as session:
        repo = DocumentRepository(session)
        chunks = await repo.get_chunks_for_version(document_id, version)
    child_chunks = [chunk for chunk in chunks if getattr(chunk, "chunk_type", "child") != "parent"]

    store = get_milvus_vector_store()
    entries = await store.aclient.query(
        collection_name=store.collection_name,
        filter=(
            f"document_id == {json.dumps(document_id)} and "
            f"document_version == {int(version)}"
        ),
        output_fields=["id"],
    )
    vector_ids = {str(entry["id"]) for entry in entries if entry.get("id") is not None}
    chunk_ids = {str(chunk.id) for chunk in child_chunks}
    return {
        "chunks_total": len(chunks),
        "child_chunks": len(child_chunks),
        "vectors": len(vector_ids),
        "chunk_vector_ids_equal": chunk_ids == vector_ids,
    }


async def _upload_and_wait(
    client: httpx.AsyncClient,
    token: str,
    path: Path,
    *,
    timeout_seconds: float,
    poll_seconds: float,
    storage_settle_seconds: float,
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    async with semaphore:
        payload = path.read_bytes()
        media_type = MEDIA_TYPES.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0]
        start = time.perf_counter()
        try:
            response = await client.post(
                "/api/v1/documents/upload",
                headers={"Authorization": f"Bearer {token}"},
                data={"visibility": "public", "title": f"resume-quant-{path.stem}"},
                files={"file": (path.name, payload, media_type or "application/octet-stream")},
            )
            ack_ms = (time.perf_counter() - start) * 1000
            response.raise_for_status()
            uploaded = response.json()
        except Exception as exc:  # noqa: BLE001 - retain each failed sample
            return {
                "file": str(path),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "bytes": len(payload),
                "ack_ms": round((time.perf_counter() - start) * 1000, 1),
                "error": f"{type(exc).__name__}: {exc}",
            }

        document_id = str(uploaded["document_id"])
        initial_status = str(uploaded.get("status") or "")
        final_status = initial_status
        version = 1
        poll_http_errors = 0
        last_poll_error: str | None = None
        deadline = time.perf_counter() + timeout_seconds
        while time.perf_counter() < deadline:
            try:
                response = await client.get(
                    f"/api/v1/documents/{document_id}",
                    headers={"Authorization": f"Bearer {token}"},
                )
                response.raise_for_status()
                document = response.json()
            except (httpx.HTTPError, TypeError, ValueError) as exc:
                poll_http_errors += 1
                last_poll_error = f"{type(exc).__name__}: {exc}"
                await asyncio.sleep(poll_seconds)
                continue
            final_status = str(document.get("status") or "")
            version = int(document.get("active_version") or document.get("version") or 1)
            if final_status in TERMINAL_STATUSES:
                break
            await asyncio.sleep(poll_seconds)

        status_ready_ms = (time.perf_counter() - start) * 1000
        storage: dict[str, Any] = {}
        error: str | None = None
        if final_status in SEARCHABLE_STATUSES:
            settle_deadline = time.perf_counter() + storage_settle_seconds
            while True:
                try:
                    storage = await _verify_storage(document_id, version)
                    if storage["chunk_vector_ids_equal"]:
                        error = None
                        break
                except Exception as exc:  # noqa: BLE001
                    error = f"storage verification failed: {type(exc).__name__}: {exc}"
                if time.perf_counter() >= settle_deadline:
                    if error is None:
                        error = "MySQL child chunk IDs do not equal Milvus vector IDs after settle window"
                    break
                await asyncio.sleep(min(0.5, poll_seconds))
        elif final_status == "FAILED":
            error = "document pipeline reached FAILED"
        else:
            error = f"timeout before searchable terminal status; last={final_status}"
            if last_poll_error is not None:
                error += f"; last_poll_error={last_poll_error}"
        index_ready_ms = (time.perf_counter() - start) * 1000

        return {
            "file": str(path),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload),
            "document_id": document_id,
            "initial_status": initial_status,
            "final_status": final_status,
            "active_version": version,
            "ack_ms": round(ack_ms, 1),
            "status_ready_ms": round(status_ready_ms, 1),
            "index_ready_ms": round(index_ready_ms, 1),
            "poll_http_errors": poll_http_errors,
            "storage": storage,
            "error": error,
        }


async def run(args: argparse.Namespace) -> dict[str, Any]:
    password = os.getenv(args.password_env, "")
    if not password:
        raise RuntimeError(f"set {args.password_env}; password values are never written to output")
    paths = [path.resolve() for path in args.files]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"input files missing: {missing}")

    timeout = httpx.Timeout(args.http_timeout)
    # Benchmarking a loopback service must not be routed through workstation
    # HTTP(S)_PROXY settings, which would measure the proxy instead of FastAPI.
    async with httpx.AsyncClient(
        base_url=args.base_url,
        timeout=timeout,
        trust_env=False,
    ) as client:
        token = await _login_with_retry(
            client,
            username=args.username,
            password=password,
            attempts=max(1, args.login_attempts),
        )
        started = time.perf_counter()
        semaphore = asyncio.Semaphore(max(1, args.concurrency))
        gathered = await asyncio.gather(
            *(
                _upload_and_wait(
                    client,
                    token,
                    path,
                    timeout_seconds=args.pipeline_timeout,
                    poll_seconds=args.poll_interval,
                    storage_settle_seconds=args.storage_settle_timeout,
                    semaphore=semaphore,
                )
                for path in paths
            ),
            return_exceptions=True,
        )
        elapsed = time.perf_counter() - started

    records: list[dict[str, Any]] = []
    for path, item in zip(paths, gathered, strict=True):
        if isinstance(item, BaseException):
            payload = path.read_bytes()
            records.append(
                {
                    "file": str(path),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "bytes": len(payload),
                    "error": f"unhandled sample error: {type(item).__name__}: {item}",
                }
            )
        else:
            records.append(item)

    successful = [record for record in records if record.get("error") is None]
    ack = [float(record["ack_ms"]) for record in records if record.get("ack_ms") is not None]
    ready = [float(record["index_ready_ms"]) for record in successful]
    return {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "git": _git_snapshot(),
        "configuration": {
            "base_url": args.base_url,
            "username": args.username,
            "login_attempts": args.login_attempts,
            "concurrency": args.concurrency,
            "pipeline_timeout_seconds": args.pipeline_timeout,
            "storage_settle_timeout_seconds": args.storage_settle_timeout,
            "poll_interval_seconds": args.poll_interval,
        },
        "summary": {
            "documents": len(records),
            "successful": len(successful),
            "failed": len(records) - len(successful),
            "success_rate": round(len(successful) / len(records), 4) if records else 0.0,
            "ack_p50_ms": _percentile(ack, 0.5),
            "ack_p95_ms": _percentile(ack, 0.95),
            "index_ready_p50_ms": _percentile(ready, 0.5),
            "index_ready_p95_ms": _percentile(ready, 0.95),
            "elapsed_seconds": round(elapsed, 3),
            "throughput_docs_per_minute": round(len(successful) / elapsed * 60, 3) if elapsed else 0.0,
            "child_chunks": sum(int(record.get("storage", {}).get("child_chunks", 0)) for record in successful),
            "vectors": sum(int(record.get("storage", {}).get("vectors", 0)) for record in successful),
        },
        "records": records,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--username", default="admin_demo")
    parser.add_argument("--password-env", default="DEMO_PASSWORD")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--pipeline-timeout", type=float, default=300.0)
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument("--storage-settle-timeout", type=float, default=30.0)
    parser.add_argument("--http-timeout", type=float, default=60.0)
    parser.add_argument("--login-attempts", type=int, default=3)
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    result = asyncio.run(run(args))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    return 0 if result["summary"]["failed"] == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
