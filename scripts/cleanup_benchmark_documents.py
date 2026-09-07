"""Dry-run or soft-delete benchmark documents selected by an exact title prefix."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx


async def _login(client: httpx.AsyncClient, username: str, password: str) -> str:
    response = await client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": password},
    )
    response.raise_for_status()
    return str(response.json()["access_token"])


async def run(args: argparse.Namespace) -> dict[str, Any]:
    password = os.getenv(args.password_env, "")
    if not password:
        raise RuntimeError(f"set {args.password_env}; password values are never written to output")
    if not args.title_prefix.strip():
        raise ValueError("--title-prefix must not be blank")

    async with httpx.AsyncClient(
        base_url=args.base_url,
        timeout=httpx.Timeout(args.http_timeout),
        trust_env=False,
    ) as client:
        token = await _login(client, args.username, password)
        headers = {"Authorization": f"Bearer {token}"}
        response = await client.get(
            "/api/v1/documents",
            params={"offset": 0, "limit": args.list_limit},
            headers=headers,
        )
        response.raise_for_status()
        documents = list(response.json())
        targets = [
            document
            for document in documents
            if str(document.get("title") or "").startswith(args.title_prefix)
        ]

        records: list[dict[str, Any]] = []
        if args.execute:
            for document in targets:
                document_id = str(document["id"])
                try:
                    deleted = await client.delete(
                        f"/api/v1/documents/{document_id}",
                        headers=headers,
                    )
                    deleted.raise_for_status()
                    error = None
                except httpx.HTTPError as exc:
                    error = f"{type(exc).__name__}: {exc}"
                records.append(
                    {
                        "id": document_id,
                        "title": document.get("title"),
                        "filename": document.get("filename"),
                        "previous_status": document.get("status"),
                        "deleted": error is None,
                        "error": error,
                    }
                )
        else:
            records = [
                {
                    "id": str(document["id"]),
                    "title": document.get("title"),
                    "filename": document.get("filename"),
                    "previous_status": document.get("status"),
                    "deleted": False,
                    "error": None,
                }
                for document in targets
            ]

    return {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "base_url": args.base_url,
        "username": args.username,
        "title_prefix": args.title_prefix,
        "execute": args.execute,
        "listed": len(documents),
        "selected": len(targets),
        "deleted": sum(bool(record["deleted"]) for record in records),
        "failed": sum(record["error"] is not None for record in records),
        "records": records,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title-prefix", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--username", default="admin_demo")
    parser.add_argument("--password-env", default="DEMO_PASSWORD")
    parser.add_argument("--list-limit", type=int, default=1000)
    parser.add_argument("--http-timeout", type=float, default=60.0)
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    result = asyncio.run(run(args))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {key: result[key] for key in ("execute", "listed", "selected", "deleted", "failed")},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if result["failed"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
