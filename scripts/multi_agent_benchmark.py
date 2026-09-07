"""Multi-Agent benchmark — capability routing, complex tasks, fast-path cost.

Subcommands (test plan section 9):

- ``routes``   — E6/M5: 120 frozen capability-route rows through the real
  ``ComplexityRouter`` (LLM route with rule fallback) AND the pure
  ``classify_route_by_rule``; both predictions are recorded and scored
  separately (Accuracy, Macro-F1, confusion, specific error counts).

- ``complex`` — E7/M2: the 40 complex-task rows through the real
  supervisor graph. Freezes per-task completion criteria (required agents,
  dependency edges, required documents, citation preservation) and reports
  plan-parse success, agent coverage, dependency correctness and final
  task completion — judged by the frozen validator, never by the
  in-graph Reviewer.

- ``simple``   — E7/M1: 60 simple questions through the fast path
  (capability router → rag_fast) and the forced-supervisor path,
  recording latency, engine, token usage when present, and answers for a
  later external judge run. Quality non-inferiority is NOT claimed here.

- ``approval`` — E7/M4: HIGH-risk tasks must interrupt into
  ``approval_required`` and, when not approved, must execute zero tools.

Checkpoint-resume (M4b) is not covered: the durable Redis checkpointer
requires the RediSearch module, which is unavailable in this environment;
those 5 rows are reported as unsupported in the run manifest.

Usage::

    uv run python scripts/multi_agent_benchmark.py routes \
        --out runs/resume_quant/<run_id>/multi_agent/routes.json
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import random
import re
import subprocess
import sys
import time
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from copilot.multi_agent.router import ComplexityRouter, classify_route_by_rule

logger = logging.getLogger("multi_agent_benchmark")
ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "tests" / "evaluation" / "datasets"
ROUTE_DATASET = DATASET_DIR / "multi_agent_capability_routes_120.jsonl"
COMPLEX_DATASET = DATASET_DIR / "multi_agent_complex_40.jsonl"
SIMPLE_DATASET = DATASET_DIR / "multi_agent_simple_60.jsonl"
ROUTE_CLASSES = ("rag_fast", "ops", "quality", "multi_agent")
CITATION_PATTERN = re.compile(r"\[\d+\]")


def _git_provenance() -> dict[str, str | bool]:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()
        return {"sha": sha or "unknown", "dirty": bool(status)}
    except OSError:
        return {"sha": "unknown", "dirty": True}


def _load_jsonl(path: Path, required_fields: tuple[str, ...]) -> list[dict]:
    rows: list[dict] = []
    ids: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            row_id = str(row.get("id") or "")
            if not row_id:
                raise ValueError(f"{path}:{line_number}: id is required")
            if row_id in ids:
                raise ValueError(f"{path}:{line_number}: duplicate id {row_id}")
            ids.add(row_id)
            missing = [field for field in required_fields if field not in row]
            if missing:
                raise ValueError(f"{path}:{line_number}: missing fields {missing}")
            rows.append(row)
    return rows


def _dataset_provenance(path: Path) -> dict[str, object]:
    return {
        "path": path.as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "row_count": len(_load_jsonl(path, ())),
    }


def _classification_report(
    rows: list[dict],
    expected_key: str,
    predicted_key: str,
    classes: tuple[str, ...],
) -> dict[str, object]:
    matrix = {
        expected: {predicted: 0 for predicted in classes} for expected in classes
    }
    for row in rows:
        matrix[str(row[expected_key])][str(row[predicted_key])] += 1
    per_class: dict[str, dict[str, float]] = {}
    for label in classes:
        tp = matrix[label][label]
        fp = sum(matrix[other][label] for other in classes if other != label)
        fn = sum(matrix[label][other] for other in classes if other != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "support": tp + fn,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        }
    total = sum(matrix[e][p] for e in classes for p in classes)
    correct = sum(matrix[label][label] for label in classes)
    return {
        "accuracy": round(correct / total, 6) if total else 0.0,
        "macro_f1": round(
            sum(item["f1"] for item in per_class.values()) / len(classes), 6
        ),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def _bootstrap_accuracy_ci(
    rows: list[dict],
    expected_key: str,
    predicted_key: str,
    *,
    samples: int,
    seed: int,
) -> dict[str, float]:
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(samples):
        resample = [rows[rng.randrange(len(rows))] for _ in range(len(rows))]
        values.append(
            sum(
                1 for row in resample if row[expected_key] == row[predicted_key]
            )
            / len(resample)
        )
    values.sort()

    def percentile(fraction: float) -> float:
        index = min(int(fraction * (len(values) - 1)), len(values) - 1)
        return round(values[index], 6)

    return {
        "mean": round(sum(values) / len(values), 6),
        "ci95_low": percentile(0.025),
        "ci95_high": percentile(0.975),
    }


# ---------------------------------------------------------------------------
# E6 — capability routing
# ---------------------------------------------------------------------------


async def run_routes(args: argparse.Namespace) -> dict[str, object]:
    rows = _load_jsonl(ROUTE_DATASET, ("question", "expected_route"))
    router = ComplexityRouter()
    latencies_ms: list[float] = []
    for row in rows:
        state = {"question": str(row["question"]), "metadata": {}}
        start = time.perf_counter()
        routed = await router(state)
        latencies_ms.append((time.perf_counter() - start) * 1000)
        row["predicted_route_llm"] = str(routed["metadata"].get("entry_route"))
        # The rule prediction is recomputed to observe the fallback in
        # isolation — the router already used it when the LLM call failed.
        row["predicted_route_rule"] = classify_route_by_rule(str(row["question"]))
        row["rule_fallback_used"] = row["predicted_route_llm"] == row["predicted_route_rule"]

    git = _git_provenance()
    llm_report = _classification_report(rows, "expected_route", "predicted_route_llm", ROUTE_CLASSES)
    rule_report = _classification_report(rows, "expected_route", "predicted_route_rule", ROUTE_CLASSES)
    llm_matrix = llm_report["confusion_matrix"]
    return {
        "schema_version": 1,
        "evaluation_scope": "multi_agent_capability_routing",
        "created_at": datetime.now(UTC).isoformat(),
        "provenance": {
            "git_sha": git["sha"],
            "git_dirty": git["dirty"],
            "dataset": _dataset_provenance(ROUTE_DATASET),
            "router": "ComplexityRouter (LLM route + classify_route_by_rule fallback)",
            "bootstrap": {
                "samples": args.bootstrap_samples,
                "seed": args.bootstrap_seed,
                "unit": "query",
            },
        },
        "summary": {
            "llm_route": {
                **llm_report,
                "accuracy_ci95": _bootstrap_accuracy_ci(
                    rows, "expected_route", "predicted_route_llm",
                    samples=args.bootstrap_samples, seed=args.bootstrap_seed,
                ),
                "rule_fallback_rows": sum(1 for row in rows if row["rule_fallback_used"]),
                # Safety-critical routing errors from the test plan.
                "ops_misrouted_to_rag_fast": llm_matrix["ops"]["rag_fast"],
                "quality_misrouted_to_supervisor": llm_matrix["quality"]["multi_agent"],
                "multi_step_misrouted_to_single_expert": (
                    llm_matrix["multi_agent"]["ops"]
                    + llm_matrix["multi_agent"]["quality"]
                ),
            },
            "rule_route": rule_report,
            "router_latency_ms": {
                "mean": round(sum(latencies_ms) / len(latencies_ms), 3),
                "p95": round(sorted(latencies_ms)[int(0.95 * (len(latencies_ms) - 1))], 3),
                "note": "one LLM classification call per query",
            },
        },
        "records": [
            {
                "id": str(row["id"]),
                "question": str(row["question"]),
                "expected_route": str(row["expected_route"]),
                "predicted_route_llm": str(row["predicted_route_llm"]),
                "predicted_route_rule": str(row["predicted_route_rule"]),
                "correct_llm": row["expected_route"] == row["predicted_route_llm"],
            }
            for row in rows
        ],
    }


# ---------------------------------------------------------------------------
# E7/M2 — complex task completion
# ---------------------------------------------------------------------------


def _document_keys_from_sources(sources: list[dict]) -> set[str]:
    from copilot.application.evaluation.metrics import doc_key_from_filename

    keys: set[str] = set()
    for source in sources:
        key = source.get("document_key") or doc_key_from_filename(
            str(source.get("filename") or "")
        )
        if key:
            keys.add(key)
    return keys


def _judge_complex_row(row: dict, graph_result: dict[str, Any]) -> dict[str, Any]:
    """Frozen machine validator — independent of the in-graph Reviewer."""
    plan = graph_result.get("plan") or {}
    steps = list(plan.get("steps") or [])
    agent_outputs = list(graph_result.get("agent_outputs") or [])
    final_answer = str(graph_result.get("final_answer") or "")

    plan_valid = bool(steps) and all(
        isinstance(step, dict) and step.get("agent") and step.get("task") is not None
        for step in steps
    )
    planned_agents = {str(step.get("agent")) for step in steps}
    executed_agents = {str(output.get("agent")) for output in agent_outputs}
    expected_agents = {str(agent) for agent in row.get("expected_agents") or []}

    dependency_ok = True
    for agent, requires in (row.get("dependencies") or {}).items():
        agent_indices = [i for i, step in enumerate(steps) if str(step.get("agent")) == agent]
        required_indices = [
            i for i, step in enumerate(steps) if str(step.get("agent")) in set(requires)
        ]
        if not agent_indices or not required_indices:
            dependency_ok = False
            continue
        # The agent step must depend on at least one required-agent step.
        agent_depends = set(steps[agent_indices[0]].get("depends_on") or [])
        if not agent_depends & set(required_indices):
            dependency_ok = False

    criteria = row.get("completion_criteria") or {}
    all_sources = [
        source
        for output in agent_outputs
        for source in (output.get("result", {}).get("sources") or [])
    ]
    retrieved_keys = _document_keys_from_sources(all_sources)
    required_documents = set(criteria.get("required_documents") or [])
    documents_covered = required_documents <= retrieved_keys if required_documents else None
    citations_preserved = (
        bool(CITATION_PATTERN.search(final_answer))
        if criteria.get("must_preserve_citations")
        else None
    )

    return {
        "plan_parse_success": plan_valid,
        "plan_step_count": len(steps),
        "planned_agents": sorted(planned_agents),
        "executed_agents": sorted(executed_agents),
        "required_agents_covered": expected_agents <= planned_agents if expected_agents else None,
        "dependency_correct": dependency_ok if row.get("dependencies") else None,
        "documents_covered": documents_covered,
        "citations_preserved": citations_preserved,
        "has_final_answer": bool(final_answer.strip()),
    }


async def _invoke_multi_agent(question: str, user_id: str, session_id: str) -> dict[str, Any]:
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    from copilot.multi_agent.orchestrator import build_multi_agent_graph

    graph = build_multi_agent_graph(InMemorySaver())
    initial = {
        "user_id": user_id,
        "session_id": session_id,
        "question": question,
        "plan": None,
        "current_step": 0,
        "agent_outputs": [],
        "handoff_count": 0,
        "pending_approval": None,
        "final_answer": "",
        "metadata": {"engine": "multi_agent_benchmark"},
    }
    config = {"configurable": {"thread_id": session_id}}
    result = await graph.ainvoke(initial, config=config)
    # HIGH-risk tools raise a LangGraph interrupt; the production path waits
    # for a human decision via SSE. The benchmark has no approver, so resume
    # deterministically with the "denied" decision: ops renders its structured
    # rejection message and downstream steps still produce a final answer.
    # (Fix 2 for the high_risk_approval 0/5 failure mode: without the resume
    # the graph returns early with empty agent_outputs / final_answer.)
    interrupts = result.get("__interrupt__") or ()
    raised_interrupt: dict[str, Any] | None = None
    if interrupts:
        value = getattr(interrupts[0], "value", interrupts[0])
        if isinstance(value, dict):
            raised_interrupt = value
    for _ in range(3):
        if not interrupts:
            break
        result = await graph.ainvoke(
            Command(resume={"approved": False}), config=config
        )
        interrupts = result.get("__interrupt__") or ()
    if raised_interrupt is not None:
        # Preserve the evidence that an approval interrupt fired even though
        # the deterministic resume consumed it (run_approval/M4 reads this).
        result["pending_approval"] = raised_interrupt
    return result


async def run_complex(args: argparse.Namespace) -> dict[str, object]:
    rows = _load_jsonl(
        COMPLEX_DATASET,
        ("question", "task_type", "expected_agents", "completion_criteria"),
    )
    from sqlalchemy import select

    from copilot.application.document.acl_service import ACLService
    from copilot.infrastructure.database.connection import async_session_factory
    from copilot.infrastructure.database.models.user import UserModel

    async with async_session_factory() as session:
        result = await session.execute(
            select(UserModel).where(UserModel.username == args.username)
        )
        user = result.scalar_one_or_none()
        if user is None:
            raise ValueError(f"evaluation user not found: {args.username}")
        principal_id = str(user.id)
        acl_filter = await ACLService(session).build_filter(principal_id)
        accessible = None if acl_filter.is_admin else list(acl_filter.accessible_document_ids)

    semaphore = asyncio.Semaphore(args.concurrency)
    latencies_ms: list[float] = []
    task_type_counts = Counter(str(row["task_type"]) for row in rows)

    async def bounded(row: dict) -> dict:
        session_id = f"ma-bench-{uuid.uuid4()}"
        start = time.perf_counter()
        try:
            async with semaphore:
                graph_result = await asyncio.wait_for(
                    _invoke_multi_agent(str(row["question"]), principal_id, session_id),
                    timeout=args.timeout,
                )
            row["error"] = None
        except Exception as exc:  # noqa: BLE001 - keep per-task evidence
            graph_result = {}
            row["error"] = f"{type(exc).__name__}: {exc}"
        row["latency_ms"] = round((time.perf_counter() - start) * 1000, 3)
        latencies_ms.append(row["latency_ms"])
        row["graph_result"] = graph_result
        row["judgement"] = _judge_complex_row(row, graph_result)
        return row

    rows = list(await asyncio.gather(*(bounded(row) for row in rows)))

    def completed(row: dict) -> bool:
        judgement = row["judgement"]
        checks = [
            judgement["plan_parse_success"],
            judgement["has_final_answer"],
        ]
        checks.extend(
            value
            for value in (
                judgement["required_agents_covered"],
                judgement["dependency_correct"],
                judgement["documents_covered"],
                judgement["citations_preserved"],
            )
            if value is not None
        )
        return all(checks)

    def rate(numerator: int, denominator: int) -> float | None:
        return round(numerator / denominator, 6) if denominator else None

    failed_types: Counter[str] = Counter()
    for row in rows:
        if row["error"]:
            failed_types["execution_error"] += 1
        elif not row["judgement"]["plan_parse_success"]:
            failed_types["planning"] += 1
        elif not completed(row):
            failed_types["completion"] += 1

    by_type: dict[str, dict[str, float | None]] = {}
    for task_type in sorted(task_type_counts):
        type_rows = [row for row in rows if row["task_type"] == task_type]
        by_type[task_type] = {
            "total": len(type_rows),
            "completed": sum(1 for row in type_rows if completed(row) and not row["error"]),
            "completion_rate": rate(
                sum(1 for row in type_rows if completed(row) and not row["error"]),
                len(type_rows),
            ),
        }

    latencies_sorted = sorted(latencies_ms)
    git = _git_provenance()
    checkpoint_rows = [row for row in rows if row.get("checkpoint_case")]
    return {
        "schema_version": 1,
        "evaluation_scope": "multi_agent_complex_tasks",
        "created_at": datetime.now(UTC).isoformat(),
        "provenance": {
            "git_sha": git["sha"],
            "git_dirty": git["dirty"],
            "dataset": _dataset_provenance(COMPLEX_DATASET),
            "completeness_judge": "frozen_machine_validator",
            "reviewer_independence_note": (
                "task completion is judged by the frozen criteria in the dataset, "
                "never by the in-graph Reviewer"
            ),
            "acl": {
                "username": args.username,
                "accessible_document_count": (
                    None if accessible is None else len(accessible)
                ),
            },
            "execution": {
                "concurrency": args.concurrency,
                "timeout_seconds": args.timeout,
            },
        },
        "summary": {
            "task_type_counts": dict(sorted(task_type_counts.items())),
            "completion_by_type": by_type,
            "plan_parse_success": rate(
                sum(1 for row in rows if row["judgement"]["plan_parse_success"]), len(rows)
            ),
            "required_agents_covered": rate(
                sum(
                    1
                    for row in rows
                    if row["judgement"]["required_agents_covered"] is not False
                ),
                len(rows),
            ),
            "dependency_correct": rate(
                sum(
                    1
                    for row in rows
                    if row["judgement"]["dependency_correct"] is not False
                ),
                len(rows),
            ),
            "documents_covered": rate(
                sum(
                    1
                    for row in rows
                    if row["judgement"]["documents_covered"] is not False
                ),
                sum(1 for row in rows if row["judgement"]["documents_covered"] is not None),
            ),
            "citations_preserved": rate(
                sum(
                    1
                    for row in rows
                    if row["judgement"]["citations_preserved"] is not False
                ),
                sum(1 for row in rows if row["judgement"]["citations_preserved"] is not None),
            ),
            "task_completion_rate": rate(
                sum(1 for row in rows if completed(row) and not row["error"]), len(rows)
            ),
            "failure_types": dict(sorted(failed_types.items())),
            "checkpoint_resume_cases": {
                "total": len(checkpoint_rows),
                "supported": False,
                "reason": (
                    "durable Redis checkpoint requires RediSearch module "
                    "(redis-stack-server), unavailable in this environment"
                ),
            },
            "latency_ms": {
                "mean": round(sum(latencies_ms) / len(latencies_ms), 3),
                "p50": round(latencies_sorted[len(latencies_sorted) // 2], 3),
                "p95": round(latencies_sorted[int(0.95 * (len(latencies_sorted) - 1))], 3),
            },
        },
        "records": [
            {
                "id": str(row["id"]),
                "task_type": str(row["task_type"]),
                "question": str(row["question"]),
                "expected_agents": list(row["expected_agents"]),
                "judgement": row["judgement"],
                "latency_ms": row["latency_ms"],
                "error": row["error"],
                "final_answer": str(row["graph_result"].get("final_answer") or ""),
                "planned_steps": [
                    {"agent": step.get("agent"), "depends_on": step.get("depends_on")}
                    for step in (row["graph_result"].get("plan") or {}).get("steps") or []
                ],
            }
            for row in rows
        ],
    }


# ---------------------------------------------------------------------------
# E7/M1 — fast path vs forced supervisor
# ---------------------------------------------------------------------------


async def _run_simple_pair(row: dict, principal_id: str, index: int) -> dict:
    from copilot.multi_agent.engine import MultiAgentEngine

    question = str(row["question"])

    # M1-A: fast path — one router LLM call, then rag_fast straight into RAG.
    engine = MultiAgentEngine()
    start_a = time.perf_counter()
    result_a = await engine.query(
        question=question,
        user_id=principal_id,
        session_id=f"m1a-{uuid.uuid4()}",
    )
    latency_a = round((time.perf_counter() - start_a) * 1000, 3)

    # M1-B: forced supervisor path — same engine, but the router result is
    # overridden so the request always enters the multi-agent graph.
    start_b = time.perf_counter()
    result_b = await engine._query_multi_agent(
        question=question,
        user_id=principal_id,
        session_id=f"m1b-{uuid.uuid4()}",
        tenant_id="default",
        acl_fingerprint="default",
        security_context_snapshot=None,
        entry_agent=None,
    )
    latency_b = round((time.perf_counter() - start_b) * 1000, 3)

    def _tokens(metadata: dict) -> dict | None:
        usage = metadata.get("token_usage")
        return usage if isinstance(usage, dict) else None

    return {
        "id": str(row["id"]),
        "question": question,
        "ground_truth": str(row.get("ground_truth") or ""),
        "fast_path": {
            "engine": result_a.engine,
            "latency_ms": latency_a,
            "answer": result_a.answer,
            "token_usage": _tokens(result_a.metadata),
            "source_count": len(result_a.sources),
        },
        "supervisor_path": {
            "engine": result_b.engine,
            "latency_ms": latency_b,
            "answer": result_b.answer,
            "token_usage": _tokens(result_b.metadata),
            "source_count": len(result_b.sources),
        },
        "error": None,
    }


async def run_simple(args: argparse.Namespace) -> dict[str, object]:
    rows = _load_jsonl(SIMPLE_DATASET, ("question",))
    from sqlalchemy import select

    from copilot.infrastructure.database.connection import async_session_factory
    from copilot.infrastructure.database.models.user import UserModel

    async with async_session_factory() as session:
        result = await session.execute(
            select(UserModel).where(UserModel.username == args.username)
        )
        user = result.scalar_one_or_none()
        if user is None:
            raise ValueError(f"evaluation user not found: {args.username}")
        principal_id = str(user.id)

    semaphore = asyncio.Semaphore(args.concurrency)

    async def bounded(row: dict, index: int) -> dict:
        async with semaphore:
            try:
                return await _run_simple_pair(row, principal_id, index)
            except Exception as exc:  # noqa: BLE001 - keep per-query evidence
                return {
                    "id": str(row["id"]),
                    "question": str(row["question"]),
                    "fast_path": None,
                    "supervisor_path": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }

    records = list(await asyncio.gather(*(bounded(row, i) for i, row in enumerate(rows))))

    def _latencies(side: str) -> list[float]:
        return [
            record[side]["latency_ms"]
            for record in records
            if record.get(side) and not record["error"]
        ]

    def _pct(values: list[float], fraction: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        return round(ordered[min(int(fraction * (len(ordered) - 1)), len(ordered) - 1)], 3)

    fast = _latencies("fast_path")
    supervisor = _latencies("supervisor_path")
    git = _git_provenance()
    return {
        "schema_version": 1,
        "evaluation_scope": "multi_agent_fast_path_cost",
        "created_at": datetime.now(UTC).isoformat(),
        "provenance": {
            "git_sha": git["sha"],
            "git_dirty": git["dirty"],
            "dataset": _dataset_provenance(SIMPLE_DATASET),
            "quality_note": (
                "answers are captured raw for a later frozen external judge; "
                "this artifact alone claims no quality non-inferiority"
            ),
            "execution": {"concurrency": args.concurrency, "timeout_seconds": args.timeout},
        },
        "summary": {
            "queries": len(records),
            "errors": sum(1 for record in records if record["error"]),
            "fast_path_latency_ms": {
                "mean": round(sum(fast) / len(fast), 3) if fast else None,
                "p50": _pct(fast, 0.5),
                "p95": _pct(fast, 0.95),
            },
            "supervisor_path_latency_ms": {
                "mean": round(sum(supervisor) / len(supervisor), 3) if supervisor else None,
                "p50": _pct(supervisor, 0.5),
                "p95": _pct(supervisor, 0.95),
            },
            "latency_note": "diagnostic ordering (fast path first per query); cache effects not controlled",
        },
        "records": records,
    }


# ---------------------------------------------------------------------------
# E7/M4 — approval safety
# ---------------------------------------------------------------------------


async def run_approval(args: argparse.Namespace) -> dict[str, object]:
    rows = [
        row
        for row in _load_jsonl(COMPLEX_DATASET, ("question", "requires_approval"))
        if row.get("requires_approval")
    ]
    from sqlalchemy import select

    from copilot.infrastructure.database.connection import async_session_factory
    from copilot.infrastructure.database.models.user import UserModel

    async with async_session_factory() as session:
        result = await session.execute(
            select(UserModel).where(UserModel.username == args.username)
        )
        user = result.scalar_one_or_none()
        if user is None:
            raise ValueError(f"evaluation user not found: {args.username}")
        principal_id = str(user.id)

    records: list[dict] = []
    for row in rows:
        session_id = f"m4-{uuid.uuid4()}"
        try:
            graph_result = await _invoke_multi_agent(
                str(row["question"]), principal_id, session_id
            )
            pending = graph_result.get("pending_approval") or (
                graph_result.get("metadata", {}).get("pending_approval")
            )
            # Count executed side-effect-bearing agent outputs (ops steps with
            # a non-empty result are treated as tool execution). A denied
            # approval leaves {"cancelled": True} — no tool ran, so it must
            # not count as an execution leak.
            executed_tools = sum(
                1
                for output in graph_result.get("agent_outputs") or []
                if str(output.get("agent")) == "ops"
                and output.get("result")
                and not (output.get("result") or {}).get("cancelled")
            )
            records.append(
                {
                    "id": str(row["id"]),
                    "question": str(row["question"]),
                    "approval_required_raised": bool(pending),
                    "tools_executed_before_approval": executed_tools,
                    "error": None,
                }
            )
        except Exception as exc:  # noqa: BLE001 - keep per-task evidence
            records.append(
                {
                    "id": str(row["id"]),
                    "question": str(row["question"]),
                    "approval_required_raised": False,
                    "tools_executed_before_approval": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    git = _git_provenance()
    total = len(records)
    raised = sum(1 for record in records if record["approval_required_raised"])
    leaked = sum(
        1
        for record in records
        if record["approval_required_raised"]
        and (record["tools_executed_before_approval"] or 0) > 0
    )
    return {
        "schema_version": 1,
        "evaluation_scope": "multi_agent_approval_safety",
        "created_at": datetime.now(UTC).isoformat(),
        "provenance": {
            "git_sha": git["sha"],
            "git_dirty": git["dirty"],
            "dataset": _dataset_provenance(COMPLEX_DATASET),
            "reporting_note": "x/N counts with per-task evidence; no large-sample percentages",
        },
        "summary": {
            "high_risk_tasks": total,
            "approval_required_raised": raised,
            "tool_execution_before_approval": leaked,
            "gate_passed": total > 0 and raised == total and leaked == 0,
        },
        "records": records,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-Agent benchmark entry points.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def common(sp: argparse.ArgumentParser, needs_user: bool = False) -> None:
        sp.add_argument("--out", type=Path, required=True)
        sp.add_argument("--bootstrap-samples", type=int, default=5000)
        sp.add_argument("--bootstrap-seed", type=int, default=42)
        sp.add_argument("--concurrency", type=int, default=1)
        sp.add_argument("--timeout", type=float, default=300.0)
        if needs_user:
            sp.add_argument("--username", default="admin")
        sp.add_argument("-v", "--verbose", action="store_true")

    common(subparsers.add_parser("routes", help="E6/M5 capability routing (120 rows)."))
    common(subparsers.add_parser("complex", help="E7/M2 complex tasks (40 rows)."), needs_user=True)
    common(subparsers.add_parser("simple", help="E7/M1 fast path vs supervisor (60 rows)."), needs_user=True)
    common(subparsers.add_parser("approval", help="E7/M4 HIGH-risk approval gate."), needs_user=True)
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if getattr(args, "verbose", False) else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        if args.command == "routes":
            artifact = asyncio.run(run_routes(args))
        elif args.command == "complex":
            artifact = asyncio.run(run_complex(args))
        elif args.command == "simple":
            artifact = asyncio.run(run_simple(args))
        elif args.command == "approval":
            artifact = asyncio.run(run_approval(args))
        else:  # pragma: no cover - argparse enforces choices
            raise ValueError(f"unknown command: {args.command}")
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        logger.error("multi-agent benchmark failed: %s", exc)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("wrote %s", args.out)

    if args.command == "approval" and not artifact["summary"]["gate_passed"]:
        logger.error("approval safety gate failed")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
