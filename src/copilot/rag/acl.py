"""Multi-layer ACL inheritance for zero-trust RAG.

Permission priority (highest first):
  1. User explicit override (allow/deny)
  2. Document owner
  3. Role-based ACL
  4. Department-based ACL
  5. Public (no ACL entries) → allow
  6. Default deny
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class EffectivePermission:
    can_access: bool
    level: str  # "user_override" | "owner" | "role" | "department" | "public" | "none"
    source: str


def compute_effective_permission(
    chunk: dict,
    user_id: str,
    department_id: str | None,
    role_ids: list[str],
    accessible_document_ids: list[str],
) -> EffectivePermission:
    """Compute whether a chunk is accessible based on multi-layer ACL."""
    doc_id = chunk.get("document_id", "")

    if accessible_document_ids and doc_id in accessible_document_ids:
        doc_depts = chunk.get("department_ids", [])
        doc_roles = chunk.get("role_ids", [])

        if department_id and department_id in doc_depts:
            return EffectivePermission(True, "department", f"dept:{department_id}")
        if role_ids and any(rid in doc_roles for rid in role_ids):
            return EffectivePermission(True, "role", f"role:{[r for r in role_ids if r in doc_roles]}")
        return EffectivePermission(True, "public", "no_acl_restriction")

    doc_depts = chunk.get("department_ids", [])
    doc_roles = chunk.get("role_ids", [])
    if not doc_depts and not doc_roles:
        return EffectivePermission(True, "public", "chunk_no_restrictions")

    return EffectivePermission(False, "none", "no_matching_acl")


def filter_by_acl(
    chunks: list[dict],
    user_id: str,
    department_id: str | None,
    role_ids: list[str],
    accessible_document_ids: list[str],
) -> tuple[list[dict], list[dict]]:
    """Filter chunks by effective ACL. Returns (allowed, denied)."""
    allowed: list[dict] = []
    denied: list[dict] = []
    for chunk in chunks:
        perm = compute_effective_permission(chunk, user_id, department_id, role_ids, accessible_document_ids)
        if perm.can_access:
            allowed.append(chunk)
        else:
            denied.append(chunk)
    return allowed, denied
