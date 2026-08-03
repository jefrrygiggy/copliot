"""Hermetic validation for the demonstration seed manifest."""

from scripts.seed_demo import (
    DOCUMENTS,
    GOLDEN_DATASET,
    ROLES,
    USERS,
    demo_id,
    validate_seed_plan,
)


def test_demo_seed_manifest_is_valid() -> None:
    validate_seed_plan()


def test_demo_seed_ids_are_stable_and_unique() -> None:
    first = [demo_id("document", item.key) for item in DOCUMENTS]
    second = [demo_id("document", item.key) for item in DOCUMENTS]
    assert first == second
    assert len(first) == len(set(first))


def test_demo_accounts_cover_primary_workspaces() -> None:
    roles = {role for user in USERS for role in user.roles}
    assert {"ADMIN", "ENGINEER", "KNOWLEDGE_MANAGER", "FINANCE"} <= roles


def test_developer_capabilities_are_not_granted_to_business_roles() -> None:
    developer_permissions = {"rag:query", "tool:execute", "observability:read"}
    assert developer_permissions <= set(ROLES["ENGINEER"][1])
    assert not developer_permissions.intersection(ROLES["FINANCE"][1])
    assert not developer_permissions.intersection(ROLES["HR"][1])


def test_content_backlog_is_owned_by_knowledge_operations() -> None:
    gap_permissions = {"gap:read", "gap:write"}
    assert gap_permissions <= set(ROLES["KNOWLEDGE_MANAGER"][1])
    assert not gap_permissions.intersection(ROLES["ENGINEER"][1])
    assert not gap_permissions.intersection(ROLES["FINANCE"][1])
    assert not gap_permissions.intersection(ROLES["HR"][1])


def test_default_roles_stay_focused_on_core_workflows() -> None:
    assert set(ROLES) == {"ADMIN", "ENGINEER", "KNOWLEDGE_MANAGER", "FINANCE", "HR"}


def test_demo_documents_cover_public_department_and_role_acl() -> None:
    assert any(not item.department_acl and not item.role_acl for item in DOCUMENTS)
    assert any(item.department_acl for item in DOCUMENTS)
    assert any(item.role_acl for item in DOCUMENTS)


def test_demo_knowledge_base_is_detailed_enough_for_walkthrough() -> None:
    assert len(DOCUMENTS) >= 14
    assert sum(1 for item in DOCUMENTS if not item.department_acl and not item.role_acl) >= 8
    assert len(GOLDEN_DATASET.read_text(encoding="utf-8").splitlines()) >= 35
