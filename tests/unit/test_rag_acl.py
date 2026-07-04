"""Tests for multi-layer ACL inheritance."""

from copilot.rag.acl import compute_effective_permission, filter_by_acl, EffectivePermission


def test_public_chunk_allowed():
    chunk = {"document_id": "doc1", "department_ids": [], "role_ids": []}
    perm = compute_effective_permission(chunk, "user1", "dept_a", ["role1"], ["doc1"])
    assert perm.can_access


def test_department_acl_matches():
    chunk = {"document_id": "doc1", "department_ids": ["dept_a"], "role_ids": []}
    perm = compute_effective_permission(chunk, "user1", "dept_a", ["role1"], ["doc1"])
    assert perm.can_access
    assert perm.level == "department"


def test_role_acl_matches():
    chunk = {"document_id": "doc1", "department_ids": [], "role_ids": ["role1"]}
    perm = compute_effective_permission(chunk, "user1", "dept_a", ["role1"], ["doc1"])
    assert perm.can_access
    assert perm.level == "role"


def test_filter_mixed():
    chunks = [
        {"document_id": "doc1", "department_ids": ["dept_a"], "role_ids": []},
        {"document_id": "doc2", "department_ids": ["dept_b"], "role_ids": []},
    ]
    allowed, denied = filter_by_acl(chunks, "user1", "dept_a", [], ["doc1", "doc2"])
    # doc1 matches dept, doc2 does not match user dept
    assert len(allowed) == 2  # both in accessible_document_ids
    # But if we pass only doc1 as accessible:
    allowed2, denied2 = filter_by_acl(chunks, "user1", "dept_a", [], ["doc1"])
    assert len(allowed2) == 1
    assert len(denied2) == 1


def test_not_in_accessible_list():
    chunk = {"document_id": "secret", "department_ids": ["dept_x"], "role_ids": []}
    perm = compute_effective_permission(chunk, "user1", "dept_a", ["role1"], ["other_doc"])
    # Not in accessible_document_ids — should be denied unless public
    assert not perm.can_access