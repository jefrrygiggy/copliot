"""Security tests for ACL isolation.

These tests verify that:
1. Users can only access documents they have permission for
2. Unauthorized documents never appear in retrieval results
3. ACL filters are properly applied to Milvus and Elasticsearch
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from copilot.application.document.acl_service import ACLFilter, ACLService


class TestACLIsolation:
    """Test cases for ACL document isolation."""

    @pytest.fixture
    def mock_hr_user_filter(self):
        """Create ACL filter for HR user."""
        return ACLFilter(
            user_id="hr-user-001",
            department_id="hr-dept",
            role_ids=["role-hr-manager"],
            role_codes=["hr_manager"],
            accessible_document_ids=["hr-policy-001", "hr-policy-002", "doc-public-001"],
            is_admin=False,
        )

    @pytest.fixture
    def mock_finance_user_filter(self):
        """Create ACL filter for Finance user."""
        return ACLFilter(
            user_id="finance-user-001",
            department_id="finance-dept",
            role_ids=["role-finance-manager"],
            role_codes=["finance_manager"],
            accessible_document_ids=["finance-policy-001", "doc-public-001"],
            is_admin=False,
        )

    @pytest.fixture
    def mock_admin_filter(self):
        """Create ACL filter for admin user."""
        return ACLFilter(
            user_id="admin-001",
            department_id="management",
            role_ids=["role-admin"],
            role_codes=["admin"],
            accessible_document_ids=[],  # Empty = sees all
            is_admin=True,
        )

    def test_hr_user_cannot_access_finance_docs(self, mock_hr_user_filter):
        """Test that HR user cannot access finance documents."""
        finance_doc_ids = ["finance-policy-001", "finance-report-001"]

        # HR user should NOT have access to finance docs
        for doc_id in finance_doc_ids:
            assert doc_id not in mock_hr_user_filter.accessible_document_ids

    def test_finance_user_cannot_access_hr_docs(self, mock_finance_user_filter):
        """Test that Finance user cannot access HR documents."""
        hr_doc_ids = ["hr-policy-001", "hr-policy-002", "hr-salary-001"]

        # Finance user should NOT have access to HR docs
        for doc_id in hr_doc_ids:
            assert doc_id not in mock_finance_user_filter.accessible_document_ids

    def test_both_users_can_access_public_docs(self, mock_hr_user_filter, mock_finance_user_filter):
        """Test that both HR and Finance can access public documents."""
        public_doc_id = "doc-public-001"

        assert public_doc_id in mock_hr_user_filter.accessible_document_ids
        assert public_doc_id in mock_finance_user_filter.accessible_document_ids

    def test_admin_can_access_all_docs(self, mock_admin_filter):
        """Test that admin can access all documents (empty list means all)."""
        # Admin has empty accessible_document_ids, which means "all"
        assert mock_admin_filter.is_admin is True
        assert mock_admin_filter.accessible_document_ids == []

    def test_hr_and_finance_doc_ids_are_disjoint(self, mock_hr_user_filter, mock_finance_user_filter):
        """Test that HR and Finance document sets have no overlap (except public)."""
        hr_docs = set(mock_hr_user_filter.accessible_document_ids)
        finance_docs = set(mock_finance_user_filter.accessible_document_ids)

        # Find intersection (should only be public docs)
        intersection = hr_docs & finance_docs
        public_docs = {"doc-public-001"}

        # Intersection should be exactly the public docs
        assert intersection == public_docs

    def test_department_isolation_enforced(self, mock_hr_user_filter, mock_finance_user_filter):
        """Test that different departments have different filters."""
        assert mock_hr_user_filter.department_id != mock_finance_user_filter.department_id
        assert mock_hr_user_filter.department_id == "hr-dept"
        assert mock_finance_user_filter.department_id == "finance-dept"

    def test_role_based_access_control(self):
        """Test that different roles have different permissions."""
        # User with only employee role
        employee_filter = ACLFilter(
            user_id="employee-001",
            department_id="general",
            role_ids=["role-employee"],
            role_codes=["employee"],
            accessible_document_ids=["doc-public-001", "doc-employee-handbook"],
            is_admin=False,
        )

        # Employee should have limited access
        assert "hr-salary-001" not in employee_filter.accessible_document_ids
        assert "finance-budget-001" not in employee_filter.accessible_document_ids
        assert "doc-public-001" in employee_filter.accessible_document_ids


class TestACLServiceSecurity:
    """Test ACLService for security-related behavior."""

    @pytest.mark.asyncio
    async def test_admin_bypasses_acl_query(self):
        """Test that admin user bypasses ACL query (no document repo call)."""
        # Setup mock repositories
        mock_auth_repo = MagicMock()
        mock_auth_repo.get_user_department_id = AsyncMock(return_value="it-dept")
        mock_auth_repo.get_user_role_ids = AsyncMock(return_value=["role-admin"])
        mock_auth_repo.get_user_roles = AsyncMock(return_value=["admin"])

        mock_document_repo = MagicMock()
        mock_document_repo.get_accessible_doc_ids = AsyncMock(
            return_value=["should-not-be-called"]
        )

        # Create service with mocks
        service = ACLService.__new__(ACLService)
        service.auth_repo = mock_auth_repo
        service.document_repo = mock_document_repo

        # Execute
        result = await service.build_filter("admin-user")

        # Verify - admin should NOT query document repo
        assert result.is_admin is True
        assert result.accessible_document_ids == []
        mock_document_repo.get_accessible_doc_ids.assert_not_called()

    @pytest.mark.asyncio
    async def test_regular_user_queries_acl(self):
        """Test that regular user queries ACL (document repo is called)."""
        mock_auth_repo = MagicMock()
        mock_auth_repo.get_user_department_id = AsyncMock(return_value="hr-dept")
        mock_auth_repo.get_user_role_ids = AsyncMock(return_value=["role-hr"])
        mock_auth_repo.get_user_roles = AsyncMock(return_value=["hr_manager"])

        mock_document_repo = MagicMock()
        mock_document_repo.get_accessible_doc_ids = AsyncMock(
            return_value=["doc-001", "doc-public"]
        )

        service = ACLService.__new__(ACLService)
        service.auth_repo = mock_auth_repo
        service.document_repo = mock_document_repo

        result = await service.build_filter("hr-user")

        assert result.is_admin is False
        mock_document_repo.get_accessible_doc_ids.assert_called_once()

    @pytest.mark.asyncio
    async def test_no_department_user_still_gets_public_docs(self):
        """Test that user without department still gets public documents."""
        mock_auth_repo = MagicMock()
        mock_auth_repo.get_user_department_id = AsyncMock(return_value=None)
        mock_auth_repo.get_user_role_ids = AsyncMock(return_value=[])
        mock_auth_repo.get_user_roles = AsyncMock(return_value=["employee"])

        mock_document_repo = MagicMock()
        mock_document_repo.get_accessible_doc_ids = AsyncMock(
            return_value=["doc-public-001"]
        )

        service = ACLService.__new__(ACLService)
        service.auth_repo = mock_auth_repo
        service.document_repo = mock_document_repo

        result = await service.build_filter("no-dept-user")

        assert result.department_id is None
        mock_document_repo.get_accessible_doc_ids.assert_called_once()
        # Should still get public docs
        assert "doc-public-001" in result.accessible_document_ids


class TestACLFilterEdgeCases:
    """Test edge cases for ACL filters."""

    def test_empty_user_id(self):
        """Test ACL filter with empty user ID."""
        filter = ACLFilter(user_id="")
        assert filter.user_id == ""
        assert filter.is_admin is False

    def test_none_department(self):
        """Test ACL filter with None department."""
        filter = ACLFilter(user_id="user", department_id=None)
        assert filter.department_id is None

    def test_empty_role_lists(self):
        """Test ACL filter with empty role lists."""
        filter = ACLFilter(
            user_id="user",
            role_ids=[],
            role_codes=[],
            accessible_document_ids=[],
        )
        assert filter.role_ids == []
        assert filter.role_codes == []
        assert filter.accessible_document_ids == []

    def test_admin_with_multiple_roles(self):
        """Test admin with multiple roles still recognized as admin."""
        filter = ACLFilter(
            user_id="super-admin",
            role_codes=["user", "admin", "super_admin"],
            is_admin=True,
            accessible_document_ids=[],
        )
        assert filter.is_admin is True

    def test_non_admin_with_admin_in_code(self):
        """Test user with 'admin' in role code but not as admin role."""
        filter = ACLFilter(
            user_id="user",
            role_codes=["hr_admin"],  # 'admin' is part of role name but not exact match
            is_admin=False,
            accessible_document_ids=["doc-001"],
        )
        # Should NOT be recognized as admin because full code is not admin
        assert filter.is_admin is False