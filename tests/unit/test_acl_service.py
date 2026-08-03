"""Unit tests for ACLService."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from copilot.application.document.acl_service import ACLFilter, ACLService


class TestACLService:
    """Test cases for ACLService."""

    @pytest.fixture
    def mock_session(self):
        """Create a mock database session."""
        session = AsyncMock()
        return session

    @pytest.fixture
    def mock_auth_repo(self):
        """Create a mock AuthRepository."""
        repo = MagicMock()
        repo.get_user_department_id = AsyncMock(return_value="hr-dept")
        repo.get_user_role_ids = AsyncMock(return_value=["role-hr-001"])
        repo.get_user_roles = AsyncMock(return_value=["hr_manager"])
        return repo

    @pytest.fixture
    def mock_document_repo(self):
        """Create a mock DocumentRepository."""
        repo = MagicMock()
        repo.get_accessible_doc_ids = AsyncMock(
            return_value=["doc-001", "doc-002", "doc-public"]
        )
        return repo

    @pytest.mark.asyncio
    async def test_build_filter_regular_user(
        self, mock_session, mock_auth_repo, mock_document_repo
    ):
        """Test ACL filter for a regular user."""
        # Setup
        mock_session.get = AsyncMock(return_value=mock_auth_repo)

        service = ACLService.__new__(ACLService)
        service.auth_repo = mock_auth_repo
        service.document_repo = mock_document_repo

        # Execute
        result = await service.build_filter("user-123")

        # Verify
        assert isinstance(result, ACLFilter)
        assert result.user_id == "user-123"
        assert result.department_id == "hr-dept"
        assert result.role_ids == ["role-hr-001"]
        assert result.role_codes == ["hr_manager"]
        assert result.is_admin is False
        assert "doc-001" in result.accessible_document_ids
        assert "doc-public" in result.accessible_document_ids
        mock_auth_repo.get_user_department_id.assert_called_once_with("user-123")
        mock_auth_repo.get_user_role_ids.assert_called_once_with("user-123")
        mock_document_repo.get_accessible_doc_ids.assert_called_once()

    @pytest.mark.asyncio
    async def test_build_filter_admin_user(
        self, mock_session, mock_auth_repo, mock_document_repo
    ):
        """Test ACL filter for an admin user - should bypass ACL."""
        # Setup - admin user
        mock_auth_repo.get_user_roles = AsyncMock(return_value=["admin"])
        mock_auth_repo.get_user_role_ids = AsyncMock(return_value=["role-admin-001"])

        service = ACLService.__new__(ACLService)
        service.auth_repo = mock_auth_repo
        service.document_repo = mock_document_repo

        # Execute
        result = await service.build_filter("admin-user-456")

        # Verify - admin should have empty accessible_document_ids (sees all)
        assert result.is_admin is True
        assert result.accessible_document_ids == []
        # Document repo should NOT be called for admin
        mock_document_repo.get_accessible_doc_ids.assert_not_called()

    @pytest.mark.asyncio
    async def test_build_filter_super_admin(self, mock_auth_repo, mock_document_repo):
        """Test ACL filter for super_admin user."""
        mock_auth_repo.get_user_roles = AsyncMock(return_value=["super_admin"])

        service = ACLService.__new__(ACLService)
        service.auth_repo = mock_auth_repo
        service.document_repo = mock_document_repo

        result = await service.build_filter("super-admin")

        assert result.is_admin is True
        assert result.accessible_document_ids == []

    @pytest.mark.asyncio
    async def test_build_filter_administrator(self, mock_auth_repo, mock_document_repo):
        """Test ACL filter for administrator user."""
        mock_auth_repo.get_user_roles = AsyncMock(return_value=["administrator"])

        service = ACLService.__new__(ACLService)
        service.auth_repo = mock_auth_repo
        service.document_repo = mock_document_repo

        result = await service.build_filter("admin-2")

        assert result.is_admin is True

    @pytest.mark.asyncio
    async def test_build_filter_no_department(self, mock_auth_repo, mock_document_repo):
        """Test ACL filter for user with no department."""
        mock_auth_repo.get_user_department_id = AsyncMock(return_value=None)
        mock_auth_repo.get_user_role_ids = AsyncMock(return_value=[])
        mock_auth_repo.get_user_roles = AsyncMock(return_value=["employee"])
        mock_document_repo.get_accessible_doc_ids = AsyncMock(
            return_value=["doc-public"]
        )

        service = ACLService.__new__(ACLService)
        service.auth_repo = mock_auth_repo
        service.document_repo = mock_document_repo

        result = await service.build_filter("no-dept-user")

        assert result.department_id is None
        assert result.role_ids == []
        mock_document_repo.get_accessible_doc_ids.assert_called_once_with(
            department_id=None,
            role_ids=[],
            include_public=True,
            tenant_id="default",
        )


class TestACLFilter:
    """Test cases for ACLFilter dataclass."""

    def test_default_values(self):
        """Test ACLFilter default values."""
        filter = ACLFilter(user_id="test-user")

        assert filter.user_id == "test-user"
        assert filter.department_id is None
        assert filter.role_ids == []
        assert filter.role_codes == []
        assert filter.accessible_document_ids == []
        assert filter.is_admin is False

    def test_admin_filter(self):
        """Test ACLFilter for admin."""
        filter = ACLFilter(
            user_id="admin",
            role_codes=["admin"],
            is_admin=True,
            accessible_document_ids=[],  # Empty means sees all
        )

        assert filter.is_admin is True
        assert filter.accessible_document_ids == []

    def test_department_filter(self):
        """Test ACLFilter with department."""
        filter = ACLFilter(
            user_id="hr-user",
            department_id="hr-dept",
            role_ids=["role-hr-001"],
            role_codes=["hr_manager"],
            accessible_document_ids=["doc-001", "doc-002"],
        )

        assert filter.department_id == "hr-dept"
        assert "role-hr-001" in filter.role_ids
        assert "hr_manager" in filter.role_codes
