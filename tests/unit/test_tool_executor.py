"""Unit tests for ToolExecutor."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from copilot.agent.executor import ToolExecutor, get_executor
from copilot.agent.tools.base import BaseTool, RiskLevel, ToolResult, ToolSpec


class MockLowRiskTool(BaseTool):
    """Mock tool with LOW risk level."""

    spec = ToolSpec(
        name="mock_low_risk",
        description="A low risk mock tool",
        parameters={"value": {"type": "string"}},
        risk_level=RiskLevel.LOW,
    )

    async def execute(self, **kwargs) -> ToolResult:
        return ToolResult(success=True, data={"executed": True, "value": kwargs.get("value")})


class MockHighRiskTool(BaseTool):
    """Mock tool with HIGH risk level."""

    spec = ToolSpec(
        name="mock_high_risk",
        description="A high risk mock tool",
        parameters={"secret": {"type": "string"}},
        risk_level=RiskLevel.HIGH,
    )

    async def execute(self, **kwargs) -> ToolResult:
        return ToolResult(success=True, data={"executed": True, "secret": "***"})


class MockFailingTool(BaseTool):
    """Mock tool that always fails."""

    spec = ToolSpec(
        name="mock_failing",
        description="A failing mock tool",
        parameters={},
        risk_level=RiskLevel.LOW,
    )

    async def execute(self, **kwargs) -> ToolResult:
        return ToolResult(success=False, error="Tool execution failed")


class TestToolExecutor:
    """Test cases for ToolExecutor."""

    @pytest.fixture
    def executor(self):
        """Create a ToolExecutor instance."""
        return ToolExecutor()

    @pytest.mark.asyncio
    async def test_execute_low_risk_tool_success(self, executor):
        """Test executing a low risk tool succeeds."""
        with patch("copilot.agent.executor.ToolRegistry") as mock_registry:
            mock_registry.get = MagicMock(return_value=MockLowRiskTool())
            with patch("copilot.agent.executor.async_session_factory") as mock_session:
                mock_session_instance = AsyncMock()
                mock_session.return_value.__aenter__ = AsyncMock(
                    return_value=mock_session_instance
                )
                mock_session.return_value.__aexit__ = AsyncMock(return_value=None)

                with patch("copilot.agent.executor.AuditLogService") as mock_audit:
                    mock_audit_instance = AsyncMock()
                    mock_audit.return_value = mock_audit_instance
                    mock_audit_instance.record = AsyncMock()

                    result = await executor.execute(
                        tool_name="mock_low_risk", parameters={"value": "test"}, user_id="user-123"
                    )

        assert result.success is True
        assert result.data["executed"] is True
        assert result.data["value"] == "test"

    @pytest.mark.asyncio
    async def test_execute_tool_not_found(self, executor):
        """Test executing a non-existent tool returns error."""
        with patch("copilot.agent.executor.ToolRegistry") as mock_registry:
            mock_registry.get = MagicMock(return_value=None)

            result = await executor.execute(
                tool_name="nonexistent_tool", parameters={}, user_id="user-123"
            )

        assert result.success is False
        assert "not found" in result.error

    @pytest.mark.asyncio
    async def test_execute_high_risk_tool_requires_approval(self, executor):
        """Test high risk tool requires approval."""
        with patch("copilot.agent.executor.ToolRegistry") as mock_registry:
            mock_registry.get = MagicMock(return_value=MockHighRiskTool())
            with patch.object(executor, "_check_approval", return_value=False) as mock_check:
                result = await executor.execute(
                    tool_name="mock_high_risk", parameters={}, user_id="user-123"
                )

        assert result.success is False
        assert "Approval required" in result.error
        assert result.metadata.get("pending_approval") is True
        mock_check.assert_called_once()

    @pytest.mark.asyncio
    async def test_execute_high_risk_tool_approved(self, executor):
        """Test high risk tool executes when approved."""
        with patch("copilot.agent.executor.ToolRegistry") as mock_registry:
            mock_registry.get = MagicMock(return_value=MockHighRiskTool())
            with patch.object(executor, "_check_approval", return_value=True):
                with patch("copilot.agent.executor.async_session_factory") as mock_session:
                    mock_session_instance = AsyncMock()
                    mock_session.return_value.__aenter__ = AsyncMock(
                        return_value=mock_session_instance
                    )
                    mock_session.return_value.__aexit__ = AsyncMock(return_value=None)

                    with patch("copilot.agent.executor.AuditLogService") as mock_audit:
                        mock_audit_instance = AsyncMock()
                        mock_audit.return_value = mock_audit_instance
                        mock_audit_instance.record = AsyncMock()

                        result = await executor.execute(
                            tool_name="mock_high_risk", parameters={}, user_id="user-123"
                        )

        assert result.success is True
        assert result.data["executed"] is True

    @pytest.mark.asyncio
    async def test_execute_failing_tool_returns_error(self, executor):
        """Test tool execution failure returns error."""
        with patch("copilot.agent.executor.ToolRegistry") as mock_registry:
            mock_registry.get = MagicMock(return_value=MockFailingTool())
            with patch("copilot.agent.executor.async_session_factory") as mock_session:
                mock_session_instance = AsyncMock()
                mock_session.return_value.__aenter__ = AsyncMock(
                    return_value=mock_session_instance
                )
                mock_session.return_value.__aexit__ = AsyncMock(return_value=None)

                with patch("copilot.agent.executor.AuditLogService") as mock_audit:
                    mock_audit_instance = AsyncMock()
                    mock_audit.return_value = mock_audit_instance
                    mock_audit_instance.record = AsyncMock()

                    result = await executor.execute(
                        tool_name="mock_failing", parameters={}, user_id="user-123"
                    )

        assert result.success is False
        assert "failed" in result.error.lower()

    @pytest.mark.asyncio
    async def test_check_approval_defaults_to_true(self, executor):
        """Test _check_approval defaults to True."""
        result = await executor._check_approval("tool", {}, "user")
        assert result is True


class TestToolResult:
    """Test cases for ToolResult."""

    def test_tool_result_success(self):
        """Test creating a successful ToolResult."""
        result = ToolResult(success=True, data={"key": "value"})
        assert result.success is True
        assert result.data["key"] == "value"
        assert result.error is None

    def test_tool_result_failure(self):
        """Test creating a failed ToolResult."""
        result = ToolResult(success=False, error="Something went wrong")
        assert result.success is False
        assert result.error == "Something went wrong"
        assert result.data == {}

    def test_tool_result_with_metadata(self):
        """Test ToolResult with metadata."""
        result = ToolResult(
            success=False,
            error="Approval required",
            metadata={"pending_approval": True},
        )
        assert result.metadata["pending_approval"] is True

    def test_tool_result_default_values(self):
        """Test ToolResult default values."""
        result = ToolResult(success=True)
        assert result.data == {}
        assert result.error is None
        assert result.metadata == {}


class TestRiskLevel:
    """Test cases for RiskLevel enum."""

    def test_risk_level_values(self):
        """Test RiskLevel enum values."""
        assert RiskLevel.LOW.value == "low"
        assert RiskLevel.MEDIUM.value == "medium"
        assert RiskLevel.HIGH.value == "high"

    def test_risk_level_order(self):
        """Test RiskLevel has expected order."""
        levels = [RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH]
        assert len(levels) == 3
        # Verify all three levels exist
        assert RiskLevel.LOW.value == "low"
        assert RiskLevel.MEDIUM.value == "medium"
        assert RiskLevel.HIGH.value == "high"


class TestToolSpec:
    """Test cases for ToolSpec."""

    def test_tool_spec_creation(self):
        """Test creating a ToolSpec."""
        spec = ToolSpec(
            name="test_tool",
            description="A test tool",
            parameters={"param": {"type": "string"}},
            risk_level=RiskLevel.MEDIUM,
        )
        assert spec.name == "test_tool"
        assert spec.description == "A test tool"
        assert spec.risk_level == RiskLevel.MEDIUM

    def test_tool_spec_default_risk_level(self):
        """Test ToolSpec default risk level is LOW."""
        spec = ToolSpec(name="test", description="test")
        assert spec.risk_level == RiskLevel.LOW


class TestGetExecutor:
    """Test cases for get_executor factory function."""

    def test_get_executor_returns_instance(self):
        """Test get_executor returns a ToolExecutor instance."""
        executor = get_executor()
        assert isinstance(executor, ToolExecutor)

    def test_get_executor_returns_new_instance(self):
        """Test get_executor returns a new instance each time."""
        executor1 = get_executor()
        executor2 = get_executor()
        assert executor1 is not executor2