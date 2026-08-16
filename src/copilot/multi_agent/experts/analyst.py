"""Backward-compatible import for the renamed Quality/Governance capability."""

from copilot.multi_agent.experts.quality import QualityGovernanceAgent


class AnalystAgent(QualityGovernanceAgent):
    """Deprecated alias; use :class:`QualityGovernanceAgent` in new code."""
