class KnowledgeGapError(Exception):
    """Base knowledge gap error."""


class GapNotFoundError(KnowledgeGapError):
    """Knowledge gap not found."""


class GapWorkflowError(KnowledgeGapError):
    """The requested governance transition violates workflow preconditions."""
