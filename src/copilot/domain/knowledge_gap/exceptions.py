class KnowledgeGapError(Exception):
    """Base knowledge gap error."""


class GapNotFoundError(KnowledgeGapError):
    """Knowledge gap not found."""
