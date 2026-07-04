class EvaluationError(Exception):
    """Base evaluation error."""


class DatasetNotFoundError(EvaluationError):
    """Evaluation dataset not found."""


class EvaluationRunError(EvaluationError):
    """Failed to run evaluation."""
