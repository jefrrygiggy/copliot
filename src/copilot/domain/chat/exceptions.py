class ChatError(Exception):
    """Base chat error."""


class SessionNotFoundError(ChatError):
    """Chat session not found."""


class MessageTooLongError(ChatError):
    """Message exceeds maximum length."""
