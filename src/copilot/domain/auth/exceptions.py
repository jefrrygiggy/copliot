class AuthError(Exception):
    """Base auth error."""


class UserAlreadyExistsError(AuthError):
    """Username or email already registered."""


class InvalidCredentialsError(AuthError):
    """Wrong username or password."""


class TokenExpiredError(AuthError):
    """JWT token has expired."""


class InvalidTokenError(AuthError):
    """JWT token is invalid."""


class PermissionDeniedError(AuthError):
    """User lacks required permission."""
