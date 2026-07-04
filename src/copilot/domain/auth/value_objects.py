from dataclasses import dataclass


@dataclass(frozen=True)
class Token:
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int = 7200


@dataclass(frozen=True)
class Credential:
    username: str
    password: str
