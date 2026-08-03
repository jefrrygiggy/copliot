from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field


@dataclass(frozen=True)
class SystemSettingDTO:
    id: str
    key: str
    value: Any
    version: int
    updated_by: str | None = None


class SettingUpdate(BaseModel):
    key: str
    value: Any
    expected_version: int | None = Field(default=None, ge=0)


class SettingsUpdateRequest(BaseModel):
    updates: list[SettingUpdate] = Field(min_length=1, max_length=20)


class SettingResponse(BaseModel):
    key: str
    value: Any
    default: Any
    value_type: str
    description: str
    version: int
    choices: list[str] | None = None
    minimum: float | None = None
    maximum: float | None = None


class SettingsResponse(BaseModel):
    settings: list[SettingResponse]
