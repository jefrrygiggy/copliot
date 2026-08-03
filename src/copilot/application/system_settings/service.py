from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from copilot.application.ports import SystemSettingsRepositoryPort
from copilot.application.system_settings.dto import SettingResponse, SystemSettingDTO


class SystemSettingError(ValueError):
    """Raised for unknown, invalid, or concurrently modified settings."""


@dataclass(frozen=True)
class SettingDefinition:
    default: Any
    value_type: type
    description: str
    choices: tuple[str, ...] | None = None
    minimum: float | None = None
    maximum: float | None = None


SETTING_DEFINITIONS: dict[str, SettingDefinition] = {
    "default_rag_strategy": SettingDefinition(
        default="standard",
        value_type=str,
        description="Default retrieval strategy for newly created chat sessions.",
        choices=(
            "fast_faq",
            "standard",
            "procedural",
            "deep_research",
            "low_latency",
            "high_accuracy",
        ),
    ),
    "knowledge_gap_top_n": SettingDefinition(
        default=5,
        value_type=int,
        description="Default number of high-priority knowledge gaps shown to operators.",
        minimum=1,
        maximum=50,
    ),
    "evaluation_target_score": SettingDefinition(
        default=0.8,
        value_type=float,
        description="Default target used when operators triage a knowledge gap.",
        minimum=0.0,
        maximum=1.0,
    ),
    "default_context_tokens": SettingDefinition(
        default=3000,
        value_type=int,
        description="Default context-token budget exposed to runtime strategy configuration.",
        minimum=512,
        maximum=16000,
    ),
    "enable_multi_query": SettingDefinition(
        default=True,
        value_type=bool,
        description="Whether newly selected high-accuracy strategies may use query expansion.",
    ),
}


class SystemSettingsService:
    def __init__(self, repository: SystemSettingsRepositoryPort) -> None:
        self._repository = repository

    async def list_settings(self) -> list[SettingResponse]:
        stored = {item.key: item for item in await self._repository.list_settings()}
        return [self._response(key, stored.get(key)) for key in SETTING_DEFINITIONS]

    async def get_value(self, key: str) -> Any:
        definition = SETTING_DEFINITIONS.get(key)
        if definition is None:
            raise SystemSettingError(f"Unknown system setting: {key}")
        stored = await self._repository.get_setting(key)
        return stored.value if stored is not None else definition.default

    async def update(
        self,
        *,
        key: str,
        value: Any,
        expected_version: int | None,
        actor_id: str,
    ) -> SettingResponse:
        normalized = self._validate(key, value)
        try:
            stored = await self._repository.upsert_setting(
                key=key,
                value=normalized,
                expected_version=expected_version,
                updated_by=actor_id,
            )
        except ValueError as exc:
            raise SystemSettingError(str(exc)) from exc
        return self._response(key, stored)

    @staticmethod
    def _validate(key: str, value: Any) -> Any:
        definition = SETTING_DEFINITIONS.get(key)
        if definition is None:
            raise SystemSettingError(f"Unknown system setting: {key}")
        expected = definition.value_type
        if expected is bool:
            if type(value) is not bool:
                raise SystemSettingError(f"{key} must be a boolean")
            normalized = value
        elif expected is int:
            if type(value) is not int:
                raise SystemSettingError(f"{key} must be an integer")
            normalized = value
        elif expected is float:
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise SystemSettingError(f"{key} must be a number")
            normalized = float(value)
        elif not isinstance(value, expected):
            raise SystemSettingError(f"{key} has an invalid value type")
        else:
            normalized = value
        if definition.choices is not None and normalized not in definition.choices:
            raise SystemSettingError(f"{key} is not one of the allowed values")
        if definition.minimum is not None and normalized < definition.minimum:
            raise SystemSettingError(f"{key} must be at least {definition.minimum}")
        if definition.maximum is not None and normalized > definition.maximum:
            raise SystemSettingError(f"{key} must be at most {definition.maximum}")
        return normalized

    @staticmethod
    def _response(key: str, stored: SystemSettingDTO | None) -> SettingResponse:
        definition = SETTING_DEFINITIONS[key]
        return SettingResponse(
            key=key,
            value=stored.value if stored is not None else definition.default,
            default=definition.default,
            value_type=definition.value_type.__name__,
            description=definition.description,
            version=stored.version if stored is not None else 0,
            choices=list(definition.choices) if definition.choices else None,
            minimum=definition.minimum,
            maximum=definition.maximum,
        )
