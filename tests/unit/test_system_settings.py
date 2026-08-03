from __future__ import annotations

from dataclasses import replace

import pytest

from copilot.application.system_settings.dto import SystemSettingDTO
from copilot.application.system_settings.service import (
    SystemSettingError,
    SystemSettingsService,
)


class FakeSettingsRepository:
    def __init__(self) -> None:
        self.values: dict[str, SystemSettingDTO] = {}

    async def list_settings(self) -> list[SystemSettingDTO]:
        return list(self.values.values())

    async def get_setting(self, key: str) -> SystemSettingDTO | None:
        return self.values.get(key)

    async def upsert_setting(
        self,
        *,
        key: str,
        value: object,
        expected_version: int | None,
        updated_by: str,
    ) -> SystemSettingDTO:
        current = self.values.get(key)
        version = current.version if current else 0
        if expected_version is not None and expected_version != version:
            raise ValueError("changed concurrently")
        item = SystemSettingDTO(
            id=current.id if current else key,
            key=key,
            value=value,
            version=version + 1,
            updated_by=updated_by,
        )
        self.values[key] = item
        return replace(item)


@pytest.mark.asyncio
async def test_defaults_and_update_are_typed() -> None:
    repository = FakeSettingsRepository()
    service = SystemSettingsService(repository)
    assert await service.get_value("default_rag_strategy") == "standard"
    updated = await service.update(
        key="knowledge_gap_top_n",
        value=8,
        expected_version=0,
        actor_id="admin",
    )
    assert updated.value == 8
    assert updated.version == 1


@pytest.mark.asyncio
async def test_unknown_or_out_of_range_setting_is_rejected() -> None:
    service = SystemSettingsService(FakeSettingsRepository())
    with pytest.raises(SystemSettingError, match="Unknown"):
        await service.update(
            key="llm_api_key", value="secret", expected_version=0, actor_id="admin"
        )
    with pytest.raises(SystemSettingError, match="at most"):
        await service.update(
            key="knowledge_gap_top_n", value=500, expected_version=0, actor_id="admin"
        )


@pytest.mark.asyncio
async def test_optimistic_version_conflict_is_rejected() -> None:
    service = SystemSettingsService(FakeSettingsRepository())
    await service.update(
        key="default_rag_strategy",
        value="fast_faq",
        expected_version=0,
        actor_id="admin",
    )
    with pytest.raises(SystemSettingError, match="concurrently"):
        await service.update(
            key="default_rag_strategy",
            value="standard",
            expected_version=0,
            actor_id="admin",
        )
