from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.application.system_settings.dto import SystemSettingDTO
from copilot.infrastructure.database.models.system_setting import SystemSettingModel


class SystemSettingsRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    @staticmethod
    def _to_dto(model: SystemSettingModel) -> SystemSettingDTO:
        return SystemSettingDTO(
            id=str(model.id),
            key=model.key,
            value=model.value,
            version=int(model.version),
            updated_by=str(model.updated_by) if model.updated_by else None,
        )

    async def list_settings(self) -> list[SystemSettingDTO]:
        result = await self._session.execute(
            select(SystemSettingModel).order_by(SystemSettingModel.key)
        )
        return [self._to_dto(item) for item in result.scalars().all()]

    async def get_setting(self, key: str) -> SystemSettingDTO | None:
        result = await self._session.execute(
            select(SystemSettingModel).where(SystemSettingModel.key == key)
        )
        item = result.scalar_one_or_none()
        return self._to_dto(item) if item else None

    async def upsert_setting(
        self,
        *,
        key: str,
        value: Any,
        expected_version: int | None,
        updated_by: str,
    ) -> SystemSettingDTO:
        result = await self._session.execute(
            select(SystemSettingModel)
            .where(SystemSettingModel.key == key)
            .with_for_update()
        )
        item = result.scalar_one_or_none()
        current_version = int(item.version) if item else 0
        if expected_version is not None and expected_version != current_version:
            raise ValueError(
                f"Setting {key} changed concurrently; expected version "
                f"{expected_version}, current version {current_version}"
            )
        if item is None:
            item = SystemSettingModel(
                key=key, value=value, version=1, updated_by=updated_by
            )
            self._session.add(item)
        else:
            item.value = value
            item.version = current_version + 1
            item.updated_by = updated_by
        await self._session.flush()
        return self._to_dto(item)
