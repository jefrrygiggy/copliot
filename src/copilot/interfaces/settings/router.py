from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from copilot.application.audit.service import AuditLogService
from copilot.application.ports import SystemSettingsRepositoryPort, UnitOfWork
from copilot.application.system_settings.dto import SettingsResponse, SettingsUpdateRequest
from copilot.application.system_settings.service import SystemSettingError, SystemSettingsService
from copilot.dependencies import get_system_settings_repository, get_uow
from copilot.interfaces.users.router import get_current_user, require_role

router = APIRouter(prefix="/settings", tags=["System Settings"])


@router.get("", response_model=SettingsResponse)
@router.get("/", response_model=SettingsResponse)
async def list_settings(
    _user_id: Annotated[str, Depends(get_current_user)],
    repository: Annotated[
        SystemSettingsRepositoryPort, Depends(get_system_settings_repository)
    ],
) -> SettingsResponse:
    return SettingsResponse(
        settings=await SystemSettingsService(repository).list_settings()
    )


@router.patch("", response_model=SettingsResponse)
@router.patch("/", response_model=SettingsResponse)
async def update_settings(
    req: SettingsUpdateRequest,
    actor_id: Annotated[str, Depends(require_role("ADMIN"))],
    repository: Annotated[
        SystemSettingsRepositoryPort, Depends(get_system_settings_repository)
    ],
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> SettingsResponse:
    if len({item.key for item in req.updates}) != len(req.updates):
        raise HTTPException(status_code=400, detail="Duplicate setting keys are not allowed")
    service = SystemSettingsService(repository)
    try:
        for item in req.updates:
            await service.update(
                key=item.key,
                value=item.value,
                expected_version=item.expected_version,
                actor_id=actor_id,
            )
            await AuditLogService(uow.session).record(
                "system_setting_change",
                "system_setting",
                user_id=actor_id,
                resource_id=item.key,
            )
    except SystemSettingError as exc:
        await uow.rollback()
        status_code = 409 if "concurrently" in str(exc) else 400
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    await uow.commit()
    return SettingsResponse(settings=await service.list_settings())
