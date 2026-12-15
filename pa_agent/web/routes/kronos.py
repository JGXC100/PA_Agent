"""Web REST endpoints for Kronos environment readiness and model lifecycle (``/api/kronos/*``)."""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict

from pa_agent.config.settings import KronosDevice, KronosModelSize
from pa_agent.kronos import (
    KronosPreloadResult,
    KronosService,
    KronosStatusSnapshot,
    KronosUnloadResult,
)
from pa_agent.web.kronos_service import KronosWebService
from pa_agent.web.routes.settings import SettingsService

router = APIRouter(prefix="/api/kronos", tags=["kronos"])


class KronosPreloadRequest(BaseModel):
    """Optional draft overrides for ``POST /api/kronos/preload``."""

    model_config = ConfigDict(extra="forbid")

    model_size: KronosModelSize | None = None
    device: KronosDevice | None = None
    hf_endpoint: str | None = None
    local_model_dir: str | None = None


def _get_kronos_web_service(request: Request) -> KronosWebService:
    existing = getattr(request.app.state, "kronos_service", None)
    if isinstance(existing, KronosWebService):
        return existing

    def _resolve_settings_svc() -> SettingsService:
        svc = getattr(request.app.state, "settings_service", None)
        if isinstance(svc, SettingsService):
            return svc
        return SettingsService()

    core = existing if isinstance(existing, KronosService) else None
    created = KronosWebService(
        kronos_service=core,
        settings_service_getter=_resolve_settings_svc,
        market_service=getattr(request.app.state, "market_service", None),
        job_manager=getattr(request.app.state, "job_manager", None),
    )
    request.app.state.kronos_service = created
    return created


@router.get("/status", response_model=KronosStatusSnapshot)
async def kronos_status_endpoint(request: Request) -> KronosStatusSnapshot:
    svc = _get_kronos_web_service(request)
    return await asyncio.to_thread(svc.get_status)


@router.post("/preload", response_model=KronosPreloadResult)
async def kronos_preload_endpoint(
    request: Request,
    body: KronosPreloadRequest | None = None,
) -> KronosPreloadResult:
    svc = _get_kronos_web_service(request)
    req = body or KronosPreloadRequest()
    return await asyncio.to_thread(
        svc.preload,
        model_size=req.model_size,
        device=req.device,
        hf_endpoint=req.hf_endpoint,
        local_model_dir=req.local_model_dir,
    )


@router.post("/unload", response_model=KronosUnloadResult)
async def kronos_unload_endpoint(request: Request) -> KronosUnloadResult:
    svc = _get_kronos_web_service(request)
    return await asyncio.to_thread(svc.unload)
