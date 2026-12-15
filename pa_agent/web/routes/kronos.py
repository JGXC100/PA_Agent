"""Web REST and SSE endpoints for Kronos readiness, lifecycle, and forecasting (``/api/kronos/*``)."""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from pa_agent.config.settings import KronosDevice, KronosModelSize
from pa_agent.kronos import (
    KronosPreloadResult,
    KronosService,
    KronosStatusSnapshot,
    KronosUnloadResult,
)
from pa_agent.util.threading import CancelToken
from pa_agent.web.errors import WebAPIError, collect_app_secrets
from pa_agent.web.jobs import JobManager, parse_after_id
from pa_agent.web.kronos_service import (
    KronosForecastCancelResponse,
    KronosForecastCreatedResponse,
    KronosForecastJobResponse,
    KronosForecastRequest,
    KronosWebService,
)
from pa_agent.web.routes.settings import SettingsService

router = APIRouter(prefix="/api/kronos", tags=["kronos"])


class KronosPreloadRequest(BaseModel):
    """Optional draft overrides for ``POST /api/kronos/preload``."""

    model_config = ConfigDict(extra="forbid")

    model_size: KronosModelSize | None = None
    device: KronosDevice | None = None
    hf_endpoint: str | None = None
    local_model_dir: str | None = None
    timeout_s: float | None = Field(default=None, gt=0.0, le=3600.0)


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
        secrets_getter=lambda: collect_app_secrets(request.app),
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
    timeout_s = req.timeout_s if req.timeout_s is not None else svc.preload_timeout_s
    cancel_token = CancelToken()
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(
                svc.preload,
                model_size=req.model_size,
                device=req.device,
                hf_endpoint=req.hf_endpoint,
                local_model_dir=req.local_model_dir,
                cancel_token=cancel_token,
            ),
            timeout=timeout_s,
        )
    except TimeoutError as exc:
        cancel_token.set()
        raise WebAPIError(
            504,
            "kronos_preload_timeout",
            f"Kronos 模型预加载超时 ({timeout_s:g}s)。请检查网络/镜像配置或改用本地离线模型目录。",
            detail={"timeout_s": timeout_s},
        ) from exc


@router.post("/unload", response_model=KronosUnloadResult)
async def kronos_unload_endpoint(request: Request) -> KronosUnloadResult:
    svc = _get_kronos_web_service(request)
    return await asyncio.to_thread(svc.unload)


@router.post("/forecasts", response_model=KronosForecastCreatedResponse)
async def kronos_create_forecast_endpoint(
    request: Request,
    payload: KronosForecastRequest,
) -> KronosForecastCreatedResponse:
    """Submit an async, cancelable Kronos forecast job (or return exact cache hit)."""
    svc = _get_kronos_web_service(request)
    return await asyncio.to_thread(svc.submit_forecast, payload)


@router.get("/forecasts/{job_id}/stream")
async def kronos_stream_forecast_endpoint(
    request: Request,
    job_id: str,
    after_id: int | None = Query(default=None, ge=0),
) -> StreamingResponse:
    """Stream sticky lifecycle SSE events for a Kronos forecast job with reconnect replay."""
    svc = _get_kronos_web_service(request)
    svc.require_forecast_job(job_id)

    cursor = parse_after_id(request.headers.get("last-event-id"), after_id)
    job_manager: JobManager = request.app.state.job_manager

    return StreamingResponse(
        job_manager.iter_sse(job_id, after_id=cursor),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/forecasts/{job_id}", response_model=KronosForecastJobResponse)
async def kronos_get_forecast_endpoint(
    request: Request,
    job_id: str,
) -> KronosForecastJobResponse:
    """Return status snapshot and completed Kronos forecast result (or sanitized error)."""
    svc = _get_kronos_web_service(request)
    return svc.get_forecast_job(job_id)


@router.post("/forecasts/{job_id}/cancel", response_model=KronosForecastCancelResponse)
async def kronos_cancel_forecast_endpoint(
    request: Request,
    job_id: str,
) -> KronosForecastCancelResponse:
    """Signal cooperative cancellation for a running or queued Kronos forecast job."""
    svc = _get_kronos_web_service(request)
    return svc.cancel_forecast_job(job_id)
