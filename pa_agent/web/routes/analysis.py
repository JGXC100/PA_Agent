"""Single-symbol streaming analysis REST & SSE routes (``/api/analysis/*``)."""
from __future__ import annotations

import asyncio
from typing import Annotated

from fastapi import APIRouter, Body, Query, Request
from fastapi.responses import StreamingResponse

from pa_agent.web.analysis_service import (
    AnalysisCancelResponse,
    AnalysisNotifyRequest,
    AnalysisNotifyResponse,
    AnalysisRunCreatedResponse,
    AnalysisRunRequest,
    AnalysisRunStatusResponse,
    AnalysisService,
)
from pa_agent.web.jobs import JobManager, parse_after_id
from pa_agent.web.store import WebStore

router = APIRouter(prefix="/api/analysis", tags=["analysis"])


def _get_analysis_service(request: Request) -> AnalysisService:
    svc: AnalysisService | None = getattr(request.app.state, "analysis_service", None)
    if svc is None:
        store = getattr(request.app.state, "web_store", None)
        if not isinstance(store, WebStore):
            store = WebStore()
            request.app.state.web_store = store
        settings_svc = getattr(request.app.state, "settings_service", None)
        settings_loader = (
            settings_svc.load_current_settings
            if settings_svc is not None and hasattr(settings_svc, "load_current_settings")
            else None
        )
        pending_dir = getattr(request.app.state, "records_dir", None)
        svc = AnalysisService(
            job_manager=request.app.state.job_manager,
            market_service=request.app.state.market_service,
            store=store,
            pending_dir=pending_dir,
            settings_loader=settings_loader,
            kronos_service=getattr(request.app.state, "kronos_service", None),
        )
        request.app.state.analysis_service = svc
    return svc


@router.post("/runs", response_model=AnalysisRunCreatedResponse)
async def create_analysis_run(
    request: Request,
    payload: AnalysisRunRequest,
) -> AnalysisRunCreatedResponse:
    """Submit a single-symbol two-stage or fast-scan analysis job."""
    svc = _get_analysis_service(request)
    return await asyncio.to_thread(svc.submit_run, payload)


@router.get("/runs/{job_id}/stream")
async def stream_analysis_run(
    request: Request,
    job_id: str,
    after_id: int | None = Query(default=None, ge=0),
) -> StreamingResponse:
    """Stream unified SSE events for *job_id* with ``Last-Event-ID`` / ``after_id`` replay."""
    svc = _get_analysis_service(request)
    svc.require_stream_job(job_id)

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


@router.get("/runs/{job_id}", response_model=AnalysisRunStatusResponse)
async def get_analysis_run(
    request: Request,
    job_id: str,
) -> AnalysisRunStatusResponse:
    """Return current job state and terminal projected result snapshot."""
    svc = _get_analysis_service(request)
    return svc.get_run(job_id)


@router.post("/runs/{job_id}/cancel", response_model=AnalysisCancelResponse)
async def cancel_analysis_run(
    request: Request,
    job_id: str,
) -> AnalysisCancelResponse:
    """Trigger cooperative ``CancelToken.set()`` to stop a running analysis job."""
    svc = _get_analysis_service(request)
    return svc.cancel_run(job_id)


@router.post("/runs/{job_id}/notify", response_model=AnalysisNotifyResponse)
async def notify_analysis_run(
    request: Request,
    job_id: str,
    payload: Annotated[AnalysisNotifyRequest | None, Body()] = None,
) -> AnalysisNotifyResponse:
    """Push an actionable trade plan to configured Feishu and/or PushPlus channels."""
    svc = _get_analysis_service(request)
    return await asyncio.to_thread(svc.notify_run, job_id, payload)
