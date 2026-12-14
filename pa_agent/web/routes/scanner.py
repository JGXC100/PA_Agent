"""Whole-market funnel scanner REST & SSE routes (``/api/scanner/*``)."""
from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from pa_agent.scanner import PricingPreset, ScanMode
from pa_agent.web.errors import WebAPIError
from pa_agent.web.jobs import (
    JobEvent,
    JobManager,
    JobNotFoundError,
    format_sse_event,
    parse_after_id,
)
from pa_agent.web.scanner_service import (
    DecisionStance,
    ScannerExportFormat,
    ScannerService,
    ScannerSortField,
    SortDirection,
    TargetType,
)
from pa_agent.web.schemas import JobKind, JobStatus, WebSourceKind
from pa_agent.web.store import WebStore

router = APIRouter(prefix="/api/scanner", tags=["scanner"])
_INIT_LOCK = threading.Lock()


class ScannerJobCreateRequest(BaseModel):
    """Payload to launch or resume a whole-market or single-symbol scanner job."""

    target_type: TargetType = "symbol"
    symbols: list[str] | str = Field(default_factory=list)
    symbol: str | None = None
    source: WebSourceKind = "ashare"
    timeframe: str = "1d"
    mode: ScanMode = "funnel"
    bars_limit: int = Field(default=100, ge=30, le=500)
    fast_bars: int = Field(default=60, ge=20, le=200)
    decision_stance: DecisionStance = "balanced"
    long_only: bool = True
    exclude_st: bool = True
    skip_prefilter: bool | None = None
    min_avg_amount_5d: float = Field(default=0.0, ge=0.0)
    top_fast: int | None = Field(default=None, ge=1)
    top_deep: int = Field(default=100, ge=0, le=5000)
    min_deep_score: int = Field(default=65, ge=0, le=100)
    concurrency: int = Field(default=4, ge=1, le=32)
    max_budget_cny: float | None = Field(default=None, gt=0.0)
    pricing_preset: PricingPreset = "deepseek_flash_offpeak"
    save_records: bool = False
    limit: int | None = Field(default=None, ge=1)
    resume_job_id: str | None = None


class ScannerJobCreateResponse(BaseModel):
    job_id: str
    status: JobStatus
    created_at_ms: int
    checkpoint_path: str


class ScannerJobHeader(BaseModel):
    job_id: str
    kind: JobKind
    status: JobStatus
    created_at_ms: int
    updated_at_ms: int
    started_at_ms: int | None = None
    finished_at_ms: int | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    summary: dict[str, Any] = Field(default_factory=dict)
    progress: dict[str, Any] | None = None
    error: dict[str, Any] | None = None


class ScannerJobListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    jobs: list[ScannerJobHeader]


class ScannerJobDetailResponse(ScannerJobHeader):
    total_items: int
    filtered_items: int
    limit: int
    offset: int
    items: list[dict[str, Any]] = Field(default_factory=list)


class ScannerCancelResponse(BaseModel):
    job_id: str
    status: JobStatus
    cancel_requested: bool


def _get_scanner_service(request: Request) -> ScannerService:
    svc = getattr(request.app.state, "scanner_service", None)
    if isinstance(svc, ScannerService):
        return svc
    with _INIT_LOCK:
        svc = getattr(request.app.state, "scanner_service", None)
        if isinstance(svc, ScannerService):
            return svc
        store = getattr(request.app.state, "web_store", None)
        if not isinstance(store, WebStore):
            store = WebStore()
            request.app.state.web_store = store
        job_manager: JobManager = request.app.state.job_manager
        svc = ScannerService(job_manager=job_manager, store=store)
        request.app.state.scanner_service = svc
        return svc


@router.post("/jobs", status_code=202, response_model=ScannerJobCreateResponse)
async def create_scanner_job(
    request: Request,
    payload: ScannerJobCreateRequest,
) -> ScannerJobCreateResponse:
    svc = _get_scanner_service(request)
    raw = payload.model_dump()
    explicit = set(payload.model_fields_set)
    if payload.symbol and not raw.get("symbols"):
        raw["symbols"] = [payload.symbol]
        explicit.add("symbols")
    req = svc.resolve_request_with_resume_defaults(raw, explicit)
    created = await asyncio.to_thread(svc.submit_job, req)
    return ScannerJobCreateResponse(**created)


@router.get("/jobs", response_model=ScannerJobListResponse)
async def list_scanner_jobs(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ScannerJobListResponse:
    svc = _get_scanner_service(request)
    listing = await asyncio.to_thread(svc.list_jobs, limit=limit, offset=offset)
    return ScannerJobListResponse(**listing)


@router.get("/jobs/{job_id}", response_model=ScannerJobDetailResponse)
async def get_scanner_job(
    request: Request,
    job_id: str,
    action: Annotated[str | None, Query()] = None,
    direction: Annotated[str | None, Query()] = None,
    order_type: Annotated[str | None, Query()] = None,
    min_score: Annotated[int | None, Query(ge=0, le=100)] = None,
    q: Annotated[str | None, Query()] = None,
    sort_by: Annotated[ScannerSortField, Query()] = "rank",
    sort_dir: Annotated[SortDirection, Query()] = "desc",
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ScannerJobDetailResponse:
    svc = _get_scanner_service(request)
    detail = await asyncio.to_thread(
        svc.get_job_detail,
        job_id,
        action=action,
        direction=direction,
        order_type=order_type,
        min_score=min_score,
        query=q,
        sort_by=sort_by,
        sort_dir=sort_dir,
        limit=limit,
        offset=offset,
    )
    return ScannerJobDetailResponse(**detail)


@router.get("/jobs/{job_id}/stream")
async def stream_scanner_job(
    request: Request,
    job_id: str,
    after_id: Annotated[int | None, Query(ge=0)] = None,
) -> StreamingResponse:
    svc = _get_scanner_service(request)
    stored = await asyncio.to_thread(svc.get_stored_job, job_id)
    cursor = parse_after_id(request.headers.get("Last-Event-ID"), after_id)
    job_manager: JobManager = request.app.state.job_manager

    headers = {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }

    if job_manager.get_job(stored.job_id) is not None:

        async def _live_gen() -> AsyncIterator[str]:
            try:
                async for chunk in job_manager.iter_sse(stored.job_id, after_id=cursor):
                    yield chunk
            except JobNotFoundError:
                return

        return StreamingResponse(_live_gen(), media_type="text/event-stream", headers=headers)

    # Persisted terminal job after restart: emit one synthetic terminal SSE event and close.
    detail = await asyncio.to_thread(svc.get_job_detail, stored.job_id, limit=1, offset=0)
    terminal_event = detail["status"] if detail["status"] in ("completed", "cancelled", "failed") else "completed"

    async def _persisted_gen() -> AsyncIterator[str]:
        if cursor < 1:
            data: dict[str, Any] = {
                "job_id": stored.job_id,
                "ts_ms": stored.updated_at_ms,
                "summary": detail["summary"],
            }
            if detail.get("error"):
                data["error"] = detail["error"]
            yield format_sse_event(JobEvent(id=1, event=terminal_event, data=data, sticky=True))

    return StreamingResponse(_persisted_gen(), media_type="text/event-stream", headers=headers)


@router.post("/jobs/{job_id}/cancel", response_model=ScannerCancelResponse)
async def cancel_scanner_job(
    request: Request,
    job_id: str,
) -> ScannerCancelResponse:
    svc = _get_scanner_service(request)
    res = await asyncio.to_thread(svc.cancel_job, job_id)
    return ScannerCancelResponse(**res)


@router.get("/jobs/{job_id}/export")
async def export_scanner_job(
    request: Request,
    job_id: str,
    format: Annotated[ScannerExportFormat, Query()] = "json",
) -> Response:
    if format not in ("csv", "md", "json"):
        raise WebAPIError(400, "invalid_export_format", f"不支持的导出格式: {format!r}")
    svc = _get_scanner_service(request)
    content, media_type, filename = await asyncio.to_thread(svc.export_job, job_id, fmt=format)
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
