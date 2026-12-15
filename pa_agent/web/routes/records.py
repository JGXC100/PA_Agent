"""Historical records & follow-up chat REST & SSE routes (``/api/records/*``)."""
from __future__ import annotations

import asyncio
import threading
from typing import Annotated

from fastapi import APIRouter, Query, Request
from fastapi.responses import StreamingResponse

from pa_agent.config.paths import RECORDS_PENDING_DIR
from pa_agent.web.jobs import JobManager, parse_after_id
from pa_agent.web.records_service import (
    FollowupCancelResponse,
    FollowupCreatedResponse,
    FollowupRequest,
    RecordDeleteResponse,
    RecordDetailResponse,
    RecordListResponse,
    RecordsService,
)
from pa_agent.web.store import WebStore

router = APIRouter(prefix="/api/records", tags=["records"])
_INIT_LOCK = threading.Lock()


def _get_records_service(request: Request) -> RecordsService:
    svc = getattr(request.app.state, "records_service", None)
    if isinstance(svc, RecordsService):
        return svc
    with _INIT_LOCK:
        svc = getattr(request.app.state, "records_service", None)
        if isinstance(svc, RecordsService):
            return svc
        store = getattr(request.app.state, "web_store", None)
        if not isinstance(store, WebStore):
            store = WebStore()
            request.app.state.web_store = store
        job_manager: JobManager = request.app.state.job_manager
        records_dir = getattr(request.app.state, "records_dir", RECORDS_PENDING_DIR)
        settings_svc = getattr(request.app.state, "settings_service", None)
        settings_loader = (
            settings_svc.load_current_settings
            if settings_svc is not None and hasattr(settings_svc, "load_current_settings")
            else None
        )
        svc = RecordsService(
            store=store,
            job_manager=job_manager,
            records_dir=records_dir,
            settings_loader=settings_loader,
        )
        request.app.state.records_service = svc
        return svc


@router.get("", response_model=RecordListResponse)
async def list_records(
    request: Request,
    symbol: Annotated[str | None, Query()] = None,
    tf: Annotated[str | None, Query()] = None,
    order_only: Annotated[bool, Query()] = False,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> RecordListResponse:
    """Incrementally sync and return paginated historical analysis records."""
    svc = _get_records_service(request)
    return await asyncio.to_thread(
        svc.list_records,
        symbol=symbol,
        timeframe=tf,
        order_only=order_only,
        limit=limit,
        offset=offset,
    )


@router.get("/{record_id}", response_model=RecordDetailResponse)
async def get_record_detail(
    request: Request,
    record_id: str,
) -> RecordDetailResponse:
    """Load one historical analysis record with chart replay bars, overlays, trace, and follow-ups."""
    svc = _get_records_service(request)
    return await asyncio.to_thread(svc.get_record_detail, record_id)


@router.delete("/{record_id}", response_model=RecordDeleteResponse)
async def delete_record(
    request: Request,
    record_id: str,
) -> RecordDeleteResponse:
    """Delete a historical analysis record from disk and the SQLite index."""
    svc = _get_records_service(request)
    return await asyncio.to_thread(svc.delete_record, record_id)


@router.post("/{record_id}/followup", response_model=FollowupCreatedResponse)
async def create_record_followup(
    request: Request,
    record_id: str,
    payload: FollowupRequest,
) -> FollowupCreatedResponse:
    """Submit a streaming ``FreeChatSession`` follow-up turn for *record_id*."""
    svc = _get_records_service(request)
    return await asyncio.to_thread(svc.submit_followup, record_id, payload)


@router.get("/{record_id}/followup/{job_id}/stream")
async def stream_record_followup(
    request: Request,
    record_id: str,
    job_id: str,
    after_id: int | None = Query(default=None, ge=0),
) -> StreamingResponse:
    """Stream follow-up SSE frames (``reasoning_delta``, ``content_delta``, ``done``, ``error``)."""
    svc = _get_records_service(request)
    svc.require_followup_stream_job(record_id, job_id)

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


@router.post("/{record_id}/followup/{job_id}/cancel", response_model=FollowupCancelResponse)
async def cancel_record_followup(
    request: Request,
    record_id: str,
    job_id: str,
) -> FollowupCancelResponse:
    """Trigger cooperative cancellation for an in-flight follow-up turn."""
    svc = _get_records_service(request)
    return svc.cancel_followup(record_id, job_id)
