"""Historical backtest REST & SSE routes (``/api/backtest/*``)."""
from __future__ import annotations

import asyncio
import threading
from typing import Any, Literal

from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from pa_agent.backtest import BacktestEngineKind, ExitReason, MarketRule, OrderKind, OrderSide
from pa_agent.config.settings import DecisionStance
from pa_agent.scanner import PricingPreset
from pa_agent.web.backtest_service import (
    BacktestExportFormat,
    BacktestRunParams,
    BacktestService,
    BacktestStage,
    SignalStatus,
)
from pa_agent.web.jobs import parse_after_id
from pa_agent.web.market import validate_web_source
from pa_agent.web.schemas import JobStatus, MarketKlineBar, WebSourceKind
from pa_agent.web.store import WebStore

router = APIRouter(prefix="/api/backtest", tags=["backtest"])

_STATE_LOCK = threading.Lock()


# ── T6 Request & Response Pydantic Models ─────────────────────────────────────


class BacktestJobCreateRequest(BaseModel):
    source: str = Field(default="ashare")
    symbol: str = Field(..., min_length=1)
    timeframe: str = Field(default="1d", min_length=1)
    exchange: str = Field(default="")
    engine: BacktestEngineKind = Field(default="prefilter")
    bars: int = Field(default=260, ge=40, le=2000)
    window_bars: int = Field(default=100, ge=20, le=500)
    warmup_bars: int = Field(default=50, ge=0, le=200)
    step_bars: int = Field(default=1, ge=1, le=60)
    market_rule: MarketRule = Field(default="ashare")
    long_only: bool = Field(default=True)
    decision_stance: DecisionStance = Field(default="balanced")
    order_expiry_bars: int = Field(default=3, ge=1, le=30)
    max_hold_bars: int = Field(default=20, ge=1, le=200)
    initial_equity: float = Field(default=100_000.0, gt=0)
    risk_per_trade_pct: float = Field(default=0.01, gt=0, le=0.25)
    max_budget_cny: float | None = Field(default=None, ge=0)
    pricing_preset: PricingPreset = Field(default="deepseek_flash_offpeak")
    use_cache: bool = Field(default=True)
    prefilter_min_score: int = Field(default=70, ge=0, le=100)
    allow_overlapping_positions: bool = Field(default=False)


class BacktestJobCreateResponse(BaseModel):
    job_id: str
    status: JobStatus


class BacktestJobCancelResponse(BaseModel):
    job_id: str
    status: JobStatus
    cancelled: bool


class BacktestProgressSummary(BaseModel):
    stage: BacktestStage = "queued"
    done: int = 0
    total: int = 0
    current_symbol: str = ""
    current_bar_ts_ms: int | None = None
    cost_cny: float = 0.0
    actionable_count: int = 0
    filled_count: int = 0
    cache_hits: int = 0


class BacktestJobListItem(BaseModel):
    job_id: str
    status: JobStatus
    created_at_ms: int
    updated_at_ms: int
    params: dict[str, Any] = Field(default_factory=dict)
    summary: dict[str, Any] = Field(default_factory=dict)
    progress: BacktestProgressSummary | None = None


class BacktestJobListResponse(BaseModel):
    items: list[BacktestJobListItem] = Field(default_factory=list)


class BacktestReportSummary(BaseModel):
    symbol: str
    display_name: str = ""
    source: WebSourceKind
    exchange: str = ""
    timeframe: str
    engine: BacktestEngineKind
    engine_name: str
    market_rule: MarketRule
    long_only: bool
    step_bars: int
    window_bars: int
    start_ts_ms: int
    end_ts_ms: int
    total_evaluations: int
    actionable_intents: int
    filled_trades: int
    expired_orders: int
    win_count: int
    loss_count: int
    win_rate: float
    profit_factor: float | None = None
    avg_r: float
    expectancy_r: float
    initial_equity: float
    final_equity: float
    total_return_pct: float
    max_drawdown_pct: float
    total_ai_cost_cny: float
    budget_stopped: bool


class BacktestSignalItem(BaseModel):
    signal_id: str
    bar_index: int
    decision_bar_ts_ms: int
    decision_time: int
    order_type: OrderKind
    order_direction: OrderSide
    entry_price: float | None = None
    stop_loss_price: float | None = None
    take_profit_price: float | None = None
    take_profit_price_2: float | None = None
    cycle_position: str = "unknown"
    setup_type: str = "none"
    estimated_win_rate: int | None = None
    trade_confidence: int | None = None
    reasoning: str = ""
    from_cache: bool = False
    cost_cny: float = 0.0
    engine: BacktestEngineKind
    filled: bool
    signal_status: SignalStatus
    trade_id: str | None = None
    entry_bar_ts_ms: int | None = None
    entry_time: int | None = None
    filled_entry_price: float | None = None
    exit_bar_ts_ms: int | None = None
    exit_time: int | None = None
    exit_price: float | None = None
    exit_reason: ExitReason | None = None
    net_pnl: float | None = None
    r_multiple: float | None = None
    return_pct: float | None = None
    hold_bars: int | None = None


class BacktestTradeItem(BaseModel):
    trade_id: str
    symbol: str
    timeframe: str
    decision_bar_ts_ms: int
    decision_time: int
    entry_bar_ts_ms: int
    entry_time: int
    exit_bar_ts_ms: int
    exit_time: int
    decision_bar_index: int
    entry_bar_index: int
    exit_bar_index: int
    order_type: OrderKind
    order_direction: OrderSide
    planned_entry: float
    entry_price: float
    stop_loss_price: float
    take_profit_price: float
    take_profit_price_2: float | None = None
    exit_price: float
    shares: float
    gross_pnl: float
    fees: float
    net_pnl: float
    r_multiple: float
    return_pct: float
    exit_reason: ExitReason
    tp1_hit: bool
    hold_bars: int
    cycle_position: str
    setup_type: str
    limit_delayed_bars: int = 0
    t1_blocked_exit: bool = False
    trade_confidence: int | None = None
    estimated_win_rate: int | None = None
    reasoning: str = ""


class BacktestEquityPoint(BaseModel):
    ts_ms: int
    time: int
    equity: float
    drawdown_pct: float


class BacktestCycleAttribution(BaseModel):
    cycle_position: str
    trades: int
    wins: int
    win_rate: float
    avg_r: float
    total_net_pnl: float


class BacktestJobDetailResponse(BaseModel):
    job_id: str
    status: JobStatus
    created_at_ms: int
    updated_at_ms: int
    params: dict[str, Any] = Field(default_factory=dict)
    progress: BacktestProgressSummary | None = None
    error: dict[str, Any] | None = None
    report: BacktestReportSummary | None = None
    bars: list[MarketKlineBar] = Field(default_factory=list)
    signals: list[BacktestSignalItem] = Field(default_factory=list)
    trades: list[BacktestTradeItem] = Field(default_factory=list)
    equity_curve: list[BacktestEquityPoint] = Field(default_factory=list)
    by_cycle: list[BacktestCycleAttribution] = Field(default_factory=list)


# ── Service Resolution ────────────────────────────────────────────────────────


def _get_backtest_service(request: Request) -> BacktestService:
    svc: BacktestService | None = getattr(request.app.state, "backtest_service", None)
    if svc is not None:
        return svc
    with _STATE_LOCK:
        svc = getattr(request.app.state, "backtest_service", None)
        if svc is not None:
            return svc
        store: WebStore | None = getattr(request.app.state, "web_store", None)
        if store is None:
            store = WebStore()
            request.app.state.web_store = store
        svc = BacktestService(
            job_manager=request.app.state.job_manager,
            store=store,
            market_service=getattr(request.app.state, "market_service", None),
        )
        request.app.state.backtest_service = svc
        return svc


# ── Route Handlers ────────────────────────────────────────────────────────────


@router.post("/jobs", response_model=BacktestJobCreateResponse)
async def create_backtest_job(
    body: BacktestJobCreateRequest,
    request: Request,
) -> BacktestJobCreateResponse:
    svc = _get_backtest_service(request)
    validated_source = validate_web_source(body.source)
    params = BacktestRunParams(
        source=validated_source,
        symbol=body.symbol,
        timeframe=body.timeframe,
        exchange=body.exchange,
        engine=body.engine,
        bars=body.bars,
        window_bars=body.window_bars,
        warmup_bars=body.warmup_bars,
        step_bars=body.step_bars,
        market_rule=body.market_rule,
        long_only=body.long_only,
        decision_stance=body.decision_stance,
        order_expiry_bars=body.order_expiry_bars,
        max_hold_bars=body.max_hold_bars,
        initial_equity=body.initial_equity,
        risk_per_trade_pct=body.risk_per_trade_pct,
        max_budget_cny=body.max_budget_cny,
        pricing_preset=body.pricing_preset,
        use_cache=body.use_cache,
        prefilter_min_score=body.prefilter_min_score,
        allow_overlapping_positions=body.allow_overlapping_positions,
    )
    created = await asyncio.to_thread(svc.submit_job, params)
    return BacktestJobCreateResponse(**created)


@router.get("/jobs", response_model=BacktestJobListResponse)
async def list_backtest_jobs(
    request: Request,
    limit: int = Query(default=30, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> BacktestJobListResponse:
    svc = _get_backtest_service(request)
    items = await asyncio.to_thread(svc.list_jobs, limit=limit, offset=offset)
    return BacktestJobListResponse(items=[BacktestJobListItem.model_validate(it) for it in items])


@router.get("/jobs/{job_id}", response_model=BacktestJobDetailResponse)
async def get_backtest_job(
    job_id: str,
    request: Request,
) -> BacktestJobDetailResponse:
    svc = _get_backtest_service(request)
    detail = await asyncio.to_thread(svc.get_job_detail, job_id)
    return BacktestJobDetailResponse.model_validate(detail)


@router.get("/jobs/{job_id}/stream")
async def stream_backtest_job(
    job_id: str,
    request: Request,
    after_id: int | None = Query(default=None, ge=0),
) -> StreamingResponse:
    svc = _get_backtest_service(request)
    await asyncio.to_thread(svc.ensure_job_exists, job_id)
    cursor = parse_after_id(request.headers.get("last-event-id"), after_id)
    return StreamingResponse(
        svc.iter_job_stream(job_id, after_id=cursor),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/jobs/{job_id}/cancel", response_model=BacktestJobCancelResponse)
async def cancel_backtest_job(
    job_id: str,
    request: Request,
) -> BacktestJobCancelResponse:
    svc = _get_backtest_service(request)
    result = await asyncio.to_thread(svc.cancel_job, job_id)
    return BacktestJobCancelResponse(**result)


@router.get("/jobs/{job_id}/export")
async def export_backtest_job(
    job_id: str,
    request: Request,
    format: Literal["csv", "md", "json"] = Query(default="csv"),
) -> Response:
    svc = _get_backtest_service(request)
    fmt: BacktestExportFormat = format
    payload = await asyncio.to_thread(svc.export_job, job_id, fmt=fmt)
    return Response(
        content=payload.content,
        media_type=payload.media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{payload.filename}"',
        },
    )
