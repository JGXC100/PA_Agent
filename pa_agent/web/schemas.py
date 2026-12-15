"""Pydantic v2 request and response schemas for PA Agent Web."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

AuthMode = Literal["local_open", "password", "lan_unauthenticated"]
JobKind = Literal["analysis", "followup", "scanner", "backtest", "kronos", "generic"]
JobStatus = Literal["queued", "running", "completed", "cancelled", "failed"]
WebSourceKind = Literal[
    "ashare",
    "tradingview",
    "akshare",
    "tushare",
    "eastmoney_futures",
    "yfinance",
]
LimitLabel = Literal["", "涨停", "一字涨停", "跌停", "一字跌停"]


class ErrorDetail(BaseModel):
    code: str
    message: str
    detail: Any = None


class ErrorEnvelope(BaseModel):
    error: ErrorDetail


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    auth_mode: AuthMode
    qt_loaded: bool


class AuthStatusResponse(BaseModel):
    auth_required: bool
    authenticated: bool
    auth_mode: AuthMode


class LoginRequest(BaseModel):
    password: str = Field(default="")


class LoginResponse(BaseModel):
    authenticated: bool


class MarketSourceInfo(BaseModel):
    id: WebSourceKind
    label: str
    default_symbol: str
    timeframes: list[str]
    enabled_v1: bool = True
    supports_exchange: bool = False
    exchanges: list[str] = Field(default_factory=list)
    description: str = ""


class MarketSourcesResponse(BaseModel):
    sources: list[MarketSourceInfo]


class MarketSymbolItem(BaseModel):
    symbol: str
    name: str = ""
    exchange: str = ""
    source: WebSourceKind


class MarketSymbolsResponse(BaseModel):
    source: WebSourceKind
    query: str
    items: list[MarketSymbolItem]


class MarketKlineBar(BaseModel):
    seq: int
    time: int
    ts_open_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    amount: float = 0.0
    pct_chg: float | None = None
    ema20: float | None = None
    atr14: float | None = None
    limit_label: LimitLabel = ""


class MarketKlinesResponse(BaseModel):
    source: WebSourceKind
    symbol: str
    display_name: str = ""
    exchange: str = ""
    timeframe: str
    requested_bars: int
    bar_count: int
    snapshot_ts_local_ms: int
    order: Literal["asc"] = "asc"
    bars: list[MarketKlineBar]
    program_features: dict[str, Any] = Field(default_factory=dict)
