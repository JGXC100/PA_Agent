"""Market data REST routes (``/api/market/*``)."""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Query, Request

from pa_agent.web.market import MarketService
from pa_agent.web.schemas import (
    MarketKlinesResponse,
    MarketSourcesResponse,
    MarketSymbolsResponse,
)

router = APIRouter(prefix="/api/market", tags=["market"])


def _get_market_service(request: Request) -> MarketService:
    svc: MarketService = request.app.state.market_service
    return svc


@router.get("/sources", response_model=MarketSourcesResponse)
async def get_market_sources(request: Request) -> MarketSourcesResponse:
    svc = _get_market_service(request)
    return MarketSourcesResponse(sources=svc.list_sources())


@router.get("/symbols", response_model=MarketSymbolsResponse)
async def search_market_symbols(
    request: Request,
    source: str = Query(default="ashare"),
    q: str = Query(default=""),
    limit: int = Query(default=25, ge=1, le=100),
) -> MarketSymbolsResponse:
    svc = _get_market_service(request)
    return await asyncio.to_thread(svc.search_symbols, source, query=q, limit=limit)


@router.get("/klines", response_model=MarketKlinesResponse)
async def get_market_klines(
    request: Request,
    source: str = Query(default="ashare"),
    symbol: str = Query(..., min_length=1),
    tf: str = Query(default="1d"),
    bars: int = Query(default=120, ge=10, le=500),
    exchange: str = Query(default=""),
) -> MarketKlinesResponse:
    svc = _get_market_service(request)
    return await asyncio.to_thread(
        svc.fetch_klines,
        source=source,
        symbol=symbol,
        timeframe=tf,
        bars=bars,
        exchange=exchange,
    )
