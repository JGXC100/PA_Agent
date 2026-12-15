"""Modular router registry for PA Agent Web.

Downstream feature tickets (T2-T6) register their routers here so ``app.py``
stays minimal and free of merge conflicts.
"""
from __future__ import annotations

from fastapi import APIRouter, FastAPI

from pa_agent.web.routes.analysis import router as analysis_router
from pa_agent.web.routes.auth import router as auth_router
from pa_agent.web.routes.backtest import router as backtest_router
from pa_agent.web.routes.kronos import router as kronos_router
from pa_agent.web.routes.market import router as market_router
from pa_agent.web.routes.records import router as records_router
from pa_agent.web.routes.scanner import router as scanner_router
from pa_agent.web.routes.settings import router as settings_router

API_ROUTERS: tuple[APIRouter, ...] = (
    auth_router,
    market_router,
    analysis_router,
    records_router,
    scanner_router,
    settings_router,
    backtest_router,
    kronos_router,
)


def register_routes(app: FastAPI) -> None:
    """Include all registered API routers on *app*."""
    for router in API_ROUTERS:
        app.include_router(router)
