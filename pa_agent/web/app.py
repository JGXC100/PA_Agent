"""FastAPI application factory for PA Agent Web Platform."""
from __future__ import annotations

import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from pa_agent import __version__
from pa_agent.config.paths import SETTINGS_JSON_PATH, WEB_DIST_DIR
from pa_agent.config.settings import load_settings
from pa_agent.data.kline_adjust import apply_kline_adjust_from_settings
from pa_agent.web.auth import (
    AdaptiveAuthMiddleware,
    AuthConfig,
    AuthService,
    resolve_auth_config,
)
from pa_agent.web.errors import error_response, register_exception_handlers
from pa_agent.web.jobs import JobManager
from pa_agent.web.market import MarketService
from pa_agent.web.routes import register_routes
from pa_agent.web.schemas import HealthResponse

logger = logging.getLogger(__name__)


def _qt_is_loaded() -> bool:
    return any(
        mod == "PyQt6"
        or mod.startswith("PyQt6.")
        or mod == "pyqtgraph"
        or mod.startswith("pyqtgraph.")
        for mod in sys.modules
    )


def create_app(
    *,
    auth_config: AuthConfig | None = None,
    auth_service: AuthService | None = None,
    job_manager: JobManager | None = None,
    market_service: MarketService | None = None,
    static_dir: Path | None = WEB_DIST_DIR,
) -> FastAPI:
    """Create and configure a Qt-free FastAPI application instance."""
    resolved_auth_service = auth_service or AuthService(
        auth_config or resolve_auth_config()
    )
    resolved_job_manager = job_manager or JobManager()
    resolved_market_service = market_service or MarketService()
    owns_job_manager = job_manager is None

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            settings = load_settings(SETTINGS_JSON_PATH)
            apply_kline_adjust_from_settings(settings)
        except Exception as exc:
            logger.warning("Failed to apply kline_adjust from settings on startup: %s", exc)
        if resolved_auth_service.mode == "lan_unauthenticated":
            logger.warning(
                "PA Agent Web started on %s WITHOUT authentication (--allow-unauthenticated-lan).",
                resolved_auth_service.config.host,
            )
        try:
            yield
        finally:
            if owns_job_manager:
                resolved_job_manager.shutdown(wait=False)

    app = FastAPI(
        title="PA Agent Web Platform",
        version=__version__,
        lifespan=_lifespan,
    )

    app.state.auth_service = resolved_auth_service
    app.state.job_manager = resolved_job_manager
    app.state.market_service = resolved_market_service

    register_exception_handlers(app)
    app.add_middleware(AdaptiveAuthMiddleware, auth_service=resolved_auth_service)

    @app.get("/api/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=__version__,
            auth_mode=resolved_auth_service.mode,
            qt_loaded=_qt_is_loaded(),
        )

    register_routes(app)

    @app.api_route(
        "/api/{rest:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        include_in_schema=False,
    )
    async def _api_not_found(rest: str) -> JSONResponse:
        return error_response(404, "not_found", f"API endpoint /api/{rest} not found.")

    if static_dir is not None and (static_dir / "index.html").is_file():
        assets_dir = static_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="web-assets")

        index_html = static_dir / "index.html"

        @app.get("/{full_path:path}", include_in_schema=False)
        async def _serve_spa(full_path: str) -> Response:
            candidate = (static_dir / full_path).resolve()
            if (
                full_path
                and candidate.is_file()
                and static_dir.resolve() in candidate.parents
            ):
                return FileResponse(candidate)
            return FileResponse(index_html)

    return app
