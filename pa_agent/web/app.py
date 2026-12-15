"""FastAPI application factory for PA Agent Web Platform."""
from __future__ import annotations

import html
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import unquote

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from pa_agent import __version__
from pa_agent.config.paths import RECORDS_PENDING_DIR, SETTINGS_JSON_PATH, WEB_DIST_DIR
from pa_agent.config.settings import collect_settings_secrets, load_settings
from pa_agent.data.kline_adjust import apply_kline_adjust_from_settings
from pa_agent.kronos import KronosService
from pa_agent.util.logging import configure_logging, update_api_key, update_masked_secrets
from pa_agent.web.auth import (
    AdaptiveAuthMiddleware,
    AuthConfig,
    AuthService,
    resolve_auth_config,
)
from pa_agent.web.errors import (
    collect_app_secrets,
    error_response,
    register_exception_handlers,
)
from pa_agent.web.jobs import JobManager
from pa_agent.web.kronos_service import KronosWebService
from pa_agent.web.market import MarketService
from pa_agent.web.routes import register_routes
from pa_agent.web.routes.settings import SettingsService
from pa_agent.web.schemas import HealthResponse
from pa_agent.web.store import WebStore

logger = logging.getLogger(__name__)


def _qt_is_loaded() -> bool:
    return any(
        mod == "PyQt6"
        or mod.startswith("PyQt6.")
        or mod == "pyqtgraph"
        or mod.startswith("pyqtgraph.")
        for mod in sys.modules
    )


def _has_path_traversal(full_path: str, raw_path: bytes | None = None) -> bool:
    """Return True when a request path contains traversal segments or illegal separators."""
    candidates = [full_path, unquote(full_path)]
    if raw_path:
        raw_text = raw_path.decode("latin-1", errors="ignore")
        candidates.append(raw_text)
        candidates.append(unquote(raw_text))
    for text in candidates:
        if "\x00" in text or "\\" in text:
            return True
        if any(segment == ".." for segment in text.split("/")):
            return True
    return False


def _render_missing_bundle_html(static_dir: Path) -> str:
    escaped_dir = html.escape(str(static_dir))
    return (
        "<!doctype html>\n"
        '<html lang="zh-CN">\n'
        "<head>\n"
        '  <meta charset="utf-8" />\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0" />\n'
        "  <title>PA Agent Web — Frontend Bundle Not Built</title>\n"
        "  <style>\n"
        "    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;"
        " background: #0b1018; color: #e8eef7; margin: 0; padding: 2rem; }\n"
        "    .card { max-width: 640px; margin: 3rem auto; background: #111824;"
        " border: 1px solid #243044; border-radius: 12px; padding: 1.5rem 2rem; }\n"
        "    h1 { font-size: 1.25rem; margin: 0 0 0.75rem; }\n"
        "    p { color: #9fb0c8; line-height: 1.6; font-size: 0.925rem; }\n"
        "    pre { background: #192233; border: 1px solid #243044; border-radius: 8px;"
        " padding: 0.75rem 1rem; overflow-x: auto; color: #7dd3fc; font-size: 0.85rem; }\n"
        "    a { color: #38bdf8; text-decoration: none; }\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        '  <main class="card">\n'
        "    <h1>PA Agent Web 前端尚未构建</h1>\n"
        f"    <p>未在 <code>{escaped_dir}</code> 中找到 <code>index.html</code>。"
        "后端 API 服务已正常运行, 请先构建前端静态资源后再刷新页面:</p>\n"
        "    <pre>cd web &amp;&amp; npm ci &amp;&amp; npm run build</pre>\n"
        "    <p>本地前后端分离开发模式也可运行 <code>cd web &amp;&amp; npm run dev</code>。</p>\n"
        '    <p>健康检查: <a href="/api/health">/api/health</a></p>\n'
        "  </main>\n"
        "</body>\n"
        "</html>\n"
    )


def _seed_runtime_secrets(
    app: FastAPI,
    *,
    create_if_missing: bool,
    apply_adjust: bool,
) -> tuple[str, ...]:
    """Configure logging idempotently and eagerly seed active secrets into formatters & app state."""
    auth_svc: AuthService | None = getattr(app.state, "auth_service", None)
    web_pw = auth_svc.config.password if auth_svc is not None else ""
    extra: list[str] = [web_pw] if web_pw else []

    settings_svc = getattr(app.state, "settings_service", None)
    settings_path: Path = (
        settings_svc.settings_path
        if isinstance(settings_svc, SettingsService)
        else SETTINGS_JSON_PATH
    )

    api_key = ""
    settings = None
    if create_if_missing or settings_path.is_file():
        try:
            settings = (
                settings_svc.load_current_settings()
                if isinstance(settings_svc, SettingsService)
                else load_settings(settings_path)
            )
            api_key = settings.provider.api_key or ""
            if apply_adjust:
                apply_kline_adjust_from_settings(settings)
        except Exception as exc:
            logger.warning("Failed to load settings while seeding runtime secrets: %s", exc)

    combined = tuple(
        dict.fromkeys(
            s
            for s in (*collect_settings_secrets(settings), *extra)
            if isinstance(s, str) and s.strip()
        )
    )
    app.state.seeded_secrets = combined

    try:
        configure_logging(api_key=api_key, extra_secrets=combined)
    except OSError as exc:
        logger.warning("Failed to configure logging handlers on startup: %s", exc)
    update_api_key(api_key)
    update_masked_secrets(combined)
    return combined


def create_app(
    *,
    auth_config: AuthConfig | None = None,
    auth_service: AuthService | None = None,
    job_manager: JobManager | None = None,
    market_service: MarketService | None = None,
    settings_service: SettingsService | None = None,
    settings_path: Path | None = None,
    kronos_service: KronosWebService | KronosService | None = None,
    web_store: WebStore | None = None,
    records_dir: Path | None = None,
    static_dir: Path | None = WEB_DIST_DIR,
) -> FastAPI:
    """Create and configure a Qt-free FastAPI application instance."""
    resolved_auth_service = auth_service or AuthService(
        auth_config or resolve_auth_config()
    )
    resolved_job_manager = job_manager or JobManager()
    resolved_market_service = market_service or MarketService()
    resolved_settings_service = settings_service or SettingsService(
        settings_path=settings_path or SETTINGS_JSON_PATH,
        extra_secrets_fn=lambda: (
            (resolved_auth_service.config.password,)
            if resolved_auth_service.config.password
            else ()
        ),
    )
    owns_job_manager = job_manager is None

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        _seed_runtime_secrets(_app, create_if_missing=True, apply_adjust=True)
        try:
            rec_svc = getattr(_app.state, "records_service", None)
            if rec_svc is not None and hasattr(rec_svc, "sync_index"):
                rec_svc.sync_index()
            else:
                store = getattr(_app.state, "web_store", None)
                if not isinstance(store, WebStore):
                    store = WebStore()
                    _app.state.web_store = store
                target_dir = getattr(_app.state, "records_dir", RECORDS_PENDING_DIR)
                store.sync_records_dir(target_dir)
        except Exception as exc:
            logger.warning("Failed to sync historical records index on startup: %s", exc)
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
    app.state.settings_service = resolved_settings_service
    if isinstance(kronos_service, KronosWebService):
        app.state.kronos_service = kronos_service
    else:
        app.state.kronos_service = KronosWebService(
            kronos_service=kronos_service,
            settings_service_getter=lambda: getattr(
                app.state, "settings_service", resolved_settings_service
            ),
            market_service=resolved_market_service,
            job_manager=resolved_job_manager,
            secrets_getter=lambda: collect_app_secrets(app),
        )
    if web_store is not None:
        app.state.web_store = web_store
    if records_dir is not None:
        app.state.records_dir = Path(records_dir)

    if owns_job_manager:
        resolved_job_manager.set_secret_provider(lambda: collect_app_secrets(app))

    _seed_runtime_secrets(
        app,
        create_if_missing=settings_path is not None or settings_service is not None,
        apply_adjust=False,
    )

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
        "/api",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        include_in_schema=False,
    )
    @app.api_route(
        "/api/{rest:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        include_in_schema=False,
    )
    async def _api_not_found(rest: str = "") -> JSONResponse:
        suffix = f"/{rest}" if rest else ""
        return error_response(404, "not_found", f"API endpoint /api{suffix} not found.")

    if static_dir is not None:
        static_root = Path(static_dir).resolve()
        index_html = static_root / "index.html"
        assets_dir = static_root / "assets"
        if index_html.is_file() and assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="web-assets")

        @app.api_route(
            "/{full_path:path}",
            methods=["GET", "HEAD"],
            include_in_schema=False,
        )
        async def _serve_spa(full_path: str, request: Request) -> Response:
            if full_path == "api" or full_path.startswith("api/"):
                return error_response(
                    404, "not_found", f"API endpoint /{full_path} not found."
                )

            raw_path = request.scope.get("raw_path")
            if _has_path_traversal(
                full_path, raw_path if isinstance(raw_path, bytes) else None
            ):
                return error_response(400, "invalid_path", "Invalid static asset path.")

            if full_path:
                candidate = (static_root / full_path).resolve()
                if not candidate.is_relative_to(static_root):
                    return error_response(
                        400, "invalid_path", "Invalid static asset path."
                    )
                if candidate.is_file():
                    return FileResponse(candidate)
                if full_path.startswith("assets/"):
                    return error_response(
                        404, "not_found", f"Static asset /{full_path} not found."
                    )

            if index_html.is_file():
                return FileResponse(index_html, headers={"Cache-Control": "no-cache"})

            return HTMLResponse(
                content=_render_missing_bundle_html(static_root),
                status_code=503,
            )

    return app
