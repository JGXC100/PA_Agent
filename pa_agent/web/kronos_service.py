"""Web service adapter for Kronos readiness, lifecycle, and async forecast orchestration."""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from pa_agent.config.settings import (
    KronosDevice,
    KronosModelSize,
    KronosSettings,
    validate_kronos_hf_endpoint,
    validate_kronos_local_model_dir,
)
from pa_agent.kronos import (
    KRONOS_MODEL_PRESETS,
    KronosCancelledError,
    KronosDependencyError,
    KronosDeviceError,
    KronosError,
    KronosForecastResult,
    KronosModelLoadError,
    KronosPreloadResult,
    KronosService,
    KronosStatusSnapshot,
    KronosUnloadResult,
    KronosValidationError,
)
from pa_agent.util.threading import CancelToken
from pa_agent.web.errors import WebAPIError, sanitize_error_text
from pa_agent.web.jobs import JobCancelledError, JobContext, JobManager, JobSnapshot
from pa_agent.web.market import MarketService
from pa_agent.web.schemas import JobStatus, WebSourceKind

if TYPE_CHECKING:
    from pa_agent.web.routes.settings import SettingsService

logger = logging.getLogger(__name__)

KronosForecastStage = Literal[
    "queued",
    "fetching_bars",
    "loading_model",
    "predicting",
    "completed",
    "cancelled",
    "failed",
]

KronosStageCallback = Callable[[KronosForecastStage, str, dict[str, Any]], None]


class KronosForecastRequest(BaseModel):
    """Request payload for ``POST /api/kronos/forecasts``."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(default="ashare")
    symbol: str = Field(..., min_length=1)
    exchange: str = Field(default="")
    timeframe: str = Field(default="1d", min_length=1)
    pred_len: int | None = Field(default=None, ge=1, le=120)
    sample_count: int | None = Field(default=None, ge=1, le=30)
    lookback: int | None = Field(default=None, ge=10, le=2048)
    model_size: KronosModelSize | None = Field(default=None)
    temperature: float | None = Field(default=None, gt=0.0, le=5.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    force_refresh: bool = Field(default=False)
    k1_ts_open_ms: int | None = Field(default=None, ge=0)


class KronosForecastCreatedResponse(BaseModel):
    """Response payload for ``POST /api/kronos/forecasts``."""

    job_id: str
    status: JobStatus
    cached: bool
    source: WebSourceKind
    symbol: str
    exchange: str = ""
    timeframe: str
    model_size: KronosModelSize
    lookback: int
    pred_len: int
    sample_count: int
    temperature: float
    top_p: float
    result: KronosForecastResult | None = None


class KronosForecastJobResponse(BaseModel):
    """Snapshot response payload for ``GET /api/kronos/forecasts/{job_id}``."""

    job_id: str
    status: JobStatus
    current_stage: KronosForecastStage
    cached: bool = False
    source: WebSourceKind
    symbol: str
    exchange: str = ""
    timeframe: str
    model_size: KronosModelSize
    lookback: int
    lookback_used: int | None = None
    pred_len: int
    sample_count: int
    temperature: float
    top_p: float
    created_at_ms: int
    started_at_ms: int | None = None
    finished_at_ms: int | None = None
    last_event_id: int = 0
    result: KronosForecastResult | None = None
    error: dict[str, Any] | None = None


class KronosForecastCancelResponse(BaseModel):
    """Response payload for ``POST /api/kronos/forecasts/{job_id}/cancel``."""

    job_id: str
    cancelled: bool
    status: JobStatus


class KronosWebService:
    """Web coordinator for Kronos readiness, model lifecycle, and standalone/preflight forecasting."""

    def __init__(
        self,
        *,
        kronos_service: KronosService | None = None,
        settings_service: SettingsService | None = None,
        settings_service_getter: Callable[[], SettingsService] | None = None,
        market_service: MarketService | None = None,
        job_manager: JobManager | None = None,
        secrets_getter: Callable[[], tuple[str, ...]] | None = None,
    ) -> None:
        self._core = kronos_service or KronosService()
        self._settings_service = settings_service
        self._settings_service_getter = settings_service_getter
        self._market_service = market_service
        self._job_manager = job_manager
        self._secrets_getter = secrets_getter

    @property
    def core(self) -> KronosService:
        """Underlying Qt-free KronosService facade (used by downstream T2/T3 services)."""
        return self._core

    def _current_kronos_settings(self) -> KronosSettings:
        svc: SettingsService | None = None
        if self._settings_service_getter is not None:
            svc = self._settings_service_getter()
        if svc is None:
            svc = self._settings_service
        if svc is None:
            return KronosSettings()
        return svc.load_current_settings().kronos

    def _active_secrets(self) -> tuple[str, ...]:
        if self._secrets_getter is None:
            return ()
        try:
            return tuple(self._secrets_getter())
        except Exception:
            return ()

    def _require_market_service(self) -> MarketService:
        if self._market_service is None:
            self._market_service = MarketService()
        return self._market_service

    def _require_job_manager(self) -> JobManager:
        if self._job_manager is None:
            raise WebAPIError(500, "job_manager_unavailable", "JobManager is not configured.")
        return self._job_manager

    def get_status(self) -> KronosStatusSnapshot:
        """Return live Kronos dependency readiness, resolved device, loaded cache, and settings."""
        cfg = self._current_kronos_settings()
        return self._core.get_status(cfg)

    def preload(
        self,
        *,
        model_size: KronosModelSize | None = None,
        device: KronosDevice | None = None,
        hf_endpoint: str | None = None,
        local_model_dir: str | None = None,
    ) -> KronosPreloadResult:
        """Download/load configured (or draft-overridden) Kronos weights into memory."""
        effective = self._current_kronos_settings().model_copy(deep=True)
        if model_size is not None:
            effective.model_size = model_size
        if device is not None:
            effective.device = device
        if hf_endpoint is not None:
            ep_err = validate_kronos_hf_endpoint(hf_endpoint)
            if ep_err:
                raise WebAPIError(422, "invalid_kronos_config", ep_err)
            effective.hf_endpoint = hf_endpoint.strip()
        if local_model_dir is not None:
            dir_err = validate_kronos_local_model_dir(local_model_dir)
            if dir_err:
                raise WebAPIError(422, "invalid_kronos_config", dir_err)
            effective.local_model_dir = local_model_dir.strip()

        try:
            return self._core.preload(effective, model_size=effective.model_size)
        except KronosDependencyError as exc:
            raise WebAPIError(
                503,
                exc.code,
                str(exc),
                detail={
                    "missing_packages": list(exc.missing_packages),
                    "install_hint": exc.install_hint,
                },
            ) from exc
        except KronosDeviceError as exc:
            raise WebAPIError(400, exc.code, str(exc)) from exc
        except KronosValidationError as exc:
            raise WebAPIError(422, "invalid_kronos_config", str(exc)) from exc
        except KronosModelLoadError as exc:
            raise WebAPIError(502, exc.code, str(exc)) from exc
        except KronosError as exc:
            raise WebAPIError(500, exc.code, str(exc)) from exc

    def unload(self) -> KronosUnloadResult:
        """Release cached Kronos tokenizer and model weights from RAM/VRAM."""
        return self._core.unload()

    def _resolve_forecast_params(
        self,
        *,
        settings: KronosSettings | None = None,
        model_size: KronosModelSize | None = None,
        lookback: int | None = None,
        pred_len: int | None = None,
        sample_count: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> tuple[KronosSettings, KronosModelSize, int, int, int, float, float]:
        effective = (settings or self._current_kronos_settings()).model_copy(deep=True)
        resolved_model_size: KronosModelSize = model_size or effective.model_size
        if resolved_model_size not in KRONOS_MODEL_PRESETS:
            raise WebAPIError(
                422,
                "invalid_kronos_config",
                f"不支持的 Kronos 模型规格: {resolved_model_size!r}",
            )
        ep_err = validate_kronos_hf_endpoint(effective.hf_endpoint)
        if ep_err:
            raise WebAPIError(422, "invalid_kronos_config", ep_err)
        dir_err = validate_kronos_local_model_dir(effective.local_model_dir)
        if dir_err:
            raise WebAPIError(422, "invalid_kronos_config", dir_err)

        resolved_lookback = effective.lookback if lookback is None else int(lookback)
        resolved_pred_len = effective.pred_len if pred_len is None else int(pred_len)
        resolved_samples = effective.sample_count if sample_count is None else int(sample_count)
        resolved_temp = effective.temperature if temperature is None else float(temperature)
        resolved_top_p = effective.top_p if top_p is None else float(top_p)

        return (
            effective,
            resolved_model_size,
            resolved_lookback,
            resolved_pred_len,
            resolved_samples,
            resolved_temp,
            resolved_top_p,
        )

    def _lookup_cached_forecast(
        self,
        *,
        source: str,
        symbol: str,
        exchange: str,
        timeframe: str,
        k1_ts_open_ms: int,
        model_size: KronosModelSize,
        pred_len: int,
        sample_count: int,
        lookback: int,
        temperature: float,
        top_p: float,
        reuse_analysis_cache: bool,
    ) -> KronosForecastResult | None:
        if reuse_analysis_cache:
            return self._core.find_cached_forecast(
                source=source,
                symbol=symbol,
                exchange=exchange,
                timeframe=timeframe,
                k1_ts_open_ms=k1_ts_open_ms,
                model_size=model_size,
                pred_len=pred_len,
            )
        return self._core.get_exact_cached_forecast(
            source=source,
            symbol=symbol,
            exchange=exchange,
            timeframe=timeframe,
            k1_ts_open_ms=k1_ts_open_ms,
            model_size=model_size,
            pred_len=pred_len,
            sample_count=sample_count,
            lookback=lookback,
            temperature=temperature,
            top_p=top_p,
        )

    def run_or_reuse_forecast(
        self,
        *,
        source: str,
        symbol: str,
        timeframe: str,
        exchange: str = "",
        k1_ts_open_ms: int | None = None,
        settings: KronosSettings | None = None,
        model_size: KronosModelSize | None = None,
        lookback: int | None = None,
        pred_len: int | None = None,
        sample_count: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        force_refresh: bool = False,
        reuse_analysis_cache: bool = False,
        cancel_token: CancelToken | None = None,
        on_stage: KronosStageCallback | None = None,
    ) -> tuple[KronosForecastResult, bool]:
        """Execute (or reuse from cache) a Kronos forecast synchronously.

        Designed as the shared execution seam for both standalone ``/api/kronos/forecasts``
        background jobs (T2) and AI analysis preflight injection (T3).
        Returns ``(result, cached)``.
        """
        if cancel_token is not None and cancel_token.is_set():
            raise KronosCancelledError("Kronos 预测已取消。")

        market_svc = self._require_market_service()
        norm_source, norm_symbol, norm_exchange = market_svc.normalize_target(
            source=source,
            symbol=symbol,
            exchange=exchange,
        )
        tf = timeframe.strip()
        if not tf:
            raise WebAPIError(400, "invalid_timeframe", "Timeframe must not be empty.")

        (
            effective,
            resolved_model_size,
            resolved_lookback,
            resolved_pred_len,
            resolved_samples,
            resolved_temp,
            resolved_top_p,
        ) = self._resolve_forecast_params(
            settings=settings,
            model_size=model_size,
            lookback=lookback,
            pred_len=pred_len,
            sample_count=sample_count,
            temperature=temperature,
            top_p=top_p,
        )
        preset = KRONOS_MODEL_PRESETS[resolved_model_size]
        clamped_lookback = min(resolved_lookback, preset.max_context)

        # 1. Fast-path cache reuse when caller already knows latest closed K1 timestamp
        if not force_refresh and k1_ts_open_ms is not None:
            early_hit = self._lookup_cached_forecast(
                source=norm_source,
                symbol=norm_symbol,
                exchange=norm_exchange,
                timeframe=tf,
                k1_ts_open_ms=k1_ts_open_ms,
                model_size=resolved_model_size,
                pred_len=resolved_pred_len,
                sample_count=resolved_samples,
                lookback=resolved_lookback,
                temperature=resolved_temp,
                top_p=resolved_top_p,
                reuse_analysis_cache=reuse_analysis_cache,
            )
            if early_hit is not None:
                return early_hit, True

        if cancel_token is not None and cancel_token.is_set():
            raise KronosCancelledError("Kronos 预测已取消。")

        # Fail fast before fetching independent lookback bars when optional [kronos] deps are absent
        readiness = self._core.get_status(effective)
        if not readiness.available:
            raise KronosDependencyError(
                tuple(readiness.missing_packages),
                install_hint=readiness.install_hint,
            )

        # 2. Fetch independent closed-bar lookback window (without chart 500-bar cap)
        if on_stage is not None:
            on_stage(
                "fetching_bars",
                f"正在拉取 {norm_symbol} ({tf}) 已收盘历史 K 线 (目标 {clamped_lookback} 根)...",
                {
                    "lookback_requested": resolved_lookback,
                    "lookback_target": clamped_lookback,
                },
            )
        closed_snap = market_svc.fetch_closed_frame(
            source=norm_source,
            symbol=norm_symbol,
            timeframe=tf,
            bars=clamped_lookback,
            exchange=norm_exchange,
            max_bars=preset.max_context,
        )

        if cancel_token is not None and cancel_token.is_set():
            raise KronosCancelledError("Kronos 预测已取消。")

        live_k1_ts_ms = int(closed_snap.frame.bars[0].ts_open)
        live_lookback_used = min(len(closed_snap.frame.bars), clamped_lookback)

        # 3. Live-K1 cache check right after closed bars arrive
        if not force_refresh:
            live_hit = self._lookup_cached_forecast(
                source=closed_snap.source,
                symbol=closed_snap.symbol,
                exchange=closed_snap.exchange,
                timeframe=closed_snap.timeframe,
                k1_ts_open_ms=live_k1_ts_ms,
                model_size=resolved_model_size,
                pred_len=resolved_pred_len,
                sample_count=resolved_samples,
                lookback=live_lookback_used,
                temperature=resolved_temp,
                top_p=resolved_top_p,
                reuse_analysis_cache=reuse_analysis_cache,
            )
            if live_hit is not None:
                return live_hit, True

        if cancel_token is not None and cancel_token.is_set():
            raise KronosCancelledError("Kronos 预测已取消。")

        # 4. Ensure tokenizer & model weights are loaded
        if on_stage is not None:
            on_stage(
                "loading_model",
                f"正在准备 Kronos-{resolved_model_size} 模型权重…",
                {
                    "model_size": resolved_model_size,
                    "lookback_used": live_lookback_used,
                    "k1_ts_open_ms": live_k1_ts_ms,
                },
            )
        preload_res = self._core.preload(
            effective,
            model_size=resolved_model_size,
            cancel_token=cancel_token,
        )

        if cancel_token is not None and cancel_token.is_set():
            raise KronosCancelledError("Kronos 预测已取消。")

        # 5. Execute batched Monte Carlo prediction
        if on_stage is not None:
            on_stage(
                "predicting",
                f"正在运行 {resolved_samples} 条路径 x {resolved_pred_len} 步蒙特卡洛预测...",
                {
                    "model_size": resolved_model_size,
                    "device": preload_res.resolved_device,
                    "lookback_used": live_lookback_used,
                    "pred_len": resolved_pred_len,
                    "sample_count": resolved_samples,
                },
            )
        result = self._core.forecast(
            closed_snap.frame.bars,
            source=closed_snap.source,
            symbol=closed_snap.symbol,
            exchange=closed_snap.exchange,
            timeframe=closed_snap.timeframe,
            settings=effective,
            model_size=resolved_model_size,
            lookback=resolved_lookback,
            pred_len=resolved_pred_len,
            sample_count=resolved_samples,
            temperature=resolved_temp,
            top_p=resolved_top_p,
            force_refresh=force_refresh,
            cancel_token=cancel_token,
        )
        return result, False

    def submit_forecast(self, req: KronosForecastRequest) -> KronosForecastCreatedResponse:
        """Validate inputs, check readiness/exact cache, and submit a background Kronos job."""
        market_svc = self._require_market_service()
        job_manager = self._require_job_manager()

        norm_source, norm_symbol, norm_exchange = market_svc.normalize_target(
            source=req.source,
            symbol=req.symbol,
            exchange=req.exchange,
        )
        tf = req.timeframe.strip()
        if not tf:
            raise WebAPIError(400, "invalid_timeframe", "Timeframe must not be empty.")

        (
            effective,
            resolved_model_size,
            resolved_lookback,
            resolved_pred_len,
            resolved_samples,
            resolved_temp,
            resolved_top_p,
        ) = self._resolve_forecast_params(
            model_size=req.model_size,
            lookback=req.lookback,
            pred_len=req.pred_len,
            sample_count=req.sample_count,
            temperature=req.temperature,
            top_p=req.top_p,
        )

        # Fail fast with structured 503 error envelope when optional [kronos] deps are missing
        status = self._core.get_status(effective)
        if not status.available:
            missing = tuple(status.missing_packages)
            dep_err = KronosDependencyError(missing, install_hint=status.install_hint)
            raise WebAPIError(
                503,
                dep_err.code,
                str(dep_err),
                detail={
                    "missing_packages": list(dep_err.missing_packages),
                    "install_hint": dep_err.install_hint,
                },
            )

        base_meta: dict[str, Any] = {
            "source": norm_source,
            "symbol": norm_symbol,
            "exchange": norm_exchange,
            "timeframe": tf,
            "model_size": resolved_model_size,
            "lookback": resolved_lookback,
            "lookback_used": None,
            "pred_len": resolved_pred_len,
            "sample_count": resolved_samples,
            "temperature": resolved_temp,
            "top_p": resolved_top_p,
            "current_stage": "queued",
            "cached": False,
            "error_detail": None,
        }

        # Immediate exact cache hit shortcut when caller supplies latest closed K1 timestamp
        if not req.force_refresh and req.k1_ts_open_ms is not None:
            cached_hit = self._core.get_exact_cached_forecast(
                source=norm_source,
                symbol=norm_symbol,
                exchange=norm_exchange,
                timeframe=tf,
                k1_ts_open_ms=req.k1_ts_open_ms,
                model_size=resolved_model_size,
                pred_len=resolved_pred_len,
                sample_count=resolved_samples,
                lookback=resolved_lookback,
                temperature=resolved_temp,
                top_p=resolved_top_p,
            )
            if cached_hit is not None:
                result_dict = cached_hit.model_dump(mode="json")
                done = threading.Event()

                def _cached_worker(ctx: JobContext) -> dict[str, Any]:
                    try:
                        ctx.emit(
                            "queued",
                            {"stage": "queued", "message": "预测任务已入队…"},
                            sticky=True,
                        )
                        ctx.update_metadata(
                            current_stage="completed",
                            cached=True,
                            lookback_used=cached_hit.lookback_used,
                        )
                        ctx.emit(
                            "completed",
                            {
                                "stage": "completed",
                                "cached": True,
                                "message": "命中 Kronos 缓存, 直接复用预测结果",
                                "result": result_dict,
                            },
                            sticky=True,
                        )
                        return result_dict
                    finally:
                        done.set()

                cached_meta = {
                    **base_meta,
                    "cached": True,
                    "lookback_used": cached_hit.lookback_used,
                }
                snap = job_manager.submit("kronos", _cached_worker, metadata=cached_meta)
                done.wait(timeout=1.0)
                for _ in range(25):
                    latest = job_manager.get_job(snap.job_id)
                    if latest is not None and latest.is_terminal:
                        snap = latest
                        break
                    time.sleep(0.002)
                return KronosForecastCreatedResponse(
                    job_id=snap.job_id,
                    status="completed",
                    cached=True,
                    source=norm_source,
                    symbol=norm_symbol,
                    exchange=norm_exchange,
                    timeframe=tf,
                    model_size=resolved_model_size,
                    lookback=resolved_lookback,
                    pred_len=resolved_pred_len,
                    sample_count=resolved_samples,
                    temperature=resolved_temp,
                    top_p=resolved_top_p,
                    result=cached_hit,
                )

        def _worker(ctx: JobContext) -> dict[str, Any]:
            if ctx.is_cancelled():
                ctx.update_metadata(current_stage="cancelled")
                ctx.emit(
                    "cancelled",
                    {"stage": "cancelled", "message": "Kronos 预测已取消"},
                    sticky=True,
                )
                raise JobCancelledError("Kronos forecast cancelled before start")

            ctx.emit(
                "queued",
                {"stage": "queued", "message": "预测任务已入队…"},
                sticky=True,
            )

            def _on_stage(
                stage: KronosForecastStage,
                message: str,
                extra: dict[str, Any],
            ) -> None:
                meta_updates: dict[str, Any] = {"current_stage": stage}
                if "lookback_used" in extra:
                    meta_updates["lookback_used"] = extra["lookback_used"]
                ctx.update_metadata(**meta_updates)
                ctx.emit(
                    stage,
                    {"stage": stage, "message": message, **extra},
                    sticky=True,
                )

            try:
                result, is_cached = self.run_or_reuse_forecast(
                    source=norm_source,
                    symbol=norm_symbol,
                    timeframe=tf,
                    exchange=norm_exchange,
                    k1_ts_open_ms=req.k1_ts_open_ms,
                    settings=effective,
                    model_size=resolved_model_size,
                    lookback=resolved_lookback,
                    pred_len=resolved_pred_len,
                    sample_count=resolved_samples,
                    temperature=resolved_temp,
                    top_p=resolved_top_p,
                    force_refresh=req.force_refresh,
                    reuse_analysis_cache=False,
                    cancel_token=ctx.cancel_token,
                    on_stage=_on_stage,
                )
            except (JobCancelledError, KronosCancelledError) as exc:
                ctx.update_metadata(current_stage="cancelled")
                ctx.emit(
                    "cancelled",
                    {"stage": "cancelled", "message": "Kronos 预测已取消"},
                    sticky=True,
                )
                raise JobCancelledError(str(exc)) from exc
            except Exception as exc:
                if ctx.is_cancelled():
                    ctx.update_metadata(current_stage="cancelled")
                    ctx.emit(
                        "cancelled",
                        {"stage": "cancelled", "message": "Kronos 预测已取消"},
                        sticky=True,
                    )
                    raise JobCancelledError("Kronos forecast cancelled") from exc

                err_dict = self._build_job_error(exc)
                ctx.update_metadata(current_stage="failed", error_detail=err_dict)
                ctx.emit(
                    "failed",
                    {
                        "stage": "failed",
                        "message": err_dict["message"],
                        "error": err_dict,
                    },
                    sticky=True,
                )
                raise RuntimeError(err_dict["message"]) from exc

            if ctx.is_cancelled():
                ctx.update_metadata(current_stage="cancelled")
                ctx.emit(
                    "cancelled",
                    {"stage": "cancelled", "message": "Kronos 预测已取消"},
                    sticky=True,
                )
                raise JobCancelledError("Kronos forecast cancelled")

            result_dict = result.model_dump(mode="json")
            ctx.update_metadata(
                current_stage="completed",
                cached=is_cached,
                symbol=result.symbol,
                exchange=result.exchange,
                lookback_used=result.lookback_used,
            )
            ctx.emit(
                "completed",
                {
                    "stage": "completed",
                    "cached": is_cached,
                    "message": (
                        "命中 Kronos 缓存, 直接复用预测结果" if is_cached else "Kronos 预测完成"
                    ),
                    "result": result_dict,
                },
                sticky=True,
            )
            return result_dict

        snapshot = job_manager.submit("kronos", _worker, metadata=base_meta)
        return KronosForecastCreatedResponse(
            job_id=snapshot.job_id,
            status=snapshot.status,
            cached=False,
            source=norm_source,
            symbol=norm_symbol,
            exchange=norm_exchange,
            timeframe=tf,
            model_size=resolved_model_size,
            lookback=resolved_lookback,
            pred_len=resolved_pred_len,
            sample_count=resolved_samples,
            temperature=resolved_temp,
            top_p=resolved_top_p,
            result=None,
        )

    def _build_job_error(self, exc: Exception) -> dict[str, Any]:
        secrets = self._active_secrets()
        if isinstance(exc, WebAPIError):
            safe_msg = sanitize_error_text(exc.message, secrets=secrets)
            return {"code": exc.code, "message": safe_msg, "detail": exc.detail}
        if isinstance(exc, KronosDependencyError):
            safe_msg = sanitize_error_text(str(exc), secrets=secrets)
            return {
                "code": exc.code,
                "message": safe_msg,
                "detail": {
                    "missing_packages": list(exc.missing_packages),
                    "install_hint": exc.install_hint,
                },
            }
        if isinstance(exc, KronosError):
            safe_msg = sanitize_error_text(str(exc), secrets=secrets)
            return {"code": exc.code, "message": safe_msg, "detail": None}
        safe_msg = sanitize_error_text(str(exc) or type(exc).__name__, secrets=secrets)
        return {"code": "kronos_forecast_failed", "message": safe_msg, "detail": None}

    def require_forecast_job(self, job_id: str) -> JobSnapshot:
        """Look up *job_id* and ensure it is a ``kronos`` job, raising 404 otherwise."""
        job_manager = self._require_job_manager()
        snap = job_manager.get_job(job_id)
        if snap is None or snap.kind != "kronos":
            raise WebAPIError(
                404,
                "kronos_job_not_found",
                f"Kronos forecast job {job_id!r} not found.",
            )
        return snap

    def get_forecast_job(self, job_id: str) -> KronosForecastJobResponse:
        """Return current job snapshot, stage, result, or sanitized error for *job_id*."""
        snap = self.require_forecast_job(job_id)
        meta = snap.metadata
        current_stage: KronosForecastStage
        if snap.status == "completed":
            current_stage = "completed"
        elif snap.status == "cancelled":
            current_stage = "cancelled"
        elif snap.status == "failed":
            current_stage = "failed"
        else:
            raw_stage = meta.get("current_stage", "queued")
            current_stage = raw_stage if isinstance(raw_stage, str) else "queued"  # type: ignore[assignment]

        parsed_result: KronosForecastResult | None = None
        if isinstance(snap.result, KronosForecastResult):
            parsed_result = snap.result
        elif isinstance(snap.result, dict):
            parsed_result = KronosForecastResult.model_validate(snap.result)

        error_payload = meta.get("error_detail") or snap.error
        return KronosForecastJobResponse(
            job_id=snap.job_id,
            status=snap.status,
            current_stage=current_stage,
            cached=bool(meta.get("cached", False)),
            source=meta.get("source", "ashare"),
            symbol=str(meta.get("symbol", "")),
            exchange=str(meta.get("exchange", "")),
            timeframe=str(meta.get("timeframe", "1d")),
            model_size=meta.get("model_size", "small"),
            lookback=int(meta.get("lookback", 400)),
            lookback_used=(
                int(meta["lookback_used"]) if meta.get("lookback_used") is not None else None
            ),
            pred_len=int(meta.get("pred_len", 20)),
            sample_count=int(meta.get("sample_count", 10)),
            temperature=float(meta.get("temperature", 1.0)),
            top_p=float(meta.get("top_p", 0.9)),
            created_at_ms=snap.created_at_ms,
            started_at_ms=snap.started_at_ms,
            finished_at_ms=snap.finished_at_ms,
            last_event_id=snap.last_event_id,
            result=parsed_result,
            error=error_payload if isinstance(error_payload, dict) else None,
        )

    def cancel_forecast_job(self, job_id: str) -> KronosForecastCancelResponse:
        """Signal cooperative cancellation for *job_id*."""
        self.require_forecast_job(job_id)
        job_manager = self._require_job_manager()
        cancelled = job_manager.cancel(job_id)
        updated = self.require_forecast_job(job_id)
        return KronosForecastCancelResponse(
            job_id=job_id,
            cancelled=cancelled,
            status=updated.status,
        )
