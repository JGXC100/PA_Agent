"""KronosService: closed-bar preparation, calendar projection, aggregation, and LRU cache."""
from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from pa_agent.config.settings import (
    KronosModelSize,
    KronosSettings,
    validate_kronos_hf_endpoint,
    validate_kronos_local_model_dir,
)
from pa_agent.data.base import KlineBar
from pa_agent.kronos._calendar import (
    build_time_stamps,
    classify_market_calendar,
    project_future_timestamps,
)
from pa_agent.kronos._postprocess import aggregate_trajectories
from pa_agent.kronos._types import (
    DEFAULT_KRONOS_CACHE_MAX_SIZE,
    KRONOS_INSTALL_HINT,
    KRONOS_MODEL_PRESETS,
    MIN_KRONOS_HISTORY_BARS,
    KronosBackendPredictRequest,
    KronosCancelledError,
    KronosForecastResult,
    KronosInferenceBackend,
    KronosPreloadResult,
    KronosStatusSnapshot,
    KronosUnloadResult,
    KronosValidationError,
    resolve_weight_source,
)
from pa_agent.util.threading import CancelToken
from pa_agent.util.timefmt import now_local_ms


@dataclass(frozen=True)
class ExactCacheKey:
    """Canonical hashable LRU cache key for a completed Kronos forecast."""

    source: str
    symbol: str
    exchange: str
    timeframe: str
    k1_ts_open_ms: int
    model_size: KronosModelSize
    pred_len: int
    sample_count: int
    lookback_used: int
    temperature: float
    top_p: float

    def matches_analysis_reuse(
        self,
        *,
        source: str,
        symbol: str,
        exchange: str,
        timeframe: str,
        k1_ts_open_ms: int,
        model_size: KronosModelSize,
        pred_len: int,
    ) -> bool:
        """Return True when this cache entry matches AI-analysis preflight reuse identity."""
        return (
            self.source == source
            and self.symbol == symbol
            and self.exchange == exchange
            and self.timeframe == timeframe
            and self.k1_ts_open_ms == k1_ts_open_ms
            and self.model_size == model_size
            and self.pred_len == pred_len
        )

    def matches_degraded_lookback(self, target: ExactCacheKey) -> bool:
        """Return True when all exact parameters except ``lookback_used`` match *target*."""
        return (
            self.matches_analysis_reuse(
                source=target.source,
                symbol=target.symbol,
                exchange=target.exchange,
                timeframe=target.timeframe,
                k1_ts_open_ms=target.k1_ts_open_ms,
                model_size=target.model_size,
                pred_len=target.pred_len,
            )
            and self.sample_count == target.sample_count
            and self.temperature == target.temperature
            and self.top_p == target.top_p
        )


def _extract_closed_bars_desc(bars: Sequence[KlineBar]) -> list[KlineBar]:
    """Return strictly closed bars sorted newest-first, deduplicating by ``ts_open``."""
    closed_only = [b for b in bars if bool(b.closed)]
    if not closed_only:
        return []
    # Deduplicate by integer ms timestamp while sorting newest-first
    by_ts: dict[int, KlineBar] = {}
    for bar in closed_only:
        ts_ms = int(bar.ts_open)
        if ts_ms not in by_ts:
            by_ts[ts_ms] = bar
    return [by_ts[ts] for ts in sorted(by_ts.keys(), reverse=True)]


def _prepare_ohlcv_matrix(bars_asc: Sequence[KlineBar]) -> np.ndarray:
    """Convert oldest-first closed bars into float32 (L, 6) ``[O, H, L, C, V, Amt]``."""
    matrix = np.zeros((len(bars_asc), 6), dtype=np.float32)
    for idx, bar in enumerate(bars_asc):
        o = float(bar.open)
        h = float(bar.high)
        lo = float(bar.low)
        c = float(bar.close)
        if not all(math.isfinite(x) and x > 0.0 for x in (o, h, lo, c)):
            raise KronosValidationError(
                f"历史 K 线第 {idx + 1} 根存在非法 OHLC 价格 (open={o}, high={h}, low={lo}, close={c})。"
            )
        vol = float(bar.volume) if bar.volume is not None else 0.0
        amt = float(getattr(bar, "amount", 0.0) or 0.0)
        matrix[idx, 0] = o
        matrix[idx, 1] = max(o, h, lo, c)
        matrix[idx, 2] = min(o, h, lo, c)
        matrix[idx, 3] = c
        matrix[idx, 4] = vol if (math.isfinite(vol) and vol >= 0.0) else 0.0
        matrix[idx, 5] = amt if (math.isfinite(amt) and amt >= 0.0) else 0.0
    return matrix


def _validate_settings_paths(settings: KronosSettings) -> None:
    ep_err = validate_kronos_hf_endpoint(settings.hf_endpoint)
    if ep_err:
        raise KronosValidationError(ep_err)
    dir_err = validate_kronos_local_model_dir(settings.local_model_dir)
    if dir_err:
        raise KronosValidationError(dir_err)


def _normalize_key_parts(
    *,
    source: str,
    symbol: str,
    exchange: str,
    timeframe: str,
) -> tuple[str, str, str, str]:
    return (
        (source or "").strip().lower(),
        (symbol or "").strip().upper(),
        (exchange or "").strip().upper(),
        (timeframe or "").strip(),
    )


class KronosService:
    """Core coordinator for Kronos forecasting, readiness probing, model lifecycle, and LRU cache."""

    def __init__(
        self,
        *,
        backend: KronosInferenceBackend | None = None,
        cache_max_size: int = DEFAULT_KRONOS_CACHE_MAX_SIZE,
    ) -> None:
        if backend is None:
            from pa_agent.kronos._backend import PyTorchKronosBackend

            backend = PyTorchKronosBackend()
        self._backend: KronosInferenceBackend = backend
        self._cache_max_size = max(1, int(cache_max_size))
        self._cache: OrderedDict[ExactCacheKey, KronosForecastResult] = OrderedDict()
        self._cache_lock = threading.Lock()

    @property
    def cache_size(self) -> int:
        with self._cache_lock:
            return len(self._cache)

    def clear_cache(self) -> None:
        with self._cache_lock:
            self._cache.clear()

    def get_status(self, settings: KronosSettings) -> KronosStatusSnapshot:
        """Probe dependency availability, resolved compute device, and model-cache state."""
        probe = self._backend.probe_status(settings)
        return KronosStatusSnapshot(
            available=probe.available,
            missing_packages=list(probe.missing_packages),
            install_hint=KRONOS_INSTALL_HINT,
            configured_device=settings.device,
            resolved_device=probe.resolved_device,
            device_error=probe.device_error,
            cuda_available=probe.cuda_available,
            mps_available=probe.mps_available,
            loaded=probe.loaded,
            loaded_model_size=probe.loaded_model_size,
            loaded_device=probe.loaded_device,
            loaded_weight_source=probe.loaded_weight_source,
            model_size=settings.model_size,
            lookback=settings.lookback,
            pred_len=settings.pred_len,
            sample_count=settings.sample_count,
            temperature=settings.temperature,
            top_p=settings.top_p,
            inject_into_analysis=settings.inject_into_analysis,
            hf_endpoint=settings.hf_endpoint,
            local_model_dir=settings.local_model_dir,
            effective_weight_source=resolve_weight_source(
                settings.hf_endpoint, settings.local_model_dir
            ).source_id,
        )

    def preload(
        self,
        settings: KronosSettings,
        *,
        model_size: KronosModelSize | None = None,
        cancel_token: CancelToken | None = None,
    ) -> KronosPreloadResult:
        """Download and/or load tokenizer and model weights into the backend singleton cache."""
        _validate_settings_paths(settings)
        target_size = model_size or settings.model_size
        if target_size not in KRONOS_MODEL_PRESETS:
            raise KronosValidationError(f"不支持的 Kronos 模型规格: {target_size!r}")
        if cancel_token is not None and cancel_token.is_set():
            raise KronosCancelledError("Kronos 模型预加载已取消。")
        return self._backend.preload(settings, model_size=target_size, cancel_token=cancel_token)

    def unload(self) -> KronosUnloadResult:
        """Release any loaded tokenizer and model weights from RAM/VRAM."""
        return self._backend.unload()

    def get_exact_cached_forecast(
        self,
        *,
        source: str,
        symbol: str,
        exchange: str = "",
        timeframe: str,
        k1_ts_open_ms: int,
        model_size: KronosModelSize,
        pred_len: int,
        sample_count: int,
        lookback: int,
        temperature: float,
        top_p: float,
    ) -> KronosForecastResult | None:
        """Return an exact LRU cache hit and promote it to most-recently-used."""
        s_norm, sym_norm, ex_norm, tf_norm = _normalize_key_parts(
            source=source,
            symbol=symbol,
            exchange=exchange,
            timeframe=timeframe,
        )
        target_lookback = int(lookback)
        target_temp = round(float(temperature), 6)
        target_top_p = round(float(top_p), 6)
        key = ExactCacheKey(
            source=s_norm,
            symbol=sym_norm,
            exchange=ex_norm,
            timeframe=tf_norm,
            k1_ts_open_ms=int(k1_ts_open_ms),
            model_size=model_size,
            pred_len=int(pred_len),
            sample_count=int(sample_count),
            lookback_used=target_lookback,
            temperature=target_temp,
            top_p=target_top_p,
        )
        with self._cache_lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
            # Also match degraded short-history entries whose requested lookback equals target_lookback
            for existing_key in reversed(list(self._cache.keys())):
                if existing_key.matches_degraded_lookback(key):
                    entry = self._cache[existing_key]
                    if entry.lookback_requested == target_lookback:
                        self._cache.move_to_end(existing_key)
                        return entry
            return None

    def find_cached_forecast(
        self,
        *,
        source: str,
        symbol: str,
        exchange: str = "",
        timeframe: str,
        k1_ts_open_ms: int,
        model_size: KronosModelSize,
        pred_len: int,
    ) -> KronosForecastResult | None:
        """Find the most recent cached forecast matching analysis reuse identity."""
        s_norm, sym_norm, ex_norm, tf_norm = _normalize_key_parts(
            source=source,
            symbol=symbol,
            exchange=exchange,
            timeframe=timeframe,
        )
        target_ts = int(k1_ts_open_ms)
        target_pred_len = int(pred_len)

        with self._cache_lock:
            for key in reversed(list(self._cache.keys())):
                if key.matches_analysis_reuse(
                    source=s_norm,
                    symbol=sym_norm,
                    exchange=ex_norm,
                    timeframe=tf_norm,
                    k1_ts_open_ms=target_ts,
                    model_size=model_size,
                    pred_len=target_pred_len,
                ):
                    self._cache.move_to_end(key)
                    return self._cache[key]
        return None

    def _put_cache(self, key: ExactCacheKey, result: KronosForecastResult) -> None:
        with self._cache_lock:
            self._cache[key] = result
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_max_size:
                self._cache.popitem(last=False)

    def forecast(
        self,
        bars: Sequence[KlineBar],
        *,
        source: str,
        symbol: str,
        timeframe: str,
        settings: KronosSettings,
        exchange: str = "",
        model_size: KronosModelSize | None = None,
        lookback: int | None = None,
        pred_len: int | None = None,
        sample_count: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        force_refresh: bool = False,
        cancel_token: CancelToken | None = None,
    ) -> KronosForecastResult:
        """Run end-to-end closed-bar preparation, inference, post-processing, and LRU caching."""
        _validate_settings_paths(settings)

        resolved_model_size = model_size or settings.model_size
        if resolved_model_size not in KRONOS_MODEL_PRESETS:
            raise KronosValidationError(f"不支持的 Kronos 模型规格: {resolved_model_size!r}")
        preset = KRONOS_MODEL_PRESETS[resolved_model_size]

        resolved_lookback = settings.lookback if lookback is None else int(lookback)
        resolved_pred_len = settings.pred_len if pred_len is None else int(pred_len)
        resolved_samples = settings.sample_count if sample_count is None else int(sample_count)
        resolved_temp = settings.temperature if temperature is None else float(temperature)
        resolved_top_p = settings.top_p if top_p is None else float(top_p)

        if resolved_lookback < MIN_KRONOS_HISTORY_BARS:
            raise KronosValidationError(
                f"历史回看窗口 lookback 必须 >= {MIN_KRONOS_HISTORY_BARS} (当前: {resolved_lookback})。"
            )
        if not (1 <= resolved_pred_len <= 120):
            raise KronosValidationError(f"预测步数 pred_len 必须在 1-120 之间 (当前: {resolved_pred_len})。")
        if not (1 <= resolved_samples <= 30):
            raise KronosValidationError(f"采样条数 sample_count 必须在 1-30 之间 (当前: {resolved_samples})。")
        if not (0.0 < resolved_temp <= 5.0):
            raise KronosValidationError(f"采样温度 temperature 必须在 (0, 5] 之间 (当前: {resolved_temp})。")
        if not (0.0 < resolved_top_p <= 1.0):
            raise KronosValidationError(f"核采样 top_p 必须在 (0, 1] 之间 (当前: {resolved_top_p})。")

        if cancel_token is not None and cancel_token.is_set():
            raise KronosCancelledError("Kronos 预测已取消。")

        closed_desc = _extract_closed_bars_desc(bars)
        if len(closed_desc) < MIN_KRONOS_HISTORY_BARS:
            raise KronosValidationError(
                f"已收盘 K 线不足 {MIN_KRONOS_HISTORY_BARS} 根 (当前仅 {len(closed_desc)} 根), 无法运行 Kronos 预测。"
            )

        clamped_lookback = min(resolved_lookback, preset.max_context)
        window_desc = closed_desc[:clamped_lookback]
        lookback_used = len(window_desc)
        bars_asc = list(reversed(window_desc))
        k1 = bars_asc[-1]
        k1_ts_open_ms = int(k1.ts_open)
        last_close = float(k1.close)

        s_norm, sym_norm, ex_norm, tf_norm = _normalize_key_parts(
            source=source,
            symbol=symbol,
            exchange=exchange,
            timeframe=timeframe,
        )
        cache_key = ExactCacheKey(
            source=s_norm,
            symbol=sym_norm,
            exchange=ex_norm,
            timeframe=tf_norm,
            k1_ts_open_ms=k1_ts_open_ms,
            model_size=resolved_model_size,
            pred_len=resolved_pred_len,
            sample_count=resolved_samples,
            lookback_used=lookback_used,
            temperature=round(resolved_temp, 6),
            top_p=round(resolved_top_p, 6),
        )

        if not force_refresh:
            cached = self.get_exact_cached_forecast(
                source=source,
                symbol=symbol,
                exchange=exchange,
                timeframe=timeframe,
                k1_ts_open_ms=k1_ts_open_ms,
                model_size=resolved_model_size,
                pred_len=resolved_pred_len,
                sample_count=resolved_samples,
                lookback=lookback_used,
                temperature=resolved_temp,
                top_p=resolved_top_p,
            )
            if cached is not None:
                return cached

        ohlcv_history = _prepare_ohlcv_matrix(bars_asc)
        calendar_kind = classify_market_calendar(source, symbol=symbol, exchange=exchange)
        hist_timestamps_ms = [int(b.ts_open) for b in bars_asc]
        future_timestamps_ms = project_future_timestamps(
            k1_ts_open_ms,
            resolved_pred_len,
            source=source,
            symbol=symbol,
            exchange=exchange,
            timeframe=timeframe,
            history_timestamps_ms=hist_timestamps_ms,
        )
        x_stamps = build_time_stamps(hist_timestamps_ms, calendar_kind=calendar_kind)
        y_stamps = build_time_stamps(future_timestamps_ms, calendar_kind=calendar_kind)

        if cancel_token is not None and cancel_token.is_set():
            raise KronosCancelledError("Kronos 预测已取消。")

        req = KronosBackendPredictRequest(
            ohlcv_history=ohlcv_history,
            x_timestamps=x_stamps,
            y_timestamps=y_stamps,
            pred_len=resolved_pred_len,
            sample_count=resolved_samples,
            temperature=resolved_temp,
            top_p=resolved_top_p,
            model_size=resolved_model_size,
            device=settings.device,
            hf_endpoint=settings.hf_endpoint,
            local_model_dir=settings.local_model_dir,
        )

        t0 = time.perf_counter()
        backend_resp = self._backend.predict_trajectories(req, cancel_token=cancel_token)
        latency_ms = max(0, round((time.perf_counter() - t0) * 1000))

        if cancel_token is not None and cancel_token.is_set():
            raise KronosCancelledError("Kronos 预测已取消。")

        predicted_bars, quantiles, summary = aggregate_trajectories(
            backend_resp.trajectories,
            future_timestamps_ms=future_timestamps_ms,
            last_close=last_close,
        )

        result = KronosForecastResult(
            source=s_norm,
            symbol=symbol.strip(),
            exchange=ex_norm,
            timeframe=tf_norm,
            model_size=resolved_model_size,
            device=backend_resp.resolved_device,
            lookback_requested=resolved_lookback,
            lookback_used=lookback_used,
            pred_len=resolved_pred_len,
            sample_count=resolved_samples,
            temperature=resolved_temp,
            top_p=resolved_top_p,
            latency_ms=latency_ms,
            generated_at_ms=now_local_ms(),
            k1_ts_open_ms=k1_ts_open_ms,
            last_close=last_close,
            predicted_bars=predicted_bars,
            quantiles=quantiles,
            summary=summary,
        )
        self._put_cache(cache_key, result)
        return result
