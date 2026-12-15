"""Unit tests for the Qt-free Kronos core domain package via its public seam."""
from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from pa_agent.config.settings import KronosModelSize, KronosSettings
from pa_agent.data.base import KlineBar
from pa_agent.data.snapshot import build_analysis_frame
from pa_agent.kronos import (
    KRONOS_MODEL_PRESETS,
    KronosBackendPredictRequest,
    KronosBackendPredictResponse,
    KronosBackendStatus,
    KronosCancelledError,
    KronosPreloadResult,
    KronosService,
    KronosUnloadResult,
    KronosValidationError,
    classify_market_calendar,
    compute_kronos_alignment,
    format_kronos_prompt_summary,
    parse_timeframe,
    project_future_timestamps,
)
from pa_agent.util.threading import CancelToken

CN_TZ = ZoneInfo("Asia/Shanghai")


class FakeKronosBackend:
    """Deterministic in-memory KronosInferenceBackend double for public-seam tests."""

    def __init__(
        self,
        *,
        available: bool = True,
        resolved_device: str = "fake-cpu",
        trajectories_fn=None,
    ) -> None:
        self.available = available
        self.resolved_device = resolved_device
        self.trajectories_fn = trajectories_fn
        self.predict_calls: list[KronosBackendPredictRequest] = []
        self.loaded_model: KronosModelSize | None = None
        self.loaded_device: str | None = None
        self.loaded_weight_source: str | None = None

    def probe_status(self, settings: KronosSettings) -> KronosBackendStatus:
        return KronosBackendStatus(
            available=self.available,
            missing_packages=() if self.available else ("torch", "huggingface_hub", "einops", "safetensors"),
            resolved_device=self.resolved_device if self.available else "cpu",
            loaded=self.loaded_model is not None,
            loaded_model_size=self.loaded_model,
            loaded_device=self.loaded_device,
            loaded_weight_source=self.loaded_weight_source,
        )

    def preload(
        self,
        settings: KronosSettings,
        *,
        model_size: KronosModelSize | None = None,
        cancel_token: CancelToken | None = None,
    ) -> KronosPreloadResult:
        target = model_size or settings.model_size
        already = self.loaded_model == target and self.loaded_device == self.resolved_device
        self.loaded_model = target
        self.loaded_device = self.resolved_device
        self.loaded_weight_source = (
            f"local:{settings.local_model_dir}"
            if settings.local_model_dir
            else f"mirror:{settings.hf_endpoint}"
            if settings.hf_endpoint
            else "huggingface:https://huggingface.co"
        )
        return KronosPreloadResult(
            ok=True,
            model_size=target,
            resolved_device=self.resolved_device,
            weight_source=self.loaded_weight_source,
            already_loaded=already,
            load_time_ms=5,
            message="ok",
        )

    def unload(self) -> KronosUnloadResult:
        prev_model = self.loaded_model
        prev_dev = self.loaded_device
        was_loaded = prev_model is not None
        self.loaded_model = None
        self.loaded_device = None
        self.loaded_weight_source = None
        return KronosUnloadResult(
            ok=True,
            unloaded=was_loaded,
            previous_model_size=prev_model,
            previous_device=prev_dev,
            message="unloaded" if was_loaded else "nothing loaded",
        )

    def predict_trajectories(
        self,
        request: KronosBackendPredictRequest,
        *,
        cancel_token: CancelToken | None = None,
    ) -> KronosBackendPredictResponse:
        self.predict_calls.append(request)
        if self.trajectories_fn is not None:
            raw = self.trajectories_fn(request, cancel_token)
        else:
            last_close = float(request.ohlcv_history[-1, 3])
            raw = np.zeros((request.sample_count, request.pred_len, 6), dtype=np.float32)
            for s in range(request.sample_count):
                drift = 1.0 + 0.002 * (s - request.sample_count / 2 + 1)
                for t in range(request.pred_len):
                    base = last_close * (drift ** (t + 1))
                    raw[s, t, 0] = base * 0.998
                    raw[s, t, 1] = base * 1.005
                    raw[s, t, 2] = base * 0.995
                    raw[s, t, 3] = base
                    raw[s, t, 4] = 1000.0
                    raw[s, t, 5] = base * 1000.0
        return KronosBackendPredictResponse(
            trajectories=raw,
            resolved_device=self.resolved_device,
            weight_source="fake",
        )


def _make_daily_bars(
    count: int,
    *,
    start_dt: datetime | None = None,
    volume: float = 10_000.0,
    amount: float = 1_000_000.0,
    include_forming_head: bool = False,
) -> list[KlineBar]:
    """Return newest-first closed bars (plus optional forming bar at index 0)."""
    dt = start_dt or datetime(2026, 1, 5, 0, 0, tzinfo=CN_TZ)
    asc: list[KlineBar] = []
    idx = 0
    while len(asc) < count:
        if dt.weekday() < 5:
            price = 100.0 + idx * 0.5
            asc.append(
                KlineBar(
                    seq=0,
                    ts_open=float(int(dt.timestamp() * 1000)),
                    open=price,
                    high=price + 1.0,
                    low=price - 1.0,
                    close=price + 0.2,
                    volume=volume,
                    amount=amount,
                    closed=True,
                )
            )
            idx += 1
        dt += timedelta(days=1)

    newest_first = list(reversed(asc))
    rebased = [
        KlineBar(
            seq=i + 1,
            ts_open=b.ts_open,
            open=b.open,
            high=b.high,
            low=b.low,
            close=b.close,
            volume=b.volume,
            amount=b.amount,
            closed=True,
        )
        for i, b in enumerate(newest_first)
    ]
    if include_forming_head:
        forming_ts = rebased[0].ts_open + 86_400_000.0
        rebased.insert(
            0,
            KlineBar(
                seq=0,
                ts_open=forming_ts,
                open=999.0,
                high=1001.0,
                low=998.0,
                close=1000.0,
                volume=50.0,
                amount=50_000.0,
                closed=False,
            ),
        )
    return rebased


def test_model_presets_match_official_huggingface_repos_and_context_limits() -> None:
    assert set(KRONOS_MODEL_PRESETS.keys()) == {"mini", "small", "base"}
    assert KRONOS_MODEL_PRESETS["mini"].model_repo == "NeoQuasar/Kronos-mini"
    assert KRONOS_MODEL_PRESETS["mini"].tokenizer_repo == "NeoQuasar/Kronos-Tokenizer-2k"
    assert KRONOS_MODEL_PRESETS["mini"].max_context == 2048

    assert KRONOS_MODEL_PRESETS["small"].model_repo == "NeoQuasar/Kronos-small"
    assert KRONOS_MODEL_PRESETS["small"].tokenizer_repo == "NeoQuasar/Kronos-Tokenizer-base"
    assert KRONOS_MODEL_PRESETS["small"].max_context == 512

    assert KRONOS_MODEL_PRESETS["base"].model_repo == "NeoQuasar/Kronos-base"
    assert KRONOS_MODEL_PRESETS["base"].tokenizer_repo == "NeoQuasar/Kronos-Tokenizer-base"
    assert KRONOS_MODEL_PRESETS["base"].max_context == 512


def test_forecast_strips_forming_bar_clamps_lookback_and_degrades_gracefully() -> None:
    backend = FakeKronosBackend()
    service = KronosService(backend=backend)
    settings = KronosSettings(model_size="small", lookback=1000, pred_len=5, sample_count=4)

    # 1. Forming bar at head is excluded; 600 closed bars clamp to small's max_context=512
    bars_600 = _make_daily_bars(600, include_forming_head=True)
    res_small = service.forecast(
        bars_600,
        source="ashare",
        symbol="000001",
        timeframe="1d",
        settings=settings,
    )
    assert res_small.lookback_used == 512
    assert res_small.k1_ts_open_ms == int(bars_600[1].ts_open)
    assert res_small.last_close == pytest.approx(bars_600[1].close)
    req_small = backend.predict_calls[-1]
    assert req_small.ohlcv_history.shape == (512, 6)
    # Oldest-first order: last row matches K1 (not forming bar!)
    assert req_small.ohlcv_history[-1, 3] == pytest.approx(bars_600[1].close)
    assert req_small.ohlcv_history[0, 3] < req_small.ohlcv_history[-1, 3]

    # 2. Mini supports up to 2048 context
    bars_700 = _make_daily_bars(700)
    res_mini = service.forecast(
        bars_700,
        source="ashare",
        symbol="000001",
        timeframe="1d",
        settings=KronosSettings(model_size="mini", lookback=700, pred_len=5, sample_count=3),
    )
    assert res_mini.lookback_used == 700
    assert backend.predict_calls[-1].ohlcv_history.shape == (700, 6)

    # 3. Fewer closed bars than requested degrades gracefully when >= 10
    bars_25 = _make_daily_bars(25)
    res_short = service.forecast(
        bars_25,
        source="ashare",
        symbol="688981",
        timeframe="1d",
        settings=KronosSettings(model_size="small", lookback=400, pred_len=5, sample_count=3),
    )
    assert res_short.lookback_used == 25
    assert backend.predict_calls[-1].ohlcv_history.shape == (25, 6)

    # 4. Fewer than 10 closed bars (even with a forming bar making 10 total) is rejected clearly
    bars_9_plus_forming = _make_daily_bars(9, include_forming_head=True)
    with pytest.raises(KronosValidationError, match="10"):
        service.forecast(
            bars_9_plus_forming,
            source="ashare",
            symbol="688981",
            timeframe="1d",
            settings=settings,
        )


def test_forecast_preserves_amount_and_zero_fills_missing_or_non_finite_volume_amount() -> None:
    backend = FakeKronosBackend()
    service = KronosService(backend=backend)
    settings = KronosSettings(lookback=20, pred_len=3, sample_count=2)

    # 1. A-share bars passed through build_analysis_frame retain real turnover amount
    raw_ashare = _make_daily_bars(20, volume=12_345.0, amount=88_765_432.5)
    frame = build_analysis_frame(raw_ashare, 20, "000001", "1d")
    assert frame is not None
    assert frame.bars[0].amount == pytest.approx(88_765_432.5)

    service.forecast(
        frame.bars,
        source="ashare",
        symbol="000001",
        timeframe="1d",
        settings=settings,
    )
    hist_ashare = backend.predict_calls[-1].ohlcv_history
    assert np.allclose(hist_ashare[:, 4], 12_345.0)
    assert np.allclose(hist_ashare[:, 5], 88_765_432.5)

    # 2. Spot gold / forex with zero, NaN, inf, or negative volume/amount zero-fills cleanly
    base_dt = datetime(2026, 2, 2, 0, 0, tzinfo=UTC)
    gold_bars: list[KlineBar] = []
    for i in range(15):
        vol = [0.0, math.nan, math.inf, -5.0, 0.0][i % 5]
        amt = [0.0, math.nan, -10.0, math.inf, 0.0][i % 5]
        gold_bars.append(
            KlineBar(
                seq=15 - i,
                ts_open=float(int((base_dt + timedelta(hours=i)).timestamp() * 1000)),
                open=2650.0 + i,
                high=2655.0 + i,
                low=2648.0 + i,
                close=2652.0 + i,
                volume=vol,
                amount=amt,
                closed=True,
            )
        )
    gold_bars.reverse()
    service.forecast(
        gold_bars,
        source="tradingview",
        exchange="OANDA",
        symbol="XAUUSD",
        timeframe="1h",
        settings=settings,
    )
    hist_gold = backend.predict_calls[-1].ohlcv_history
    assert np.all(np.isfinite(hist_gold))
    assert np.allclose(hist_gold[:, 4], 0.0)
    assert np.allclose(hist_gold[:, 5], 0.0)


def test_calendar_distinguishes_monthly_1M_from_minute_1m() -> None:
    assert parse_timeframe("1M") == (1, "M")
    assert parse_timeframe("1m") == (1, "m")
    assert parse_timeframe("15m") == (15, "m")
    assert parse_timeframe("4h") == (4, "h")
    assert parse_timeframe("1d") == (1, "d")
    assert parse_timeframe("1w") == (1, "w")
    with pytest.raises(KronosValidationError):
        parse_timeframe("bad_tf")

    # 2026-01-31 (Sat) or 2026-01-30 (Fri) -> 1M preserves anchor day across months without permanent Feb drift
    anchor_jan = int(datetime(2026, 1, 30, 0, 0, tzinfo=CN_TZ).timestamp() * 1000)
    monthly = project_future_timestamps(anchor_jan, 3, source="ashare", timeframe="1M")
    monthly_dates = [datetime.fromtimestamp(ts / 1000, tz=CN_TZ).strftime("%Y-%m-%d") for ts in monthly]
    # 2026-02-28 (Sat -> 2026-03-02 Mon), 2026-03-30 (Mon), 2026-04-30 (Thu)
    assert monthly_dates == ["2026-03-02", "2026-03-30", "2026-04-30"]
    assert monthly[0] > anchor_jan
    assert all(monthly[i] > monthly[i - 1] for i in range(1, len(monthly)))

    # 1m advances by 1 minute (60_000 ms), NOT 1 month!
    anchor_intraday = int(datetime(2026, 1, 30, 10, 0, tzinfo=CN_TZ).timestamp() * 1000)
    minutely = project_future_timestamps(anchor_intraday, 3, source="ashare", timeframe="1m")
    assert [ts - anchor_intraday for ts in minutely] == [60_000, 120_000, 180_000]


def test_ashare_calendar_skips_weekends_midday_breaks_and_uses_cn_session_stamps() -> None:
    assert classify_market_calendar("ashare", "000001") == "ashare"
    assert classify_market_calendar("akshare", "600519") == "ashare"
    assert classify_market_calendar("tushare", "000001.SZ") == "ashare"
    assert classify_market_calendar("tradingview", "600519", "SSE") == "ashare"

    # Daily: Friday 2026-05-08 -> Monday 2026-05-11, Tuesday 2026-05-12
    fri_daily = int(datetime(2026, 5, 8, 0, 0, tzinfo=CN_TZ).timestamp() * 1000)
    daily_ts = project_future_timestamps(fri_daily, 3, source="ashare", timeframe="1d")
    daily_dates = [datetime.fromtimestamp(ts / 1000, tz=CN_TZ).strftime("%Y-%m-%d") for ts in daily_ts]
    assert daily_dates == ["2026-05-11", "2026-05-12", "2026-05-13"]

    # Intraday 15m open-stamped across midday break (11:15 -> 13:00) and Friday close -> Monday 09:30
    fri_1115 = int(datetime(2026, 5, 8, 11, 15, tzinfo=CN_TZ).timestamp() * 1000)
    intra_15m = project_future_timestamps(fri_1115, 10, source="ashare", timeframe="15m")
    intra_labels = [datetime.fromtimestamp(ts / 1000, tz=CN_TZ).strftime("%Y-%m-%d %H:%M") for ts in intra_15m]
    assert intra_labels == [
        "2026-05-08 13:00",
        "2026-05-08 13:15",
        "2026-05-08 13:30",
        "2026-05-08 13:45",
        "2026-05-08 14:00",
        "2026-05-08 14:15",
        "2026-05-08 14:30",
        "2026-05-08 14:45",
        "2026-05-11 09:30",
        "2026-05-11 09:45",
    ]

    # Intraday 1h close-stamped (11:30 -> 14:00 -> 15:00 -> Mon 10:30)
    fri_1130 = int(datetime(2026, 5, 8, 11, 30, tzinfo=CN_TZ).timestamp() * 1000)
    intra_1h_close = project_future_timestamps(fri_1130, 4, source="ashare", timeframe="1h")
    close_labels = [datetime.fromtimestamp(ts / 1000, tz=CN_TZ).strftime("%Y-%m-%d %H:%M") for ts in intra_1h_close]
    assert close_labels == [
        "2026-05-08 14:00",
        "2026-05-08 15:00",
        "2026-05-11 10:30",
        "2026-05-11 11:30",
    ]

    # Intraday 4h on A-share (1 full trading day = 4 trading hours) skips weekends
    fri_0930 = int(datetime(2026, 5, 8, 9, 30, tzinfo=CN_TZ).timestamp() * 1000)
    intra_4h = project_future_timestamps(fri_0930, 2, source="ashare", timeframe="4h")
    labels_4h = [datetime.fromtimestamp(ts / 1000, tz=CN_TZ).strftime("%Y-%m-%d %H:%M") for ts in intra_4h]
    assert labels_4h == ["2026-05-11 09:30", "2026-05-12 09:30"]

    # Verify Kronos x_timestamps / y_timestamps use Asia/Shanghai local hours (9..14), not UTC (1..6)
    backend = FakeKronosBackend()
    service = KronosService(backend=backend)
    intraday_bars: list[KlineBar] = []
    # Build 12 hourly A-share bars ending Fri 2026-05-08 10:30 CN
    slots = [
        datetime(2026, 5, 5, 9, 30, tzinfo=CN_TZ),
        datetime(2026, 5, 5, 10, 30, tzinfo=CN_TZ),
        datetime(2026, 5, 5, 13, 0, tzinfo=CN_TZ),
        datetime(2026, 5, 5, 14, 0, tzinfo=CN_TZ),
        datetime(2026, 5, 6, 9, 30, tzinfo=CN_TZ),
        datetime(2026, 5, 6, 10, 30, tzinfo=CN_TZ),
        datetime(2026, 5, 6, 13, 0, tzinfo=CN_TZ),
        datetime(2026, 5, 6, 14, 0, tzinfo=CN_TZ),
        datetime(2026, 5, 7, 9, 30, tzinfo=CN_TZ),
        datetime(2026, 5, 7, 10, 30, tzinfo=CN_TZ),
        datetime(2026, 5, 7, 13, 0, tzinfo=CN_TZ),
        datetime(2026, 5, 7, 14, 0, tzinfo=CN_TZ),
        datetime(2026, 5, 8, 9, 30, tzinfo=CN_TZ),
        datetime(2026, 5, 8, 10, 30, tzinfo=CN_TZ),
    ]
    for i, dt in enumerate(reversed(slots)):
        intraday_bars.append(
            KlineBar(
                seq=i + 1,
                ts_open=float(int(dt.timestamp() * 1000)),
                open=10.0,
                high=10.5,
                low=9.8,
                close=10.2,
                volume=1000.0,
                amount=10_200.0,
                closed=True,
            )
        )
    service.forecast(
        intraday_bars,
        source="ashare",
        symbol="000001",
        timeframe="1h",
        settings=KronosSettings(lookback=20, pred_len=3, sample_count=2),
    )
    req = backend.predict_calls[-1]
    # Columns: [minute, hour, weekday, day, month]
    assert req.x_timestamps[-1].tolist() == [30.0, 10.0, 4.0, 8.0, 5.0]
    # Next 3 steps: Fri 13:00, Fri 14:00, Mon 09:30 CN
    assert req.y_timestamps[0].tolist() == [0.0, 13.0, 4.0, 8.0, 5.0]
    assert req.y_timestamps[1].tolist() == [0.0, 14.0, 4.0, 8.0, 5.0]
    assert req.y_timestamps[2].tolist() == [30.0, 9.0, 0.0, 11.0, 5.0]


def test_ashare_close_stamped_intraday_detects_convention_from_history_when_anchored_mid_session() -> None:
    """Close-stamped A-share 1h feeds (10:30/11:30/14:00/15:00) stay close-stamped even at 10:30 or 14:00."""
    close_slots_to_1030 = [
        datetime(2026, 5, 5, 10, 30, tzinfo=CN_TZ),
        datetime(2026, 5, 5, 11, 30, tzinfo=CN_TZ),
        datetime(2026, 5, 5, 14, 0, tzinfo=CN_TZ),
        datetime(2026, 5, 5, 15, 0, tzinfo=CN_TZ),
        datetime(2026, 5, 6, 10, 30, tzinfo=CN_TZ),
        datetime(2026, 5, 6, 11, 30, tzinfo=CN_TZ),
        datetime(2026, 5, 6, 14, 0, tzinfo=CN_TZ),
        datetime(2026, 5, 6, 15, 0, tzinfo=CN_TZ),
        datetime(2026, 5, 7, 10, 30, tzinfo=CN_TZ),
        datetime(2026, 5, 7, 11, 30, tzinfo=CN_TZ),
        datetime(2026, 5, 7, 14, 0, tzinfo=CN_TZ),
        datetime(2026, 5, 7, 15, 0, tzinfo=CN_TZ),
        datetime(2026, 5, 8, 10, 30, tzinfo=CN_TZ),
    ]
    close_slots_to_1400 = [
        *close_slots_to_1030,
        datetime(2026, 5, 8, 11, 30, tzinfo=CN_TZ),
        datetime(2026, 5, 8, 14, 0, tzinfo=CN_TZ),
    ]

    def _to_bars(slots: list[datetime]) -> list[KlineBar]:
        return [
            KlineBar(
                seq=idx + 1,
                ts_open=float(int(dt.timestamp() * 1000)),
                open=10.0,
                high=10.5,
                low=9.8,
                close=10.2,
                volume=1000.0,
                amount=10_200.0,
                closed=True,
            )
            for idx, dt in enumerate(reversed(slots))
        ]

    # 1. Anchoring at mid-morning 10:30 -> 11:30, 14:00, 15:00, Mon 10:30
    backend_am = FakeKronosBackend()
    service_am = KronosService(backend=backend_am)
    res_am = service_am.forecast(
        _to_bars(close_slots_to_1030),
        source="ashare",
        symbol="000001",
        timeframe="1h",
        settings=KronosSettings(lookback=20, pred_len=4, sample_count=2),
    )
    am_labels = [
        datetime.fromtimestamp(b.ts_open_ms / 1000, tz=CN_TZ).strftime("%Y-%m-%d %H:%M")
        for b in res_am.predicted_bars
    ]
    assert am_labels == [
        "2026-05-08 11:30",
        "2026-05-08 14:00",
        "2026-05-08 15:00",
        "2026-05-11 10:30",
    ]
    assert backend_am.predict_calls[-1].y_timestamps[0].tolist() == [30.0, 11.0, 4.0, 8.0, 5.0]

    # 2. Anchoring at mid-afternoon 14:00 -> 15:00, Mon 10:30, Mon 11:30
    backend_pm = FakeKronosBackend()
    service_pm = KronosService(backend=backend_pm)
    res_pm = service_pm.forecast(
        _to_bars(close_slots_to_1400),
        source="ashare",
        symbol="000001",
        timeframe="1h",
        settings=KronosSettings(lookback=20, pred_len=3, sample_count=2),
    )
    pm_labels = [
        datetime.fromtimestamp(b.ts_open_ms / 1000, tz=CN_TZ).strftime("%Y-%m-%d %H:%M")
        for b in res_pm.predicted_bars
    ]
    assert pm_labels == [
        "2026-05-08 15:00",
        "2026-05-11 10:30",
        "2026-05-11 11:30",
    ]

    # 3. Direct project_future_timestamps with history_timestamps_ms matches open vs close stamped
    hist_close_ms = [int(dt.timestamp() * 1000) for dt in close_slots_to_1030]
    proj_close = project_future_timestamps(
        hist_close_ms[-1],
        3,
        source="ashare",
        timeframe="1h",
        history_timestamps_ms=hist_close_ms,
    )
    assert [
        datetime.fromtimestamp(ts / 1000, tz=CN_TZ).strftime("%Y-%m-%d %H:%M")
        for ts in proj_close
    ] == [
        "2026-05-08 11:30",
        "2026-05-08 14:00",
        "2026-05-08 15:00",
    ]

    open_hist_ms = [
        int(datetime(2026, 5, 7, 9, 30, tzinfo=CN_TZ).timestamp() * 1000),
        int(datetime(2026, 5, 7, 10, 30, tzinfo=CN_TZ).timestamp() * 1000),
        int(datetime(2026, 5, 7, 13, 0, tzinfo=CN_TZ).timestamp() * 1000),
        int(datetime(2026, 5, 7, 14, 0, tzinfo=CN_TZ).timestamp() * 1000),
        int(datetime(2026, 5, 8, 9, 30, tzinfo=CN_TZ).timestamp() * 1000),
        int(datetime(2026, 5, 8, 10, 30, tzinfo=CN_TZ).timestamp() * 1000),
    ]
    proj_open = project_future_timestamps(
        open_hist_ms[-1],
        3,
        source="ashare",
        timeframe="1h",
        history_timestamps_ms=open_hist_ms,
    )
    assert [
        datetime.fromtimestamp(ts / 1000, tz=CN_TZ).strftime("%Y-%m-%d %H:%M")
        for ts in proj_open
    ] == [
        "2026-05-08 13:00",
        "2026-05-08 14:00",
        "2026-05-11 09:30",
    ]


def test_crypto_projects_24x7_and_external_tradingview_skips_weekends() -> None:
    assert classify_market_calendar("tradingview", "BTCUSDT", "BINANCE") == "crypto"
    assert classify_market_calendar("tradingview", "ETHUSDT", "") == "crypto"
    assert classify_market_calendar("tradingview", "XAUUSD", "OANDA") == "external"
    assert classify_market_calendar("tradingview", "AAPL", "NASDAQ") == "external"
    assert classify_market_calendar("eastmoney_futures", "au2506") == "external"

    # Crypto Friday 23:00 UTC + 1h steps straight into Saturday 00:00, 01:00, 02:00 UTC
    fri_2300_utc = int(datetime(2026, 5, 8, 23, 0, tzinfo=UTC).timestamp() * 1000)
    crypto_1h = project_future_timestamps(
        fri_2300_utc, 3, source="tradingview", symbol="BTCUSDT", exchange="BINANCE", timeframe="1h"
    )
    crypto_labels = [datetime.fromtimestamp(ts / 1000, tz=UTC).strftime("%Y-%m-%d %H:%M") for ts in crypto_1h]
    assert crypto_labels == [
        "2026-05-09 00:00",
        "2026-05-09 01:00",
        "2026-05-09 02:00",
    ]

    # Crypto daily includes Saturday & Sunday
    fri_daily_utc = int(datetime(2026, 5, 8, 0, 0, tzinfo=UTC).timestamp() * 1000)
    crypto_1d = project_future_timestamps(
        fri_daily_utc, 3, source="tradingview", symbol="BTCUSDT", exchange="BINANCE", timeframe="1d"
    )
    assert [datetime.fromtimestamp(ts / 1000, tz=UTC).strftime("%Y-%m-%d") for ts in crypto_1d] == [
        "2026-05-09",
        "2026-05-10",
        "2026-05-11",
    ]

    # Non-crypto TradingView (OANDA:XAUUSD) skips Sat/Sun for both daily and intraday
    gold_1h = project_future_timestamps(
        fri_2300_utc, 3, source="tradingview", symbol="XAUUSD", exchange="OANDA", timeframe="1h"
    )
    gold_1h_dts = [datetime.fromtimestamp(ts / 1000, tz=UTC) for ts in gold_1h]
    assert all(dt.weekday() < 5 for dt in gold_1h_dts)
    assert [dt.strftime("%Y-%m-%d %H:%M") for dt in gold_1h_dts] == [
        "2026-05-11 00:00",
        "2026-05-11 01:00",
        "2026-05-11 02:00",
    ]

    gold_1d = project_future_timestamps(
        fri_daily_utc, 2, source="tradingview", symbol="XAUUSD", exchange="OANDA", timeframe="1d"
    )
    assert [datetime.fromtimestamp(ts / 1000, tz=UTC).strftime("%Y-%m-%d") for ts in gold_1d] == [
        "2026-05-11",
        "2026-05-12",
    ]


def test_postprocess_enforces_ohlc_hygiene_without_ashare_daily_limit_clamping() -> None:
    bars = _make_daily_bars(20)
    last_close = bars[0].close  # ~109.7

    def _broken_and_extreme_trajectories(req: KronosBackendPredictRequest, _ct) -> np.ndarray:
        raw = np.zeros((req.sample_count, req.pred_len, 6), dtype=np.float64)
        # Path 0: inverted H/L, negative volume, +28% A-share jump (must NOT be clamped to +10%!)
        raw[0, 0] = [last_close * 1.15, last_close * 1.10, last_close * 1.30, last_close * 1.28, -500.0, -10.0]
        raw[0, 1] = [math.nan, math.inf, -5.0, -2.0, math.nan, math.inf]
        # Path 1: same +28% jump on step 0, -25% drop on step 1
        raw[1, 0] = [last_close * 1.15, last_close * 1.30, last_close * 1.10, last_close * 1.28, 100.0, 200.0]
        raw[1, 1] = [last_close * 0.80, last_close * 0.70, last_close * 0.85, last_close * 0.75, -1.0, 0.0]
        return raw

    backend = FakeKronosBackend(trajectories_fn=_broken_and_extreme_trajectories)
    service = KronosService(backend=backend)
    res = service.forecast(
        bars,
        source="ashare",
        symbol="000001",
        timeframe="1d",
        settings=KronosSettings(lookback=20, pred_len=2, sample_count=2),
    )

    for bar in res.predicted_bars:
        assert math.isfinite(bar.open) and bar.open > 0
        assert math.isfinite(bar.high) and bar.high > 0
        assert math.isfinite(bar.low) and bar.low > 0
        assert math.isfinite(bar.close) and bar.close > 0
        assert math.isfinite(bar.volume) and bar.volume >= 0.0
        assert bar.high >= max(bar.open, bar.close)
        assert bar.low <= min(bar.open, bar.close)

    # Step 1 close must preserve the raw +28% jump (> +10% A-share main-board limit!)
    assert res.predicted_bars[0].close == pytest.approx(last_close * 1.28)
    assert res.predicted_bars[0].high == pytest.approx(last_close * 1.30)
    assert res.predicted_bars[0].low == pytest.approx(last_close * 1.10)


def test_probabilistic_aggregation_computes_exact_quantiles_returns_and_bias() -> None:
    # Construct 12 bars with exact K1.close = 100.0 for clean hand-verified math
    dt = datetime(2026, 3, 2, 0, 0, tzinfo=CN_TZ)
    bars: list[KlineBar] = []
    for i in range(12):
        ts = float(int((dt + timedelta(days=i)).timestamp() * 1000))
        bars.append(
            KlineBar(
                seq=12 - i,
                ts_open=ts,
                open=100.0,
                high=101.0,
                low=99.0,
                close=100.0,
                volume=1000.0,
                amount=100_000.0,
                closed=True,
            )
        )
    bars.reverse()

    # 10 explicit trajectories over 2 steps:
    # Step 0 (T+1) closes: 6 bullish (>100), 3 bearish (<100), 1 neutral (==100)
    t1_closes = [101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 99.0, 98.0, 97.0, 100.0]
    # Step 1 (terminal T+2) closes: 7 bullish (>100), 3 bearish (<100)
    # Sorted terminal closes: [92, 95, 98, 102, 104, 106, 108, 110, 112, 115]
    # Mean = 1042 / 10 = 104.2 -> mean_return_pct = +4.2%
    # Median = (104 + 106) / 2 = 105.0 -> expected_return_pct = +5.0%
    # P10 (linear interp at idx 0.9): 92 + 0.9*(95-92) = 94.7 -> p10_return_pct = -5.3%
    # P90 (linear interp at idx 8.1): 112 + 0.1*(115-112) = 112.3 -> p90_return_pct = +12.3%
    # Dispersion = 12.3 - (-5.3) = 17.6%
    t2_closes = [115.0, 112.0, 110.0, 108.0, 106.0, 104.0, 102.0, 98.0, 95.0, 92.0]

    def _bullish_paths(req: KronosBackendPredictRequest, _ct) -> np.ndarray:
        raw = np.zeros((10, 2, 6), dtype=np.float64)
        for s in range(10):
            c1, c2 = t1_closes[s], t2_closes[s]
            raw[s, 0] = [100.0, max(100.0, c1) + 1.0, min(100.0, c1) - 1.0, c1, 500.0, 50_000.0]
            raw[s, 1] = [c1, max(c1, c2) + 2.0, min(c1, c2) - 2.0, c2, 600.0, 60_000.0]
        return raw

    service = KronosService(backend=FakeKronosBackend(trajectories_fn=_bullish_paths))
    res = service.forecast(
        bars,
        source="ashare",
        symbol="000001",
        timeframe="1d",
        settings=KronosSettings(lookback=12, pred_len=2, sample_count=10),
    )

    assert len(res.predicted_bars) == 2
    assert len(res.quantiles) == 2
    assert res.quantiles[1].p10 == pytest.approx(94.7)
    assert res.quantiles[1].p50 == pytest.approx(105.0)
    assert res.quantiles[1].p90 == pytest.approx(112.3)

    s = res.summary
    assert s.bullish_probability_pct == pytest.approx(70.0)
    assert s.expected_return_pct == pytest.approx(5.0)
    assert s.mean_return_pct == pytest.approx(4.2)
    assert s.p10_return_pct == pytest.approx(-5.3)
    assert s.p90_return_pct == pytest.approx(12.3)
    assert s.dispersion_pct == pytest.approx(17.6)
    assert s.next_bar_bullish_pct == pytest.approx(60.0)
    assert s.next_bar_bearish_pct == pytest.approx(30.0)
    assert s.next_bar_neutral_pct == pytest.approx(10.0)
    assert s.predicted_high_p90 >= res.quantiles[1].p90
    assert s.predicted_low_p10 <= res.quantiles[1].p10
    assert s.bias == "bullish"

    # Also verify bearish and neutral bias regimes
    def _bearish_paths(req: KronosBackendPredictRequest, _ct) -> np.ndarray:
        raw = np.zeros((4, 1, 6), dtype=np.float64)
        for idx, c in enumerate([90.0, 92.0, 95.0, 101.0]):
            raw[idx, 0] = [100.0, max(100.0, c), min(100.0, c), c, 10.0, 1000.0]
        return raw

    bear_svc = KronosService(backend=FakeKronosBackend(trajectories_fn=_bearish_paths))
    bear_res = bear_svc.forecast(
        bars,
        source="ashare",
        symbol="000001",
        timeframe="1d",
        settings=KronosSettings(lookback=12, pred_len=1, sample_count=4),
    )
    assert bear_res.summary.bullish_probability_pct == pytest.approx(25.0)
    assert bear_res.summary.bias == "bearish"

    def _neutral_paths(req: KronosBackendPredictRequest, _ct) -> np.ndarray:
        raw = np.zeros((4, 1, 6), dtype=np.float64)
        for idx, c in enumerate([95.0, 98.0, 102.0, 105.0]):
            raw[idx, 0] = [100.0, max(100.0, c), min(100.0, c), c, 10.0, 1000.0]
        return raw

    neut_svc = KronosService(backend=FakeKronosBackend(trajectories_fn=_neutral_paths))
    neut_res = neut_svc.forecast(
        bars,
        source="ashare",
        symbol="000001",
        timeframe="1d",
        settings=KronosSettings(lookback=12, pred_len=1, sample_count=4),
    )
    assert neut_res.summary.bullish_probability_pct == pytest.approx(50.0)
    assert neut_res.summary.bias == "neutral"


def test_lru_cache_exact_hit_force_refresh_eviction_and_analysis_reuse_key() -> None:
    backend = FakeKronosBackend()
    service = KronosService(backend=backend, cache_max_size=2)
    bars_a = _make_daily_bars(20)
    bars_b = _make_daily_bars(20, start_dt=datetime(2026, 2, 2, 0, 0, tzinfo=CN_TZ))
    bars_c = _make_daily_bars(20, start_dt=datetime(2026, 3, 2, 0, 0, tzinfo=CN_TZ))
    cfg = KronosSettings(model_size="small", lookback=20, pred_len=5, sample_count=6)

    # 1. Exact hit avoids duplicate backend execution
    r1 = service.forecast(bars_a, source="ashare", symbol="000001", timeframe="1d", settings=cfg)
    r2 = service.forecast(bars_a, source="ashare", symbol="000001", timeframe="1d", settings=cfg)
    assert r2 == r1
    assert len(backend.predict_calls) == 1

    # 2. force_refresh bypasses cache and invokes backend again
    service.forecast(
        bars_a,
        source="ashare",
        symbol="000001",
        timeframe="1d",
        settings=cfg,
        force_refresh=True,
    )
    assert len(backend.predict_calls) == 2

    # 3. Analysis reuse helper matches on (source, symbol, exchange, timeframe, k1_ts_open_ms, model_size, pred_len)
    #    even when caller cares nothing about sample_count / lookback / temperature / top_p
    reused = service.find_cached_forecast(
        source="ASHARE",
        symbol="000001",
        exchange="",
        timeframe="1d",
        k1_ts_open_ms=int(bars_a[0].ts_open),
        model_size="small",
        pred_len=5,
    )
    assert reused is not None
    assert reused.k1_ts_open_ms == int(bars_a[0].ts_open)

    # Different pred_len or model_size misses reuse lookup
    assert (
        service.find_cached_forecast(
            source="ashare",
            symbol="000001",
            timeframe="1d",
            k1_ts_open_ms=int(bars_a[0].ts_open),
            model_size="small",
            pred_len=10,
        )
        is None
    )

    # 4. Bounded LRU eviction: cache_max_size=2; insert B, touch A, insert C -> B evicted, A & C kept
    service.forecast(bars_b, source="ashare", symbol="600519", timeframe="1d", settings=cfg)
    assert service.cache_size == 2
    # Touch A so B becomes least-recently-used
    service.forecast(bars_a, source="ashare", symbol="000001", timeframe="1d", settings=cfg)
    assert len(backend.predict_calls) == 3  # B was 3rd call, A hit cache

    service.forecast(bars_c, source="ashare", symbol="300750", timeframe="1d", settings=cfg)
    assert service.cache_size == 2
    assert (
        service.find_cached_forecast(
            source="ashare",
            symbol="000001",
            timeframe="1d",
            k1_ts_open_ms=int(bars_a[0].ts_open),
            model_size="small",
            pred_len=5,
        )
        is not None
    )
    assert (
        service.find_cached_forecast(
            source="ashare",
            symbol="600519",
            timeframe="1d",
            k1_ts_open_ms=int(bars_b[0].ts_open),
            model_size="small",
            pred_len=5,
        )
        is None
    )


def test_forecast_and_preload_respect_cancel_token() -> None:
    backend = FakeKronosBackend()
    service = KronosService(backend=backend)
    bars = _make_daily_bars(20)
    cfg = KronosSettings(lookback=20, pred_len=5, sample_count=4)

    token = CancelToken()
    token.set()

    with pytest.raises(KronosCancelledError):
        service.forecast(
            bars,
            source="ashare",
            symbol="000001",
            timeframe="1d",
            settings=cfg,
            cancel_token=token,
        )
    assert len(backend.predict_calls) == 0
    assert service.cache_size == 0

    with pytest.raises(KronosCancelledError):
        service.preload(cfg, cancel_token=token)


def test_soft_reference_prompt_summary_and_deterministic_alignment() -> None:
    backend = FakeKronosBackend()
    service = KronosService(backend=backend)
    bars = _make_daily_bars(20)
    result = service.forecast(
        bars,
        source="ashare",
        symbol="000001",
        timeframe="1d",
        settings=KronosSettings(model_size="small", lookback=20, pred_len=20, sample_count=10),
    )

    prompt_text = format_kronos_prompt_summary(result)
    assert "Kronos" in prompt_text
    assert "20" in prompt_text
    assert "P10" in prompt_text and "P90" in prompt_text
    assert "T+1" in prompt_text
    assert "Stage 1" in prompt_text or "阶段一" in prompt_text
    # Concise (~100 tokens, must stay compact)
    assert len(prompt_text) <= 450

    aligned_long = compute_kronos_alignment("做多", "bullish")
    assert aligned_long.status == "aligned"
    assert aligned_long.pa_direction == "bullish"
    assert aligned_long.kronos_bias == "bullish"

    divergent_long = compute_kronos_alignment("做多", "bearish")
    assert divergent_long.status == "divergent"

    aligned_short = compute_kronos_alignment("做空", "bearish")
    assert aligned_short.status == "aligned"

    neutral_no_order = compute_kronos_alignment("不下单", "bullish")
    assert neutral_no_order.status == "neutral"

    neutral_kronos = compute_kronos_alignment("做多", "neutral")
    assert neutral_kronos.status == "neutral"



