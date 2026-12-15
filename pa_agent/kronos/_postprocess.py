"""OHLC geometric hygiene and Monte Carlo probabilistic aggregation for Kronos outputs."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from pa_agent.kronos._types import (
    KronosBias,
    KronosPredictedBar,
    KronosQuantilePoint,
    KronosSummaryMetrics,
    KronosValidationError,
)


def _sanitize_trajectories(
    raw_trajectories: np.ndarray,
    *,
    expected_steps: int,
    last_close: float,
) -> np.ndarray:
    """Enforce finite positive OHLC geometric validity and non-negative volume without price-limit clamping."""
    arr = np.asarray(raw_trajectories, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] < 4:
        raise KronosValidationError(
            f"Kronos 推理输出张量维度非法: {arr.shape} (期望 (sample_count, pred_len, >=4))。"
        )
    sample_count, pred_len, cols = arr.shape
    if sample_count < 1 or pred_len != expected_steps:
        raise KronosValidationError(
            f"Kronos 推理输出步数不匹配: 得到 ({sample_count}, {pred_len}), 期望 pred_len={expected_steps}。"
        )

    out = np.zeros((sample_count, pred_len, 6), dtype=np.float64)
    copy_cols = min(cols, 6)
    out[:, :, :copy_cols] = arr[:, :, :copy_cols]

    min_price = max(1e-8, abs(float(last_close)) * 1e-6)

    for s in range(sample_count):
        prev_close = max(min_price, float(last_close))
        for t in range(pred_len):
            o = float(out[s, t, 0])
            h = float(out[s, t, 1])
            lo = float(out[s, t, 2])
            c = float(out[s, t, 3])
            v = float(out[s, t, 4])
            a = float(out[s, t, 5])

            if not math.isfinite(o) or o <= 0.0:
                o = prev_close
            if not math.isfinite(c) or c <= 0.0:
                c = o
            if not math.isfinite(h) or h <= 0.0:
                h = max(o, c)
            if not math.isfinite(lo) or lo <= 0.0:
                lo = min(o, c)

            o = max(min_price, o)
            c = max(min_price, c)
            h = max(min_price, h)
            lo = max(min_price, lo)

            high = max(o, h, lo, c)
            low = min(o, h, lo, c)
            vol = v if (math.isfinite(v) and v >= 0.0) else 0.0
            amt = a if (math.isfinite(a) and a >= 0.0) else 0.0

            out[s, t, 0] = o
            out[s, t, 1] = high
            out[s, t, 2] = low
            out[s, t, 3] = c
            out[s, t, 4] = vol
            out[s, t, 5] = amt
            prev_close = c

    return out


def aggregate_trajectories(
    raw_trajectories: np.ndarray,
    *,
    future_timestamps_ms: Sequence[int],
    last_close: float,
) -> tuple[list[KronosPredictedBar], list[KronosQuantilePoint], KronosSummaryMetrics]:
    """Sanitize raw Monte Carlo paths and aggregate predicted candles, quantiles, and summary metrics."""
    if not math.isfinite(last_close) or last_close <= 0.0:
        raise KronosValidationError(f"基准收盘价 last_close 非法: {last_close!r}")

    pred_len = len(future_timestamps_ms)
    clean = _sanitize_trajectories(
        raw_trajectories,
        expected_steps=pred_len,
        last_close=last_close,
    )
    sample_count = clean.shape[0]

    predicted_bars: list[KronosPredictedBar] = []
    quantiles: list[KronosQuantilePoint] = []

    for t in range(pred_len):
        ts_ms = int(future_timestamps_ms[t])
        time_sec = ts_ms // 1000
        step_num = t + 1

        med_open = float(np.median(clean[:, t, 0]))
        med_high = float(np.median(clean[:, t, 1]))
        med_low = float(np.median(clean[:, t, 2]))
        med_close = float(np.median(clean[:, t, 3]))
        med_vol = max(0.0, float(np.median(clean[:, t, 4])))

        rep_high = max(med_open, med_high, med_low, med_close)
        rep_low = min(med_open, med_high, med_low, med_close)

        predicted_bars.append(
            KronosPredictedBar(
                step=step_num,
                time=time_sec,
                ts_open_ms=ts_ms,
                open=med_open,
                high=rep_high,
                low=rep_low,
                close=med_close,
                volume=med_vol,
            )
        )

        p10, p50, p90 = np.percentile(clean[:, t, 3], [10, 50, 90])
        quantiles.append(
            KronosQuantilePoint(
                step=step_num,
                time=time_sec,
                ts_open_ms=ts_ms,
                p10=float(p10),
                p50=float(p50),
                p90=float(p90),
            )
        )

    terminal_closes = clean[:, -1, 3]
    terminal_returns_pct = (terminal_closes - last_close) / last_close * 100.0

    bullish_prob = round(float(np.mean(terminal_closes > last_close) * 100.0), 4)
    expected_ret = round(float(np.percentile(terminal_returns_pct, 50)), 4)
    mean_ret = round(float(np.mean(terminal_returns_pct)), 4)
    p10_ret = round(float(np.percentile(terminal_returns_pct, 10)), 4)
    p90_ret = round(float(np.percentile(terminal_returns_pct, 90)), 4)

    path_max_highs = np.max(clean[:, :, 1], axis=1)
    path_min_lows = np.min(clean[:, :, 2], axis=1)
    predicted_high_p90 = float(np.percentile(path_max_highs, 90))
    predicted_low_p10 = float(np.percentile(path_min_lows, 10))

    t1_closes = clean[:, 0, 3]
    eps = max(abs(last_close) * 1e-9, 1e-12)
    t1_bull = int(np.sum(t1_closes > last_close + eps))
    t1_bear = int(np.sum(t1_closes < last_close - eps))
    t1_bull_pct = round(t1_bull / sample_count * 100.0, 4)
    t1_bear_pct = round(t1_bear / sample_count * 100.0, 4)
    t1_neutral_pct = max(0.0, round(100.0 - t1_bull_pct - t1_bear_pct, 4))

    dispersion_pct = max(0.0, round(p90_ret - p10_ret, 4))

    bias: KronosBias
    if bullish_prob >= 60.0 and expected_ret > 0.0:
        bias = "bullish"
    elif bullish_prob <= 40.0 and expected_ret < 0.0:
        bias = "bearish"
    else:
        bias = "neutral"

    summary = KronosSummaryMetrics(
        bullish_probability_pct=bullish_prob,
        expected_return_pct=expected_ret,
        mean_return_pct=mean_ret,
        p10_return_pct=p10_ret,
        p90_return_pct=p90_ret,
        predicted_high_p90=predicted_high_p90,
        predicted_low_p10=predicted_low_p10,
        next_bar_bullish_pct=t1_bull_pct,
        next_bar_bearish_pct=t1_bear_pct,
        next_bar_neutral_pct=t1_neutral_pct,
        dispersion_pct=dispersion_pct,
        bias=bias,
    )
    return predicted_bars, quantiles, summary
