"""Shared JSON/float sanitization and KlineFrame-to-Web bar formatting helpers (Qt-free)."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, cast

from pa_agent.data.ashare_limits import limit_labels_for_frame
from pa_agent.data.base import KlineFrame
from pa_agent.web.schemas import LimitLabel, MarketKlineBar

VALID_LIMIT_LABELS: frozenset[str] = frozenset({"", "涨停", "一字涨停", "跌停", "一字跌停"})


def clean_float(value: Any) -> float | None:
    """Convert *value* to a finite ``float``, returning ``None`` for blanks/NaN/Inf/bool."""
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def sanitize_json_value(value: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with ``None`` for strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(v) for v in value]
    return value


def frame_to_market_kline_bars(
    frame: KlineFrame,
    *,
    include_limit_labels: bool = False,
    stock_name: str = "",
    raw_meta_by_ts: Mapping[int, tuple[float, float | None]] | None = None,
) -> list[MarketKlineBar]:
    """Convert a newest-first :class:`KlineFrame` into strictly ascending ``MarketKlineBar`` rows."""
    n_bars = len(frame.bars)
    if n_bars == 0:
        return []

    if include_limit_labels:
        limit_labels = limit_labels_for_frame(
            frame.bars,
            frame.symbol,
            stock_name=stock_name,
        )
    else:
        limit_labels = [""] * n_bars

    asc_rows: list[MarketKlineBar] = []
    seen_times: set[int] = set()
    prev_close: float | None = None

    for idx in range(n_bars - 1, -1, -1):
        bar = frame.bars[idx]
        ts_ms = int(bar.ts_open)
        ts_sec = ts_ms // 1000
        if ts_sec in seen_times:
            continue
        seen_times.add(ts_sec)

        if raw_meta_by_ts is not None:
            amount, raw_pct = raw_meta_by_ts.get(
                ts_ms,
                (float(getattr(bar, "amount", 0.0) or 0.0), getattr(bar, "pct_chg", None)),
            )
        else:
            amount = float(getattr(bar, "amount", 0.0) or 0.0)
            raw_pct = getattr(bar, "pct_chg", None)

        pct_chg = clean_float(raw_pct)
        if pct_chg is None and prev_close is not None and prev_close > 0.0:
            pct_chg = round((bar.close - prev_close) / prev_close * 100.0, 4)
        prev_close = bar.close

        raw_label = limit_labels[idx] if idx < len(limit_labels) else ""
        safe_label: LimitLabel = (
            cast(LimitLabel, raw_label) if raw_label in VALID_LIMIT_LABELS else ""
        )

        ema20_val = (
            clean_float(frame.indicators.ema20[idx])
            if idx < len(frame.indicators.ema20)
            else None
        )
        atr14_val = (
            clean_float(frame.indicators.atr14[idx])
            if idx < len(frame.indicators.atr14)
            else None
        )

        asc_rows.append(
            MarketKlineBar(
                seq=bar.seq,
                time=ts_sec,
                ts_open_ms=ts_ms,
                open=bar.open,
                high=bar.high,
                low=bar.low,
                close=bar.close,
                volume=bar.volume,
                amount=amount,
                pct_chg=pct_chg,
                ema20=ema20_val,
                atr14=atr14_val,
                limit_label=safe_label,
            )
        )

    return asc_rows
