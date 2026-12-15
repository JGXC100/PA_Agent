"""Market-aware future K-line timestamp projection and Kronos temporal features."""
from __future__ import annotations

import calendar
import re
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

import numpy as np

from pa_agent.data.market_defaults import (
    TV_ASHARE_EXCHANGES,
    TV_CRYPTO_EXCHANGES,
    is_likely_crypto_symbol,
)
from pa_agent.kronos._types import KronosValidationError, MarketCalendar

CN_TZ = ZoneInfo("Asia/Shanghai")
UTC_TZ = UTC

_ASHARE_SOURCES: frozenset[str] = frozenset({"ashare", "akshare", "tushare"})
_ASHARE_TV_EXCHANGES: frozenset[str] = TV_ASHARE_EXCHANGES | frozenset(
    {"SH", "SZ", "SHSE", "XSHE", "SHANGHAI", "SHENZHEN"}
)
_CRYPTO_EXCHANGES: frozenset[str] = frozenset(TV_CRYPTO_EXCHANGES) | frozenset({"KRAKEN"})

_MONTH_RE = re.compile(r"^(\d+)M$")
_LOWER_TF_RE = re.compile(r"^(\d+)([mhdw])$")

_TimeframeUnit = Literal["m", "h", "d", "w", "M"]

# CN cash session boundaries in minutes since midnight (Asia/Shanghai)
_CN_AM_START = 9 * 60 + 30    # 09:30 -> 570
_CN_AM_END = 11 * 60 + 30     # 11:30 -> 690
_CN_PM_START = 13 * 60        # 13:00 -> 780
_CN_PM_END = 15 * 60          # 15:00 -> 900
_CN_AM_DURATION = _CN_AM_END - _CN_AM_START  # 120
_CN_DAY_TRADING_MINUTES = 240


def classify_market_calendar(
    source: str,
    symbol: str = "",
    exchange: str = "",
) -> MarketCalendar:
    """Resolve market trading calendar family: ``ashare``, ``crypto``, or ``external``."""
    src = (source or "").strip().lower()
    ex = (exchange or "").strip().upper()
    sym = (symbol or "").strip()

    if src in _ASHARE_SOURCES:
        return "ashare"
    if ex in _CRYPTO_EXCHANGES:
        return "crypto"
    if ex in _ASHARE_TV_EXCHANGES:
        return "ashare"
    if src == "tradingview" and ex in ("", "AUTO"):
        if is_likely_crypto_symbol(sym):
            return "crypto"
        if len(sym) == 6 and sym.isdigit():
            return "ashare"
    return "external"


def parse_timeframe(timeframe: str) -> tuple[int, _TimeframeUnit]:
    """Parse timeframe string into ``(count, unit)``, distinguishing ``1M`` from ``1m``."""
    raw = str(timeframe or "").strip()
    if not raw:
        raise KronosValidationError("K 线周期 (timeframe) 不能为空。")

    month_match = _MONTH_RE.match(raw)
    if month_match is not None:
        count = int(month_match.group(1))
        if count >= 1:
            return count, "M"

    upper = raw.upper()
    if upper in ("MN", "1MN", "MONTH", "MONTHLY"):
        return 1, "M"

    lower = raw.lower()
    if lower == "daily":
        return 1, "d"
    if lower == "weekly":
        return 1, "w"

    tf_match = _LOWER_TF_RE.match(lower)
    if tf_match is not None:
        count = int(tf_match.group(1))
        unit = tf_match.group(2)
        if count >= 1 and unit in ("m", "h", "d", "w"):
            return count, unit  # type: ignore[return-value]

    raise KronosValidationError(f"不支持的 K 线周期格式: {timeframe!r}")


def _next_weekday(dt: datetime) -> datetime:
    nxt = dt + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt


def _shift_off_weekend(dt: datetime) -> datetime:
    if dt.weekday() == 5:
        return dt + timedelta(days=2)
    if dt.weekday() == 6:
        return dt + timedelta(days=1)
    return dt


def _add_months(dt: datetime, months: int) -> datetime:
    zero_based = (dt.month - 1) + months
    year = dt.year + zero_based // 12
    month = (zero_based % 12) + 1
    max_day = calendar.monthrange(year, month)[1]
    return dt.replace(year=year, month=month, day=min(dt.day, max_day))


def _cn_day_at_minute(day_dt: datetime, minute_of_day: int) -> datetime:
    hour, minute = divmod(minute_of_day, 60)
    return day_dt.replace(hour=hour, minute=minute, second=0, microsecond=0)


def _cn_trading_offset_to_minute(offset: int, *, close_stamped: bool) -> int:
    if close_stamped:
        if offset <= _CN_AM_DURATION:
            return _CN_AM_START + offset
        return _CN_PM_START + (offset - _CN_AM_DURATION)
    if offset < _CN_AM_DURATION:
        return _CN_AM_START + offset
    return _CN_PM_START + (offset - _CN_AM_DURATION)


def _detect_ashare_close_stamped(
    anchor: datetime,
    history_timestamps_ms: Sequence[int] | None = None,
) -> bool:
    """Detect whether an A-share intraday series stamps bars by close time (11:30/15:00) vs open time (09:30/13:00)."""
    anchor_min = anchor.hour * 60 + anchor.minute
    if anchor_min in (_CN_AM_END, _CN_PM_END):
        return True
    if anchor_min in (_CN_AM_START, _CN_PM_START):
        return False

    if not history_timestamps_ms:
        return False

    hist_minutes = [
        dt.hour * 60 + dt.minute
        for ts_ms in history_timestamps_ms
        for dt in (datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=CN_TZ),)
    ]
    has_close_boundary = any(m in (_CN_AM_END, _CN_PM_END) for m in hist_minutes)
    has_open_boundary = any(m in (_CN_AM_START, _CN_PM_START) for m in hist_minutes)

    if has_close_boundary and not has_open_boundary:
        return True
    if has_open_boundary and not has_close_boundary:
        return False
    if has_close_boundary and has_open_boundary:
        for m in reversed(hist_minutes):
            if m in (_CN_AM_END, _CN_PM_END):
                return True
            if m in (_CN_AM_START, _CN_PM_START):
                return False
    return False


def _project_ashare_intraday(
    anchor: datetime,
    step_minutes: int,
    pred_len: int,
    *,
    history_timestamps_ms: Sequence[int] | None = None,
) -> list[datetime]:
    """Step strictly forward inside CN cash sessions (09:30-11:30 & 13:00-15:00 Mon-Fri)."""
    if step_minutes >= _CN_DAY_TRADING_MINUTES:
        days_per_step = max(1, round(step_minutes / _CN_DAY_TRADING_MINUTES))
        cur = anchor
        minute_of_day = cur.hour * 60 + cur.minute
        if not (_CN_AM_START <= minute_of_day <= _CN_AM_END or _CN_PM_START <= minute_of_day <= _CN_PM_END):
            cur = _cn_day_at_minute(cur, _CN_AM_START)
        out: list[datetime] = []
        for _ in range(pred_len):
            for _ in range(days_per_step):
                cur = _next_weekday(cur)
            out.append(cur)
        return out

    minute_of_day = anchor.hour * 60 + anchor.minute
    close_stamped = _detect_ashare_close_stamped(anchor, history_timestamps_ms)

    cur_day = anchor
    if anchor.weekday() >= 5:
        cur_day = _cn_day_at_minute(_shift_off_weekend(anchor), _CN_AM_START)
        cur_offset: int | None = None
    elif _CN_AM_START <= minute_of_day <= _CN_AM_END:
        cur_offset = minute_of_day - _CN_AM_START
        if not close_stamped and minute_of_day == _CN_AM_END:
            cur_offset = _CN_AM_DURATION
    elif _CN_PM_START <= minute_of_day <= _CN_PM_END:
        cur_offset = _CN_AM_DURATION + (minute_of_day - _CN_PM_START)
    elif minute_of_day < _CN_AM_START:
        cur_day = _cn_day_at_minute(anchor, _CN_AM_START)
        cur_offset = None
    elif _CN_AM_END < minute_of_day < _CN_PM_START:
        cur_day = _cn_day_at_minute(anchor, _CN_PM_START)
        cur_offset = _CN_AM_DURATION if close_stamped else (_CN_AM_DURATION - step_minutes)
    else:
        cur_day = _cn_day_at_minute(_next_weekday(anchor), _CN_AM_START)
        cur_offset = None

    results: list[datetime] = []
    for _ in range(pred_len):
        if cur_offset is None:
            next_offset = step_minutes if close_stamped else 0
            cur_offset = next_offset
            candidate = _cn_day_at_minute(
                cur_day,
                _cn_trading_offset_to_minute(cur_offset, close_stamped=close_stamped),
            )
            if candidate <= anchor:
                cur_offset += step_minutes
        else:
            cur_offset += step_minutes

        limit = _CN_DAY_TRADING_MINUTES if close_stamped else (_CN_DAY_TRADING_MINUTES - 1)
        while cur_offset > limit:
            cur_offset -= _CN_DAY_TRADING_MINUTES
            cur_day = _next_weekday(cur_day)

        ts_dt = _cn_day_at_minute(
            cur_day,
            _cn_trading_offset_to_minute(cur_offset, close_stamped=close_stamped),
        )
        results.append(ts_dt)

    return results


def project_future_timestamps(
    k1_ts_open_ms: int,
    pred_len: int,
    *,
    source: str,
    timeframe: str,
    symbol: str = "",
    exchange: str = "",
    history_timestamps_ms: Sequence[int] | None = None,
) -> list[int]:
    """Project *pred_len* strictly ascending future bar open timestamps (UTC epoch ms)."""
    if pred_len < 1:
        raise KronosValidationError("预测步数 pred_len 必须 >= 1。")

    cal = classify_market_calendar(source, symbol=symbol, exchange=exchange)
    count, unit = parse_timeframe(timeframe)
    tz = CN_TZ if cal == "ashare" else UTC_TZ
    anchor = datetime.fromtimestamp(int(k1_ts_open_ms) / 1000.0, tz=tz)

    projected: list[datetime] = []
    if unit == "M":
        for step_idx in range(1, pred_len + 1):
            cur = _add_months(anchor, count * step_idx)
            step_dt = _shift_off_weekend(cur) if cal != "crypto" else cur
            if projected and step_dt <= projected[-1]:
                step_dt = _next_weekday(projected[-1]) if cal != "crypto" else projected[-1] + timedelta(days=1)
            projected.append(step_dt)
    elif unit == "w":
        cur = anchor
        for _ in range(pred_len):
            cur = cur + timedelta(days=7 * count)
            step_dt = _shift_off_weekend(cur) if cal != "crypto" else cur
            projected.append(step_dt)
    elif unit == "d":
        cur = anchor
        for _ in range(pred_len):
            if cal == "crypto":
                cur = cur + timedelta(days=count)
            else:
                for _ in range(count):
                    cur = _next_weekday(cur)
            projected.append(cur)
    else:
        step_minutes = count if unit == "m" else count * 60
        if cal == "crypto":
            cur = anchor
            delta = timedelta(minutes=step_minutes)
            for _ in range(pred_len):
                cur = cur + delta
                projected.append(cur)
        elif cal == "ashare":
            projected = _project_ashare_intraday(
                anchor,
                step_minutes,
                pred_len,
                history_timestamps_ms=history_timestamps_ms,
            )
        else:
            cur = anchor
            delta = timedelta(minutes=step_minutes)
            for _ in range(pred_len):
                cur = cur + delta
                cur = _shift_off_weekend(cur)
                projected.append(cur)

    return [int(dt.timestamp() * 1000) for dt in projected]


def build_time_stamps(
    timestamps_ms: Sequence[int],
    *,
    calendar_kind: MarketCalendar,
) -> np.ndarray:
    """Encode epoch-ms timestamps into Kronos's 5-col float32 matrix ``[min, hour, weekday, day, month]``."""
    tz = CN_TZ if calendar_kind == "ashare" else UTC_TZ
    out = np.empty((len(timestamps_ms), 5), dtype=np.float32)
    for idx, ts_ms in enumerate(timestamps_ms):
        dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=tz)
        out[idx, 0] = float(dt.minute)
        out[idx, 1] = float(dt.hour)
        out[idx, 2] = float(dt.weekday())
        out[idx, 3] = float(dt.day)
        out[idx, 4] = float(dt.month)
    return out
