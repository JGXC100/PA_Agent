"""Built-in Qt-free TradingView WebSocket client (tvDatafeed fallback).

Replaces the removed third-party ``tvdatafeed`` GitHub repository by speaking
TradingView's length-prefixed socket.io WebSocket framing directly over
``websockets.sync.client``. Implements the minimal ``TvDatafeed`` /
``Interval`` contract consumed by ``TradingViewSource`` and
``check_tradingview_connectivity``.
"""
from __future__ import annotations

import json
import logging
import random
import re
import string
from collections.abc import Callable
from enum import Enum, StrEnum
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

_TV_WS_URI = "wss://data.tradingview.com/socket.io/websocket"
_TV_WS_ORIGIN = "https://data.tradingview.com"
_TV_SIGNIN_URL = "https://www.tradingview.com/accounts/signin/"
_DEFAULT_AUTH_TOKEN = "unauthorized_user_token"
_DEFAULT_WS_TIMEOUT_S = 10.0
_MAX_WS_MESSAGE_BYTES = 16 * 1024 * 1024
_MAX_RECV_ITERATIONS = 128

_FRAME_HEADER_RE = re.compile(r"~m~(\d+)~m~")


class NativeTvInterval(StrEnum):
    """TradingView chart resolution codes matching tvDatafeed's Interval enum."""

    in_1_minute = "1"
    in_3_minute = "3"
    in_5_minute = "5"
    in_15_minute = "15"
    in_30_minute = "30"
    in_45_minute = "45"
    in_1_hour = "60"
    in_2_hour = "120"
    in_3_hour = "180"
    in_4_hour = "240"
    in_daily = "1D"
    in_weekly = "1W"
    in_monthly = "1M"


def encode_tv_message(payload: str) -> str:
    """Wrap a raw TradingView wire payload in ``~m~<len>~m~`` framing."""
    return f"~m~{len(payload)}~m~{payload}"


def encode_tv_packet(func: str, params: list[Any]) -> str:
    """Serialize a TradingView RPC command into a framed WebSocket message."""
    body = json.dumps({"m": func, "p": params}, separators=(",", ":"))
    return encode_tv_message(body)


def iter_tv_frames(raw: str) -> list[str]:
    """Decode one or more ``~m~<len>~m~<payload>`` frames from *raw*."""
    if not raw:
        return []

    frames: list[str] = []
    idx = 0
    total = len(raw)
    while idx < total:
        match = _FRAME_HEADER_RE.match(raw, idx)
        if not match:
            # Fallback for non-standard framing fragments
            return [part for part in _FRAME_HEADER_RE.split(raw) if part and not part.isdigit()]
        length = int(match.group(1))
        start = match.end()
        end = start + length
        if end > total:
            frames.append(raw[start:])
            break
        frames.append(raw[start:end])
        idx = end
    return frames


def _generate_session_id(prefix: str) -> str:
    suffix = "".join(random.choices(string.ascii_lowercase, k=12))
    return f"{prefix}_{suffix}"


def _format_tv_symbol(symbol: str, exchange: str, fut_contract: int | None = None) -> str:
    sym = (symbol or "").strip()
    ex = (exchange or "").strip().upper()
    if ":" in sym:
        formatted = sym
    elif ex:
        formatted = f"{ex}:{sym}"
    else:
        formatted = sym
    if fut_contract is not None:
        formatted = f"{formatted}{int(fut_contract)}!"
    return formatted


def _interval_to_resolution(interval: object) -> str:
    if isinstance(interval, Enum):
        return str(interval.value)
    val = getattr(interval, "value", None)
    if val is not None:
        return str(val)
    return str(interval or "1D")


def _extract_bars_from_timescale_update(payload: dict[str, Any]) -> list[list[float]] | None:
    params = payload.get("p")
    if not isinstance(params, list) or len(params) < 2:
        return None
    body = params[1]
    if not isinstance(body, dict):
        return None
    series_obj = body.get("s1")
    if not isinstance(series_obj, dict):
        for candidate in body.values():
            if isinstance(candidate, dict) and isinstance(candidate.get("s"), list):
                series_obj = candidate
                break
    if not isinstance(series_obj, dict):
        return None
    raw_items = series_obj.get("s")
    if not isinstance(raw_items, list) or not raw_items:
        return None
    rows: list[list[float]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        vals = item.get("v")
        if not isinstance(vals, list) or len(vals) < 5:
            continue
        try:
            ts = float(vals[0])
            o = float(vals[1])
            h = float(vals[2])
            lo = float(vals[3])
            c = float(vals[4])
            vol = float(vals[5]) if len(vals) > 5 and vals[5] is not None else 0.0
        except (TypeError, ValueError):
            continue
        rows.append([ts, o, h, lo, c, vol])
    return rows or None


def _bars_to_dataframe(rows: list[list[float]], *, symbol_label: str) -> pd.DataFrame:
    timestamps = pd.to_datetime([row[0] for row in rows], unit="s", utc=True).tz_localize(None)
    df = pd.DataFrame(
        {
            "symbol": symbol_label,
            "open": [row[1] for row in rows],
            "high": [row[2] for row in rows],
            "low": [row[3] for row in rows],
            "close": [row[4] for row in rows],
            "volume": [row[5] for row in rows],
        },
        index=timestamps,
    )
    df.index.name = "datetime"
    return df


def _default_ws_connect(uri: str, **kwargs: Any) -> Any:
    from websockets.sync.client import connect

    return connect(uri, **kwargs)


class NativeTvDatafeed:
    """Drop-in minimal ``TvDatafeed`` replacement over TradingView WebSocket."""

    def __init__(
        self,
        username: str | None = None,
        password: str | None = None,
        *,
        ws_timeout: float = _DEFAULT_WS_TIMEOUT_S,
        ws_connect: Callable[..., Any] | None = None,
    ) -> None:
        self._ws_connect = ws_connect or _default_ws_connect
        self._TvDatafeed__ws_timeout: float = float(ws_timeout)
        self.ws: Any = None
        self.token: str = self._authenticate(username, password)

    def _authenticate(self, username: str | None, password: str | None) -> str:
        if not username or not password:
            return _DEFAULT_AUTH_TOKEN
        try:
            import httpx

            resp = httpx.post(
                _TV_SIGNIN_URL,
                data={"username": username, "password": password, "remember": "on"},
                headers={"Referer": "https://www.tradingview.com"},
                timeout=self._current_timeout(),
            )
            resp.raise_for_status()
            data = resp.json()
            user = data.get("user") if isinstance(data, dict) else None
            token = user.get("auth_token") if isinstance(user, dict) else None
            if isinstance(token, str) and token.strip():
                return token.strip()
        except Exception as exc:
            logger.warning("TradingView sign-in failed, falling back to anonymous token: %s", exc)
        return _DEFAULT_AUTH_TOKEN

    def _current_timeout(self) -> float:
        raw = getattr(self, "_TvDatafeed__ws_timeout", _DEFAULT_WS_TIMEOUT_S)
        try:
            val = float(raw)
            return val if val > 0 else _DEFAULT_WS_TIMEOUT_S
        except (TypeError, ValueError):
            return _DEFAULT_WS_TIMEOUT_S

    def get_hist(
        self,
        symbol: str,
        exchange: str = "NSE",
        interval: object = NativeTvInterval.in_daily,
        n_bars: int = 10,
        fut_contract: int | None = None,
        extended_session: bool = False,
    ) -> pd.DataFrame | None:
        """Fetch *n_bars* historical OHLCV bars from TradingView WebSocket."""
        symbol_label = _format_tv_symbol(symbol, exchange, fut_contract=fut_contract)
        resolution = _interval_to_resolution(interval)
        count = max(1, int(n_bars))
        timeout_s = self._current_timeout()
        chart_session = _generate_session_id("cs")

        resolve_spec = json.dumps(
            {
                "symbol": symbol_label,
                "adjustment": "splits",
                "session": "extended" if extended_session else "regular",
            },
            separators=(",", ":"),
        )

        rows: list[list[float]] | None = None
        try:
            with self._ws_connect(
                _TV_WS_URI,
                additional_headers={"Origin": _TV_WS_ORIGIN},
                open_timeout=timeout_s,
                close_timeout=min(timeout_s, 5.0),
                max_size=_MAX_WS_MESSAGE_BYTES,
            ) as ws:
                self.ws = ws
                ws.send(encode_tv_packet("set_auth_token", [self.token]))
                ws.send(encode_tv_packet("chart_create_session", [chart_session, ""]))
                ws.send(encode_tv_packet("resolve_symbol", [chart_session, "symbol_1", f"={resolve_spec}"]))
                ws.send(
                    encode_tv_packet(
                        "create_series",
                        [chart_session, "s1", "s1", "symbol_1", resolution, count],
                    )
                )

                for _ in range(_MAX_RECV_ITERATIONS):
                    raw_msg = ws.recv(timeout=timeout_s)
                    if not raw_msg:
                        break
                    text = raw_msg.decode("utf-8", errors="ignore") if isinstance(raw_msg, bytes) else str(raw_msg)
                    for frame in iter_tv_frames(text):
                        if frame.startswith("~h~"):
                            ws.send(encode_tv_message(frame))
                            continue
                        try:
                            payload = json.loads(frame)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(payload, dict):
                            continue
                        method = payload.get("m")
                        if method in ("symbol_error", "series_error", "critical_error"):
                            logger.debug("TradingView returned %s for %s: %s", method, symbol_label, payload.get("p"))
                            return None
                        if method == "timescale_update":
                            extracted = _extract_bars_from_timescale_update(payload)
                            if extracted:
                                rows = extracted
                                return _bars_to_dataframe(rows, symbol_label=symbol_label)
                        if method == "series_completed":
                            if rows:
                                return _bars_to_dataframe(rows, symbol_label=symbol_label)
                            return None
        except TimeoutError:
            if rows:
                return _bars_to_dataframe(rows, symbol_label=symbol_label)
            logger.debug("TradingView WebSocket timed out for %s (%s)", symbol_label, resolution)
            return None
        finally:
            self.ws = None

        if rows:
            return _bars_to_dataframe(rows, symbol_label=symbol_label)
        return None
