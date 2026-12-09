"""Low-level HTTP client for East Money (东方财富) public quote APIs.

Directly calls the same JSON endpoints used by quote.eastmoney.com
(``push2his.eastmoney.com/api/qt/stock/kline/get`` etc.).
Uses ``curl_cffi`` when available to pass TLS fingerprint checks.
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from typing import Any, Callable

from pa_agent.data.ashare_fallback import (
    fallback_daily,
    fallback_minute,
    fallback_order_book,
    fallback_spot_quote,
)
from pa_agent.data.eastmoney_quote import (
    StockOrderBook,
    TEN_DEPTH_FIELDS,
    parse_order_book_payload,
)

logger = logging.getLogger(__name__)

# CDN mirrors — ``push2delay`` is reachable when ``push2`` / ``push2his`` reset TLS.
# K-line: connect to delay mirror but send ``Host: push2his.eastmoney.com``.
_DELAY_MIRROR_HOST = "push2delay.eastmoney.com"
_HIS_LOGICAL_HOST = "push2his.eastmoney.com"
_KLINE_HOSTS: tuple[str, ...] = (
    _DELAY_MIRROR_HOST,
    "push2his.eastmoney.com",
    "33.push2his.eastmoney.com",
    "63.push2his.eastmoney.com",
    "7.push2his.eastmoney.com",
    "38.push2his.eastmoney.com",
    "48.push2his.eastmoney.com",
)
_QUOTE_HOSTS: tuple[str, ...] = (
    _DELAY_MIRROR_HOST,
    "push2.eastmoney.com",
    "82.push2.eastmoney.com",
    "91.push2.eastmoney.com",
    "38.push2.eastmoney.com",
    "48.push2.eastmoney.com",
    "62.push2.eastmoney.com",
    "63.push2.eastmoney.com",
    "7.push2.eastmoney.com",
    "33.push2.eastmoney.com",
)
# Web front-end token (quote.eastmoney.com gridlist / kline pages)
_UT = "fa5fd1943c7b386f172d6893dbfba10b"
_WBP2U = "|0|0|0|web"
_REFERER_CLIST = "https://quote.eastmoney.com/center/gridlist.html"
_REFERER_KLINE = "https://quote.eastmoney.com/"

_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Accept-Encoding": "gzip, deflate, br",
}

_THROTTLE_NORMAL_S = 0.45
_last_fetch_mono: float = 0.0
_host_rr_lock = threading.Lock()
_request_slots = threading.Semaphore(1)
_host_rr: dict[str, int] = {"kline": 0, "quote": 0}

try:
    from curl_cffi import requests as _http

    _IMPERSONATE_OPTIONS: tuple[str | None, ...] = (
        "chrome120",
        "chrome116",
        "chrome131",
        "edge101",
        "safari15_5",
        None,
    )
except ImportError:
    import requests as _http  # type: ignore[no-redef]

    _IMPERSONATE_OPTIONS = (None,)


def _is_transient_http_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    needles = (
        "connection closed",
        "connection reset",
        "connection aborted",
        "curl: (56)",
        "curl: (52)",
        "curl: (55)",
        "curl: (28)",
        "timed out",
        "timeout",
        "temporarily unavailable",
        "502",
        "503",
        "504",
        "429",
        "ssl",
        "eof",
        "broken pipe",
        "reset by peer",
    )
    return any(n in text for n in needles)


def _rotate_hosts(hosts: tuple[str, ...], kind: str) -> tuple[str, ...]:
    """Round-robin host order so a bad CDN node is not always tried first."""
    if not hosts:
        return hosts
    with _host_rr_lock:
        start = _host_rr.get(kind, 0) % len(hosts)
        _host_rr[kind] = start + 1
    return hosts[start:] + hosts[:start]


def _prioritize_primary_host(
    hosts: tuple[str, ...],
    primary: str,
) -> tuple[str, ...]:
    """Always try the reachable delay mirror first (rotation must not skip it)."""
    if primary not in hosts:
        return hosts
    return (primary,) + tuple(h for h in hosts if h != primary)


def is_transient_http_error(exc: BaseException) -> bool:
    """Public wrapper for retry / user messaging."""
    return _is_transient_http_error(exc)


class EastMoneyError(Exception):
    """Base error from East Money client."""


class EastMoneyTransientError(EastMoneyError):
    """Retryable network / rate-limit error."""


def stock_market_code(symbol: str) -> int:
    """1 = Shanghai (5/6/9), 0 = Shenzhen.

    5 开头是沪市基金（ETF/LOF，如 510300、588000、515120），归沪市才对；
    深市基金是 15/16/18 开头，仍走 0。
    """
    return 1 if symbol[:1] in ("5", "6", "9") else 0


def stock_secid(symbol: str) -> str:
    code = symbol[-6:] if len(symbol) > 6 else symbol
    return f"{stock_market_code(code)}.{code}"


def index_secid(symbol: str) -> str:
    sym = symbol.lower()
    if sym.startswith("sh"):
        return f"1.{sym[2:]}"
    if sym.startswith("sz"):
        return f"0.{sym[2:]}"
    if sym.startswith("399"):
        return f"0.{sym}"
    return f"1.{sym}"


def _throttle(*, backoff_s: float = 0.0) -> None:
    global _last_fetch_mono
    now = time.monotonic()
    wait = max(_THROTTLE_NORMAL_S, backoff_s) - (now - _last_fetch_mono)
    if wait > 0:
        time.sleep(wait)
    _last_fetch_mono = time.monotonic()


def _http_get_once(
    url: str,
    params: dict[str, Any],
    *,
    timeout: float,
    impersonate: str | None,
    referer: str,
    host_header: str | None = None,
) -> dict[str, Any]:
    headers = {
        **_DEFAULT_HEADERS,
        "Referer": referer,
    }
    if host_header:
        headers["Host"] = host_header
    kwargs: dict[str, Any] = {
        "params": params,
        "headers": headers,
        "timeout": timeout,
    }
    if impersonate:
        kwargs["impersonate"] = impersonate
    resp = _http.get(url, **kwargs)
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, dict):
        raise EastMoneyTransientError("东方财富返回非 JSON 对象")
    rc = payload.get("rc")
    if rc not in (None, 0, "0"):
        raise EastMoneyTransientError(f"东方财富业务错误 rc={rc}")
    return payload


def _http_get(
    url: str,
    params: dict[str, Any],
    *,
    timeout: float,
    referer: str,
    host_header: str | None = None,
) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt, impersonate in enumerate(_IMPERSONATE_OPTIONS):
        if attempt > 0:
            _throttle(backoff_s=0.35 * attempt)
        try:
            return _http_get_once(
                url,
                params,
                timeout=timeout,
                impersonate=impersonate,
                referer=referer,
                host_header=host_header,
            )
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if not _is_transient_http_error(exc):
                raise
            logger.debug(
                "East Money GET retry impersonate=%s: %s",
                impersonate,
                exc,
            )
    raise EastMoneyTransientError(str(last_exc or "HTTP request failed"))


def _kline_host_header(host: str) -> str | None:
    """Delay mirror serves push2his routes when the logical Host header is set."""
    if host == _DELAY_MIRROR_HOST:
        return _HIS_LOGICAL_HOST
    return None


def _get_json_on_hosts(
    hosts: tuple[str, ...],
    path: str,
    params: dict[str, Any],
    *,
    timeout: float = 20.0,
    host_kind: str = "kline",
    referer: str = _REFERER_KLINE,
    max_rounds: int = 2,
    max_hosts: int | None = None,
    host_header: str | None = None,
) -> dict[str, Any]:
    """Try CDN hosts with retries; serialised to avoid parallel connection drops.

    Use ``max_rounds=1`` and ``max_hosts=3`` for startup / UI paths so a dead
    network cannot block the main thread for minutes.
    """
    last_exc: Exception | None = None
    ordered = _prioritize_primary_host(
        _rotate_hosts(hosts, host_kind),
        _DELAY_MIRROR_HOST,
    )
    if max_hosts is not None:
        ordered = ordered[: max(1, int(max_hosts))]
    with _request_slots:
        for round_idx in range(max_rounds):
            for host_idx, host in enumerate(ordered):
                url = f"https://{host}{path}"
                effective_host_header = host_header
                if effective_host_header is None and host_kind == "kline":
                    effective_host_header = _kline_host_header(host)
                try:
                    if host_idx or round_idx:
                        _throttle(backoff_s=0.4 * round_idx + 0.15 * host_idx)
                    return _http_get(
                        url,
                        params,
                        timeout=timeout,
                        referer=referer,
                        host_header=effective_host_header,
                    )
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if not _is_transient_http_error(exc):
                        raise EastMoneyTransientError(str(exc)) from exc
                    logger.debug(
                        "East Money host %s round=%d failed: %s",
                        host,
                        round_idx,
                        exc,
                    )
            if round_idx + 1 < max_rounds:
                time.sleep(min(4.0, 0.8 * (2**round_idx)))
    msg = str(last_exc or "all hosts failed")
    if _is_transient_http_error(last_exc or Exception(msg)):
        raise EastMoneyTransientError(
            "东方财富接口连接中断，请等待 1–2 分钟后重试。"
        ) from last_exc
    raise EastMoneyTransientError(msg) from last_exc


def _parse_klines(raw: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in raw:
        parts = line.split(",")
        if len(parts) < 6:
            continue
        time_text = parts[0].strip()
        try:
            if len(time_text) == 10:
                bar_time = datetime.strptime(time_text, "%Y-%m-%d")
            elif len(time_text) == 16:
                bar_time = datetime.strptime(time_text, "%Y-%m-%d %H:%M")
            else:
                bar_time = datetime.strptime(time_text[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        row: dict[str, Any] = {
            "time": bar_time,
            "open": float(parts[1]),
            "close": float(parts[2]),
            "high": float(parts[3]),
            "low": float(parts[4]),
            "volume": float(parts[5]),
            "amount": 0.0,
            "pct_chg": None,
        }
        if len(parts) > 6 and parts[6].strip():
            try:
                row["amount"] = float(parts[6])
            except ValueError:
                pass
        if len(parts) > 8 and parts[8].strip():
            try:
                row["pct_chg"] = float(parts[8])
            except ValueError:
                pass
        rows.append(row)
    return rows


def _fetch_kline(
    params: dict[str, Any],
    *,
    resilient: bool = False,
    fetch_json: Callable[..., dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    kw: dict[str, Any] = {}
    if resilient:
        kw = {"max_rounds": 4, "timeout": 30.0}
    getter = fetch_json or _get_json_on_hosts
    data = getter(_KLINE_HOSTS, "/api/qt/stock/kline/get", params, **kw)
    klines = (data.get("data") or {}).get("klines") or []
    return _parse_klines(klines)


def _fetch_trends(
    params: dict[str, Any],
    *,
    fetch_json: Callable[..., dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    getter = fetch_json or _get_json_on_hosts
    data = getter(_KLINE_HOSTS, "/api/qt/stock/trends2/get", params)
    trends = (data.get("data") or {}).get("trends") or []
    return _parse_klines(trends)


_KLT_MAP = {
    "1d": "101",
    "1w": "102",
    "1M": "103",
}


def _daily_kline_params(
    symbol: str,
    *,
    adjust: str,
    klt: str = "101",
    beg: str | None = None,
    end: str | None = None,
    lmt: int | None = None,
) -> dict[str, Any]:
    adjust_map = {"qfq": "1", "hfq": "2", "": "0", "none": "0"}
    params: dict[str, Any] = {
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61,f116",
        "ut": _UT,
        "klt": klt,
        "fqt": adjust_map.get(adjust, "1"),
        "secid": stock_secid(symbol),
    }
    if lmt is not None:
        params["end"] = end or "20500101"
        params["lmt"] = str(max(5, min(int(lmt), 1200)))
    else:
        params["beg"] = beg or "19900101"
        params["end"] = end or "20500101"
    return params


def _fallback_daily_rows(
    symbol: str, start_date: str, end_date: str, adjust: str
) -> list[dict[str, Any]]:
    """Free-source daily fallback (Tencent -> zzshare). Returns [] on failure."""
    try:
        return fallback_daily(
            symbol, start_date=start_date, end_date=end_date, adjust=adjust
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("daily fallback failed for %s: %s", symbol, exc)
        return []


def fetch_stock_daily(
    symbol: str,
    *,
    start_date: str,
    end_date: str,
    adjust: str = "qfq",
    fetch_json: Callable[..., dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    params = _daily_kline_params(
        symbol,
        adjust=adjust,
        beg=start_date,
        end=end_date,
    )
    try:
        rows = _fetch_kline(params, fetch_json=fetch_json)
    except EastMoneyTransientError as exc:
        rows = _fallback_daily_rows(symbol, start_date, end_date, adjust)
        if rows:
            logger.info("fetch_stock_daily fallback used for %s (%s)", symbol, exc)
            return rows
        raise
    if not rows:
        rows = _fallback_daily_rows(symbol, start_date, end_date, adjust)
    return rows


def fetch_stock_period_recent(
    symbol: str,
    *,
    timeframe: str,
    n: int = 120,
    adjust: str = "qfq",
) -> list[dict[str, Any]]:
    """Recent daily / weekly / monthly bars (klt 101/102/103)."""
    klt = _KLT_MAP.get(timeframe, "101")
    params = _daily_kline_params(symbol, adjust=adjust, klt=klt, lmt=n)
    return _fetch_kline(params, resilient=True)


def _fallback_minute_rows(
    symbol: str, period: str, start_date: str, end_date: str
) -> list[dict[str, Any]]:
    """Free-source minute fallback (Tencent -> zzshare). Returns [] on failure."""
    try:
        return fallback_minute(
            symbol, period=str(period), start_date=start_date, end_date=end_date
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("minute fallback failed for %s: %s", symbol, exc)
        return []


def _secid(symbol: str, *, is_index: bool) -> str:
    return index_secid(symbol) if is_index else stock_secid(symbol)


def fetch_stock_minute(
    symbol: str,
    *,
    period: str,
    start_date: str,
    end_date: str,
    adjust: str = "qfq",
    is_index: bool = False,
    fetch_json: Callable[..., dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    adjust_map = {"qfq": "1", "hfq": "2", "": "0", "none": "0"}
    secid = _secid(symbol, is_index=is_index)
    fqt = "0" if is_index else adjust_map.get(adjust, "1")
    rows: list[dict[str, Any]] = []
    try:
        if period == "1" and not is_index:
            params = {
                "fields1": "f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,f12,f13",
                "fields2": "f51,f52,f53,f54,f55,f56,f57,f58",
                "ut": _UT,
                "ndays": "5",
                "iscr": "0",
                "secid": secid,
            }
            rows = _fetch_trends(params, fetch_json=fetch_json)
        else:
            params = {
                "fields1": "f1,f2,f3,f4,f5,f6",
                "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
                "ut": _UT,
                "klt": period,
                "fqt": fqt,
                "secid": secid,
                "beg": "0",
                "end": "20500000",
            }
            rows = _fetch_kline(params, fetch_json=fetch_json)
    except EastMoneyTransientError as exc:
        logger.info("fetch_stock_minute fallback for %s: %s", symbol, exc)
        return _fallback_minute_rows(symbol, period, start_date, end_date)

    start_dt = datetime.strptime(start_date[:19], "%Y-%m-%d %H:%M:%S")
    end_dt = datetime.strptime(end_date[:19], "%Y-%m-%d %H:%M:%S")
    out = [r for r in rows if start_dt <= r["time"] <= end_dt]
    if out:
        return out
    return _fallback_minute_rows(symbol, period, start_date, end_date)


def fetch_index_daily(
    symbol: str,
    *,
    start_date: str,
    end_date: str,
) -> list[dict[str, Any]]:
    params = {
        "secid": index_secid(symbol),
        "fields1": "f1,f2,f3,f4,f5",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58",
        "klt": "101",
        "fqt": "0",
        "beg": start_date,
        "end": end_date,
    }
    return _fetch_kline(params)


def fetch_spot_price(symbol: str) -> float | None:
    quote = fetch_stock_quote(symbol)
    return quote.get("price") if quote else None


# A-share: 沪深主板 + 创业板 + 科创板 (same fs as quote.eastmoney.com gridlist)
_CLIST_FS_A_SHARE = (
    "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23,m:0+t:81+s:2048"
)


def fetch_hot_stock_codes(*, limit: int = 30) -> list[str]:
    """Return liquid A-share codes from East Money clist (for symbol picker)."""
    limit = max(5, min(100, int(limit)))
    params = {
        "pn": "1",
        "pz": str(limit),
        "po": "1",
        "np": "1",
        "dect": "1",
        "ut": _UT,
        "wbp2u": _WBP2U,
        "fltt": "2",
        "invt": "2",
        "fid": "f3",
        "fs": _CLIST_FS_A_SHARE,
        "fields": "f12",
    }
    try:
        data = _get_json_on_hosts(
            _QUOTE_HOSTS,
            "/api/qt/clist/get",
            params,
            timeout=8.0,
            host_kind="quote",
            referer=_REFERER_CLIST,
            max_rounds=1,
            max_hosts=3,
        )
        diff = (data.get("data") or {}).get("diff") or []
        codes = [str(row.get("f12", "")).strip() for row in diff]
        return [c for c in codes if c.isdigit() and len(c) == 6]
    except EastMoneyTransientError as exc:
        logger.debug("East Money clist failed: %s", exc)
        return []


def fetch_stock_quote_payload(symbol: str) -> dict[str, Any] | None:
    """Full ``/api/qt/stock/get`` payload (五档需完整响应，不可缩 fields)."""
    code = symbol[-6:] if len(symbol) > 6 else symbol
    params = {
        "fltt": "2",
        "invt": "2",
        "ut": _UT,
        "wbp2u": _WBP2U,
        "secid": stock_secid(code),
    }
    try:
        data = _get_json_on_hosts(
            _QUOTE_HOSTS,
            "/api/qt/stock/get",
            params,
            timeout=8.0,
            host_kind="quote",
            referer=_REFERER_KLINE,
            max_rounds=1,
            max_hosts=3,
        )
        payload = data.get("data") or {}
        if not payload:
            return None
        return payload
    except EastMoneyTransientError as exc:
        logger.debug("East Money stock quote failed: %s", exc)
        return None


def fetch_stock_ten_depth_payload(symbol: str) -> dict[str, Any] | None:
    """十档协议 ``stock/get``（``fltt=1`` + ``TEN_DEPTH_FIELDS``，L2 未开通时仅五档有值）。"""
    code = symbol[-6:] if len(symbol) > 6 else symbol
    params = {
        "fltt": "1",
        "invt": "2",
        "ut": _UT,
        "wbp2u": _WBP2U,
        "dect": "1",
        "secid": stock_secid(code),
        "fields": TEN_DEPTH_FIELDS,
    }
    try:
        data = _get_json_on_hosts(
            _QUOTE_HOSTS,
            "/api/qt/stock/get",
            params,
            timeout=10.0,
            host_kind="quote",
            referer=_REFERER_KLINE,
            max_rounds=1,
            max_hosts=3,
        )
        payload = data.get("data") or {}
        return payload or None
    except EastMoneyTransientError as exc:
        logger.debug("East Money ten-depth quote failed: %s", exc)
        return None


def fetch_stock_order_book(symbol: str) -> StockOrderBook | None:
    """盘口（五档免费 + 六~十档需超级 L2，字段定义见 ``eastmoney_quote``）。"""
    payload = fetch_stock_ten_depth_payload(symbol)
    fltt = 1
    if not payload:
        payload = fetch_stock_quote_payload(symbol)
        fltt = 2
    if not payload:
        fallback = _fallback_order_book(symbol)
        if fallback is not None:
            logger.info("fetch_stock_order_book fallback used for %s", symbol)
        return fallback
    return parse_order_book_payload(payload, fltt=fltt)


def _fallback_spot_quote(symbol: str) -> dict[str, Any] | None:
    """Free-source spot fallback (Tencent -> zzshare -> Sina)."""
    try:
        return fallback_spot_quote(symbol)
    except Exception as exc:  # noqa: BLE001
        logger.debug("spot fallback failed for %s: %s", symbol, exc)
        return None


def _fallback_order_book(symbol: str) -> StockOrderBook | None:
    """Free-source order book fallback (Tencent -> zzshare)."""
    try:
        return fallback_order_book(symbol)
    except Exception as exc:  # noqa: BLE001
        logger.debug("order book fallback failed for %s: %s", symbol, exc)
        return None


def fetch_stock_quote(symbol: str) -> dict[str, Any] | None:
    """Return code, name, and last price from East Money quote API."""
    code = symbol[-6:] if len(symbol) > 6 else symbol
    payload = fetch_stock_quote_payload(symbol)
    if not payload:
        fallback = _fallback_spot_quote(symbol)
        if fallback:
            logger.info("fetch_stock_quote fallback used for %s", symbol)
        return fallback
    name = payload.get("f58")
    price_raw = payload.get("f43")
    if not name and price_raw is None:
        return None
    result: dict[str, Any] = {
        "code": str(payload.get("f57") or code),
        "name": str(name or code),
    }
    if price_raw is not None:
        result["price"] = float(price_raw)
    return result
