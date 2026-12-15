"""Market data service for PA Agent Web (A-share + TradingView, strictly Qt-free)."""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pa_agent.ai.market_features import build_program_features_dict
from pa_agent.data.ashare_common import is_index_symbol, normalize_ashare_symbol
from pa_agent.data.bar_close_wait import has_forming_bar_at_head
from pa_agent.data.base import (
    DataSource,
    DataSourceError,
    DataSourceTransientError,
    KlineBar,
    KlineFrame,
)
from pa_agent.data.factory import create_data_source, data_source_label, default_symbol_for_kind
from pa_agent.data.market_defaults import TV_CRYPTO_EXCHANGES
from pa_agent.data.snapshot import INDICATOR_WARMUP_BARS, build_analysis_frame
from pa_agent.data.tradingview import TV_EXCHANGE_PRESETS
from pa_agent.data.tv_symbol_lookup import lookup_tv_symbol_by_name
from pa_agent.web.errors import WebAPIError
from pa_agent.web.formatting import (
    VALID_LIMIT_LABELS,
    frame_to_market_kline_bars,
    sanitize_json_value,
)
from pa_agent.web.schemas import (
    MarketKlinesResponse,
    MarketSourceInfo,
    MarketSymbolItem,
    MarketSymbolsResponse,
    WebSourceKind,
)

logger = logging.getLogger(__name__)

ASHARE_TIMEFRAMES: tuple[str, ...] = ("1m", "5m", "15m", "30m", "1h", "4h", "1d", "1w", "1M")
TRADINGVIEW_TIMEFRAMES: tuple[str, ...] = (
    "1m",
    "3m",
    "5m",
    "15m",
    "30m",
    "45m",
    "1h",
    "2h",
    "3h",
    "4h",
    "1d",
    "1w",
    "1M",
)
AKSHARE_TIMEFRAMES: tuple[str, ...] = ("1h", "4h", "1d")

ALLOWED_WEB_SOURCES: frozenset[WebSourceKind] = frozenset(
    {
        "ashare",
        "tradingview",
        "akshare",
        "tushare",
        "eastmoney_futures",
        "yfinance",
    }
)
ASHARE_FAMILY_SOURCES: frozenset[WebSourceKind] = frozenset({"ashare", "akshare", "tushare"})
__all__ = [
    "ALLOWED_WEB_SOURCES",
    "ASHARE_FAMILY_SOURCES",
    "VALID_LIMIT_LABELS",
    "ClosedBarsSnapshot",
    "MarketService",
    "validate_web_source",
]


@dataclass(frozen=True)
class ClosedBarsSnapshot:
    """Closed-bar KlineFrame with normalized source, symbol, exchange, and timeframe."""

    source: WebSourceKind
    symbol: str
    exchange: str
    timeframe: str
    requested_bars: int
    frame: KlineFrame

ASHARE_BUILTIN_SYMBOLS: tuple[tuple[str, str], ...] = (
    ("000001", "平安银行"),
    ("600519", "贵州茅台"),
    ("300750", "宁德时代"),
    ("300725", "药石科技"),
    ("601318", "中国平安"),
    ("000858", "五粮液"),
    ("600036", "招商银行"),
    ("002594", "比亚迪"),
    ("688981", "中芯国际"),
    ("600345", "长江通信"),
    ("601899", "紫金矿业"),
    ("sh000001", "上证指数"),
    ("sh000300", "沪深300"),
    ("sz399006", "创业板指"),
)

TRADINGVIEW_BUILTIN_SYMBOLS: tuple[tuple[str, str, str], ...] = (
    ("XAUUSD", "现货黄金 Gold", "OANDA"),
    ("BTCUSDT", "比特币 Bitcoin", "BINANCE"),
    ("ETHUSDT", "以太坊 Ethereum", "BINANCE"),
    ("EURUSD", "欧元/美元", "OANDA"),
    ("GBPUSD", "英镑/美元", "OANDA"),
    ("SPX", "标普500指数", "SP"),
    ("NDX", "纳斯达克100", "NASDAQ"),
    ("AAPL", "Apple 苹果", "NASDAQ"),
    ("NVDA", "NVIDIA 英伟达", "NASDAQ"),
    ("TSLA", "Tesla 特斯拉", "NASDAQ"),
    ("1810", "小米集团", "HKEX"),
    ("700", "腾讯控股", "HKEX"),
    ("9988", "阿里巴巴", "HKEX"),
    ("3690", "美团", "HKEX"),
    ("600519", "贵州茅台", "SSE"),
)

_UNIVERSE_CACHE_TTL_S = 6 * 3600.0
_UNIVERSE_RETRY_COOLDOWN_S = 60.0
_UNIVERSE_FETCH_TIMEOUT_S = 2.5

SourceFactory = Callable[[str], DataSource]
UniverseLoader = Callable[[], tuple[list[str], dict[str, str]]]


def validate_web_source(source: str) -> WebSourceKind:
    """Validate and narrow a source parameter, rejecting ``mt5`` and unknown kinds."""
    normalized = (source or "").strip().lower()
    if normalized in ALLOWED_WEB_SOURCES:
        return normalized
    raise WebAPIError(
        400,
        "invalid_source",
        f"Unsupported web data source: {source!r}. Supported: {sorted(ALLOWED_WEB_SOURCES)}.",
        detail={"source": source, "allowed": sorted(ALLOWED_WEB_SOURCES)},
    )


def _default_universe_loader() -> tuple[list[str], dict[str, str]]:
    from pa_agent.scanner.universe import fetch_ashare_universe

    return fetch_ashare_universe()


class MarketService:
    """Coordinates market source discovery, symbol search, and closed-bar K-line snapshots."""

    def __init__(
        self,
        *,
        source_factory: SourceFactory = create_data_source,
        universe_loader: UniverseLoader | None = None,
        universe_timeout_s: float = _UNIVERSE_FETCH_TIMEOUT_S,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._source_factory = source_factory
        self._universe_loader = universe_loader or _default_universe_loader
        self._custom_universe_loader = universe_loader is not None
        self._universe_timeout_s = max(0.1, float(universe_timeout_s))
        self._monotonic_fn = monotonic_fn
        self._universe_lock = threading.Lock()
        self._universe_names: dict[str, str] = {}
        self._universe_loaded_at: float = 0.0
        self._universe_failed_at: float = 0.0
        self._source_locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    def _lock_for_source(self, source: WebSourceKind) -> threading.Lock:
        with self._locks_guard:
            lock = self._source_locks.get(source)
            if lock is None:
                lock = threading.Lock()
                self._source_locks[source] = lock
            return lock

    def list_sources(self) -> list[MarketSourceInfo]:
        """Return V1 enabled market sources with supported timeframes."""
        return [
            MarketSourceInfo(
                id="ashare",
                label=data_source_label("ashare"),
                default_symbol=default_symbol_for_kind("ashare"),
                timeframes=list(ASHARE_TIMEFRAMES),
                enabled_v1=True,
                supports_exchange=False,
                exchanges=[],
                description="A股专属源 (腾讯 -> 东方财富 -> Baostock 自动兜底, 含涨跌停标注)",
            ),
            MarketSourceInfo(
                id="tradingview",
                label=data_source_label("tradingview"),
                default_symbol=default_symbol_for_kind("tradingview"),
                timeframes=list(TRADINGVIEW_TIMEFRAMES),
                enabled_v1=True,
                supports_exchange=True,
                exchanges=list(
                    dict.fromkeys(
                        [ex for ex in TV_CRYPTO_EXCHANGES if ex]
                        + [ex for ex in TV_EXCHANGE_PRESETS if ex]
                    )
                ),
                description="TradingView 全球市场 (黄金、加密货币、美股、港股、外汇)",
            ),
        ]

    def _get_ashare_name_map(self) -> dict[str, str]:
        now = self._monotonic_fn()
        with self._universe_lock:
            if (
                self._universe_names
                and (now - self._universe_loaded_at) < _UNIVERSE_CACHE_TTL_S
            ):
                return dict(self._universe_names)
            if (
                not self._custom_universe_loader
                and self._universe_failed_at > 0.0
                and (now - self._universe_failed_at) < _UNIVERSE_RETRY_COOLDOWN_S
            ):
                return dict(ASHARE_BUILTIN_SYMBOLS)

        # Run universe fetch with bounded timeout so offline/slow network never stalls UI
        box: dict[str, Any] = {}

        def _fetch() -> None:
            try:
                _codes, names = self._universe_loader()
                box["names"] = names
            except Exception as exc:
                box["error"] = exc

        if self._custom_universe_loader:
            _fetch()
        else:
            worker = threading.Thread(target=_fetch, daemon=True, name="pa-web-universe")
            worker.start()
            worker.join(timeout=self._universe_timeout_s)

        merged = dict(ASHARE_BUILTIN_SYMBOLS)
        names_obj = box.get("names")
        if isinstance(names_obj, dict) and names_obj:
            for code, name in names_obj.items():
                norm = normalize_ashare_symbol(str(code))
                if norm:
                    merged[norm] = str(name)
            with self._universe_lock:
                self._universe_names = merged
                self._universe_loaded_at = self._monotonic_fn()
                self._universe_failed_at = 0.0
            return dict(merged)

        if "error" in box:
            logger.debug("A-share universe fetch unavailable, using presets: %s", box["error"])
        with self._universe_lock:
            self._universe_failed_at = self._monotonic_fn()
        return merged

    def search_symbols(
        self,
        source: str,
        *,
        query: str = "",
        limit: int = 25,
    ) -> MarketSymbolsResponse:
        """Fuzzy symbol search for A-share or TradingView symbols."""
        kind = validate_web_source(source)
        q = (query or "").strip()
        cap = max(1, min(int(limit), 100))

        if kind in ASHARE_FAMILY_SOURCES:
            items = self._search_ashare_symbols(kind, q, cap)
        else:
            items = self._search_tradingview_symbols(kind, q, cap)

        return MarketSymbolsResponse(source=kind, query=q, items=items)

    def _search_ashare_symbols(
        self, kind: WebSourceKind, query: str, limit: int
    ) -> list[MarketSymbolItem]:
        name_map = self._get_ashare_name_map()
        if not query:
            return [
                MarketSymbolItem(
                    symbol=code,
                    name=name_map.get(code, name),
                    exchange="INDEX" if is_index_symbol(code) else "",
                    source=kind,
                )
                for code, name in ASHARE_BUILTIN_SYMBOLS[:limit]
            ]

        q_lower = query.lower()
        q_norm = normalize_ashare_symbol(query)
        scored: list[tuple[int, str, MarketSymbolItem]] = []

        for code, name in name_map.items():
            code_lower = code.lower()
            name_lower = name.lower()
            rank: int | None = None
            if code_lower == q_lower or (q_norm and code_lower == q_norm):
                rank = 0
            elif (
                code_lower.startswith(q_lower)
                or (q_norm and code_lower.startswith(q_norm))
                or name_lower == q_lower
            ):
                rank = 1
            elif name_lower.startswith(q_lower):
                rank = 2
            elif q_lower in code_lower or q_lower in name_lower:
                rank = 3

            if rank is not None:
                scored.append(
                    (
                        rank,
                        code,
                        MarketSymbolItem(
                            symbol=code,
                            name=name,
                            exchange="INDEX" if is_index_symbol(code) else "",
                            source=kind,
                        ),
                    )
                )

        scored.sort(key=lambda row: (row[0], len(row[1]), row[1]))
        items = [row[2] for row in scored[:limit]]

        # Always allow selecting a direct 6-digit A-share code even if offline/not in cache
        if q_norm and len(q_norm) >= 6 and not any(it.symbol == q_norm for it in items):
            items.insert(
                0,
                MarketSymbolItem(
                    symbol=q_norm,
                    name=name_map.get(q_norm, ""),
                    exchange="INDEX" if is_index_symbol(q_norm) else "",
                    source=kind,
                ),
            )
        return items[:limit]

    def _search_tradingview_symbols(
        self, kind: WebSourceKind, query: str, limit: int
    ) -> list[MarketSymbolItem]:
        if not query:
            return [
                MarketSymbolItem(symbol=sym, name=name, exchange=ex, source=kind)
                for sym, name, ex in TRADINGVIEW_BUILTIN_SYMBOLS[:limit]
            ]

        q_lower = query.lower()
        scored: list[tuple[int, str, MarketSymbolItem]] = []
        seen: set[tuple[str, str]] = set()

        # Check TradingView Chinese/English company name aliases first
        alias_hit = lookup_tv_symbol_by_name(query)
        if alias_hit is not None:
            ex, sym = alias_hit
            seen.add((sym.upper(), ex.upper()))
            scored.append(
                (
                    0,
                    sym,
                    MarketSymbolItem(symbol=sym, name=query, exchange=ex, source=kind),
                )
            )

        for sym, name, ex in TRADINGVIEW_BUILTIN_SYMBOLS:
            key = (sym.upper(), ex.upper())
            if key in seen:
                continue
            sym_l = sym.lower()
            name_l = name.lower()
            ex_l = ex.lower()
            rank: int | None = None
            if sym_l == q_lower:
                rank = 0
            elif sym_l.startswith(q_lower) or name_l.startswith(q_lower):
                rank = 1
            elif q_lower in sym_l or q_lower in name_l or q_lower in ex_l:
                rank = 2
            if rank is not None:
                seen.add(key)
                scored.append(
                    (
                        rank,
                        sym,
                        MarketSymbolItem(symbol=sym, name=name, exchange=ex, source=kind),
                    )
                )

        scored.sort(key=lambda row: (row[0], row[1]))
        items = [row[2] for row in scored[:limit]]

        # Allow direct ticker entry (e.g. "BINANCE:SOLUSDT" or "NVDA")
        if ":" in query:
            raw_ex, raw_sym = query.split(":", 1)
            direct_ex, direct_sym = raw_ex.strip().upper(), raw_sym.strip().upper()
        else:
            direct_ex, direct_sym = "", query.upper()
        if direct_sym and not any(it.symbol.upper() == direct_sym for it in items):
            items.append(
                MarketSymbolItem(
                    symbol=direct_sym,
                    name="",
                    exchange=direct_ex,
                    source=kind,
                )
            )
        return items[:limit]

    def normalize_target(
        self,
        *,
        source: str,
        symbol: str,
        exchange: str = "",
    ) -> tuple[WebSourceKind, str, str]:
        """Validate and normalize ``(source, symbol, exchange)`` consistently across Web services."""
        kind = validate_web_source(source)
        raw_symbol = (symbol or "").strip()
        if not raw_symbol:
            raise WebAPIError(400, "invalid_symbol", "Symbol must not be empty.")

        resolved_exchange = (exchange or "").strip().upper()
        if kind == "tradingview" and ":" in raw_symbol and not resolved_exchange:
            ex_part, sym_part = raw_symbol.split(":", 1)
            resolved_exchange = ex_part.strip().upper()
            raw_symbol = sym_part.strip()

        norm_symbol = (
            normalize_ashare_symbol(raw_symbol)
            if kind in ASHARE_FAMILY_SOURCES
            else raw_symbol
        )
        if not norm_symbol:
            raise WebAPIError(
                400,
                "invalid_symbol",
                f"Invalid symbol {symbol!r} for source {kind!r}.",
            )
        return kind, norm_symbol, resolved_exchange

    def _fetch_closed_bars(
        self,
        *,
        source: str,
        symbol: str,
        timeframe: str,
        bars: int,
        exchange: str,
        max_bars: int,
        warmup_bars: int = 0,
    ) -> tuple[ClosedBarsSnapshot, list[KlineBar]]:
        """Normalize target, validate timeframe, fetch serialized raw bars, and build a closed frame."""
        kind, norm_symbol, resolved_exchange = self.normalize_target(
            source=source,
            symbol=symbol,
            exchange=exchange,
        )
        cap = max(10, int(max_bars))
        requested_bars = max(10, min(int(bars), cap))

        ds = self._source_factory(kind)
        supported_tfs = ds.supported_timeframes()
        if timeframe not in supported_tfs:
            raise WebAPIError(
                400,
                "invalid_timeframe",
                f"Unsupported timeframe {timeframe!r} for source {kind!r}.",
                detail={"timeframe": timeframe, "supported": supported_tfs},
            )

        fetch_n = requested_bars + max(0, int(warmup_bars)) + 2
        lock = self._lock_for_source(kind)
        with lock:
            bars_raw = self._load_raw_bars(
                ds,
                symbol=norm_symbol,
                timeframe=timeframe,
                fetch_n=fetch_n,
                exchange=resolved_exchange,
            )

        frame = self._build_closed_frame(
            bars_raw,
            requested_bars=requested_bars,
            symbol=norm_symbol,
            timeframe=timeframe,
        )
        snapshot = ClosedBarsSnapshot(
            source=kind,
            symbol=norm_symbol,
            exchange=resolved_exchange,
            timeframe=timeframe,
            requested_bars=requested_bars,
            frame=frame,
        )
        return snapshot, bars_raw

    def fetch_closed_frame(
        self,
        *,
        source: str,
        symbol: str,
        timeframe: str = "1d",
        bars: int = 400,
        exchange: str = "",
        max_bars: int = 2048,
    ) -> ClosedBarsSnapshot:
        """Fetch an independent closed-bar lookback window (up to *max_bars*) without chart clamping."""
        snapshot, _ = self._fetch_closed_bars(
            source=source,
            symbol=symbol,
            timeframe=timeframe,
            bars=bars,
            exchange=exchange,
            max_bars=max_bars,
            warmup_bars=0,
        )
        return snapshot

    def fetch_klines(
        self,
        *,
        source: str,
        symbol: str,
        timeframe: str = "1d",
        bars: int = 120,
        exchange: str = "",
    ) -> MarketKlinesResponse:
        """Fetch strictly closed OHLCV bars, indicators, limit flags, and program features."""
        snapshot, bars_raw = self._fetch_closed_bars(
            source=source,
            symbol=symbol,
            timeframe=timeframe,
            bars=bars,
            exchange=exchange,
            max_bars=500,
            warmup_bars=INDICATOR_WARMUP_BARS,
        )
        kind = snapshot.source
        norm_symbol = snapshot.symbol
        resolved_exchange = snapshot.exchange
        requested_bars = snapshot.requested_bars
        frame = snapshot.frame

        display_name = ""
        if kind in ASHARE_FAMILY_SOURCES:
            display_name = self._get_ashare_name_map().get(norm_symbol, "")

        raw_meta_by_ts: dict[int, tuple[float, float | None]] = {
            int(b.ts_open): (float(getattr(b, "amount", 0.0) or 0.0), getattr(b, "pct_chg", None))
            for b in bars_raw
        }

        asc_rows = frame_to_market_kline_bars(
            frame,
            include_limit_labels=(kind in ASHARE_FAMILY_SOURCES),
            stock_name=display_name,
            raw_meta_by_ts=raw_meta_by_ts,
        )
        program_features = sanitize_json_value(build_program_features_dict(frame))

        return MarketKlinesResponse(
            source=kind,
            symbol=norm_symbol,
            display_name=display_name,
            exchange=resolved_exchange,
            timeframe=timeframe,
            requested_bars=requested_bars,
            bar_count=len(asc_rows),
            snapshot_ts_local_ms=frame.snapshot_ts_local_ms,
            order="asc",
            bars=asc_rows,
            program_features=program_features,
        )

    def _load_raw_bars(
        self,
        ds: DataSource,
        *,
        symbol: str,
        timeframe: str,
        fetch_n: int,
        exchange: str,
    ) -> list[KlineBar]:
        try:
            if exchange and hasattr(ds, "set_exchange"):
                ds.set_exchange(exchange)
            ds.connect()
            ds.subscribe(symbol, timeframe)
            return ds.latest_snapshot(fetch_n)
        except ValueError as exc:
            raise WebAPIError(400, "invalid_parameter", str(exc)) from exc
        except (DataSourceTransientError, DataSourceError) as exc:
            raise WebAPIError(
                502,
                "market_data_unavailable",
                f"Failed to fetch market data: {exc}",
            ) from exc
        finally:
            try:
                ds.disconnect()
            except Exception:
                logger.debug("Ignoring error during DataSource.disconnect()", exc_info=True)

    def _build_closed_frame(
        self,
        bars_raw: list[KlineBar],
        *,
        requested_bars: int,
        symbol: str,
        timeframe: str,
    ) -> KlineFrame:
        frame = build_analysis_frame(bars_raw, requested_bars, symbol, timeframe)
        if frame is not None:
            return frame

        forming = has_forming_bar_at_head(bars_raw, timeframe or None, symbol=symbol or None)
        avail_closed = len(bars_raw) - (1 if forming else 0)
        if avail_closed >= 2:
            fallback = build_analysis_frame(bars_raw, avail_closed, symbol, timeframe)
            if fallback is not None:
                return fallback

        raise WebAPIError(
            422,
            "insufficient_bars",
            f"Not enough closed bars for {symbol} ({timeframe}): available={max(0, avail_closed)}.",
            detail={"requested_bars": requested_bars, "available_closed_bars": max(0, avail_closed)},
        )
