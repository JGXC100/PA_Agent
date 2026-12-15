"""Tests for PA Agent Web market data REST endpoints (sources, symbols, klines)."""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from pa_agent.data.base import DataSource, DataSourceTransientError, KlineBar
from pa_agent.web.app import create_app
from pa_agent.web.auth import resolve_auth_config
from pa_agent.web.market import MarketService

_CN_TZ = ZoneInfo("Asia/Shanghai")


def _make_daily_bars_newest_first(
    count: int,
    *,
    include_forming_head: bool = False,
    limit_up_offset: int | None = None,
    one_word_up_offset: int | None = None,
    limit_down_offset: int | None = None,
) -> list[KlineBar]:
    """Generate deterministic daily OHLCV bars newest-first (UTC ms timestamps)."""
    start_day = datetime(2026, 1, 2, 0, 0, tzinfo=_CN_TZ)
    asc_bars: list[KlineBar] = []
    price = 10.0
    for idx in range(count):
        day = start_day + timedelta(days=idx)
        ts_ms = float(int(day.timestamp() * 1000))
        prev_close = price

        if limit_up_offset is not None and idx == limit_up_offset:
            up = round(prev_close * 1.10, 2)
            o, h, lo, c = round(prev_close * 1.02, 2), up, prev_close, up
            pct = round((c - prev_close) / prev_close * 100.0, 2)
        elif one_word_up_offset is not None and idx == one_word_up_offset:
            up = round(prev_close * 1.10, 2)
            o, h, lo, c = up, up, up, up
            pct = round((c - prev_close) / prev_close * 100.0, 2)
        elif limit_down_offset is not None and idx == limit_down_offset:
            down = round(prev_close * 0.90, 2)
            o, h, lo, c = round(prev_close * 0.98, 2), prev_close, down, down
            pct = round((c - prev_close) / prev_close * 100.0, 2)
        else:
            step = 0.08 if idx % 3 != 0 else -0.05
            o = round(prev_close, 2)
            c = round(max(1.0, prev_close + step), 2)
            h = round(max(o, c) + 0.12, 2)
            lo = round(min(o, c) - 0.10, 2)
            pct = round((c - prev_close) / prev_close * 100.0, 2) if idx > 0 else None

        price = c
        asc_bars.append(
            KlineBar(
                seq=count - idx,
                ts_open=ts_ms,
                open=o,
                high=h,
                low=lo,
                close=c,
                volume=100_000.0 + idx * 1000.0,
                amount=c * (100_000.0 + idx * 1000.0),
                pct_chg=pct,
                closed=True,
            )
        )

    newest_first = list(reversed(asc_bars))
    if include_forming_head:
        # Forming bar at index 0 dated "now" so has_forming_bar_at_head detects it
        now_ms = float(int(datetime.now(tz=_CN_TZ).timestamp() * 1000))
        forming = KlineBar(
            seq=0,
            ts_open=now_ms,
            open=price,
            high=price + 0.5,
            low=price - 0.5,
            close=price + 0.25,
            volume=5000.0,
            closed=False,
        )
        newest_first.insert(0, forming)
    return newest_first


class _FakeDataSource(DataSource):
    def __init__(
        self,
        *,
        bars: list[KlineBar] | None = None,
        timeframes: list[str] | None = None,
        fail_with: Exception | None = None,
    ) -> None:
        self._bars = bars if bars is not None else []
        self._timeframes = timeframes or ["15m", "1h", "4h", "1d", "1w"]
        self._fail_with = fail_with
        self.connected = False
        self.disconnected = False
        self.subscribed: tuple[str, str] | None = None
        self.exchange: str = ""
        self.last_requested_n: int | None = None

    def set_exchange(self, exchange: str) -> None:
        self.exchange = exchange

    def connect(self) -> None:
        if self._fail_with is not None:
            raise self._fail_with
        self.connected = True

    def disconnect(self) -> None:
        self.disconnected = True
        self.connected = False

    def list_symbols(self) -> list[str]:
        return ["000001", "600519"]

    def supported_timeframes(self) -> list[str]:
        return list(self._timeframes)

    def subscribe(self, symbol: str, timeframe: str) -> None:
        if timeframe not in self._timeframes:
            raise ValueError(f"Unsupported timeframe: {timeframe}")
        self.subscribed = (symbol, timeframe)

    def unsubscribe(self) -> None:
        self.subscribed = None

    def latest_snapshot(self, n: int) -> list[KlineBar]:
        self.last_requested_n = n
        if self._fail_with is not None:
            raise self._fail_with
        return list(self._bars[:n])


def _make_client(
    market_service: MarketService,
) -> TestClient:
    cfg = resolve_auth_config(host="127.0.0.1", password="")
    app = create_app(auth_config=cfg, market_service=market_service)
    return TestClient(app)


def test_market_sources_exposes_v1_ashare_and_tradingview_without_mt5() -> None:
    svc = MarketService(
        universe_loader=lambda: (["300725", "600519"], {"300725": "药石科技", "600519": "贵州茅台"}),
    )
    with _make_client(svc) as client:
        resp = client.get("/api/market/sources")
        assert resp.status_code == 200
        sources = resp.json()["sources"]
        ids = [s["id"] for s in sources]
        assert "ashare" in ids
        assert "tradingview" in ids
        assert "mt5" not in ids

        by_id = {s["id"]: s for s in sources}
        assert "1d" in by_id["ashare"]["timeframes"]
        assert "15m" in by_id["ashare"]["timeframes"]
        assert "1d" in by_id["tradingview"]["timeframes"]
        assert by_id["tradingview"]["supports_exchange"] is True


def test_market_symbols_fuzzy_search_for_ashare_and_tradingview() -> None:
    svc = MarketService(
        universe_loader=lambda: (
            ["000001", "600519", "300725", "300750"],
            {
                "000001": "平安银行",
                "600519": "贵州茅台",
                "300725": "药石科技",
                "300750": "宁德时代",
            },
        ),
    )
    with _make_client(svc) as client:
        # Search by code
        r_code = client.get("/api/market/symbols", params={"source": "ashare", "q": "300725"})
        assert r_code.status_code == 200
        items = r_code.json()["items"]
        assert items[0]["symbol"] == "300725"
        assert items[0]["name"] == "药石科技"

        # Search by Chinese name
        r_name = client.get("/api/market/symbols", params={"source": "ashare", "q": "茅台"})
        assert r_name.status_code == 200
        assert any(i["symbol"] == "600519" for i in r_name.json()["items"])

        # TradingView ticker search & Chinese alias resolution
        r_tv = client.get("/api/market/symbols", params={"source": "tradingview", "q": "XAU"})
        assert r_tv.status_code == 200
        assert any(i["symbol"] == "XAUUSD" for i in r_tv.json()["items"])

        r_tv_cn = client.get("/api/market/symbols", params={"source": "tradingview", "q": "小米"})
        assert r_tv_cn.status_code == 200
        assert any(
            i["symbol"] == "1810" and i["exchange"] == "HKEX"
            for i in r_tv_cn.json()["items"]
        )

        # Invalid / unsupported source rejected with uniform JSON error envelope
        r_bad = client.get("/api/market/symbols", params={"source": "mt5", "q": "XAUUSD"})
        assert r_bad.status_code == 400
        assert r_bad.json()["error"]["code"] == "invalid_source"


def test_market_klines_returns_closed_ascending_bars_indicators_limits_and_features(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("pa_agent.data.akshare_source._ashare_session_open", lambda: True)
    # 120 bars total; offsets 80 (limit up), 85 (one-word limit up), 90 (limit down)
    bars_raw = _make_daily_bars_newest_first(
        120,
        include_forming_head=True,
        limit_up_offset=80,
        one_word_up_offset=85,
        limit_down_offset=90,
    )
    fake_source = _FakeDataSource(
        bars=bars_raw,
        timeframes=["1m", "5m", "15m", "30m", "1h", "4h", "1d", "1w", "1M"],
    )
    svc = MarketService(
        source_factory=lambda _kind: fake_source,
        universe_loader=lambda: (["600519"], {"600519": "贵州茅台"}),
    )

    with _make_client(svc) as client:
        resp = client.get(
            "/api/market/klines",
            params={"source": "ashare", "symbol": "600519", "tf": "1d", "bars": 60},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["source"] == "ashare"
        assert body["symbol"] == "600519"
        assert body["display_name"] == "贵州茅台"
        assert body["timeframe"] == "1d"
        assert body["order"] == "asc"
        assert body["bar_count"] == 60
        assert fake_source.disconnected is True
        # Warmup requested (60 + 50 + 2 = 112)
        assert fake_source.last_requested_n is not None
        assert fake_source.last_requested_n >= 110

        out_bars = body["bars"]
        assert len(out_bars) == 60
        # Strictly ascending timestamps in Unix seconds, PA seq countdown N..1
        times = [b["time"] for b in out_bars]
        assert times == sorted(times)
        assert len(set(times)) == 60
        assert out_bars[-1]["seq"] == 1
        assert out_bars[0]["seq"] == 60

        # Forming head bar was excluded: newest closed bar matches bars_raw[1]
        assert out_bars[-1]["ts_open_ms"] == int(bars_raw[1].ts_open)

        # Warmed-up EMA20 and ATR14 are finite numbers (no NaN)
        assert out_bars[-1]["ema20"] is not None and math.isfinite(out_bars[-1]["ema20"])
        assert out_bars[-1]["atr14"] is not None and math.isfinite(out_bars[-1]["atr14"])

        # A-share limit-up / one-word limit-up / limit-down flags detected
        # 120 bars total, last 60 returned => original asc indices 60..119
        assert out_bars[80 - 60]["limit_label"] == "涨停"
        assert out_bars[85 - 60]["limit_label"] == "一字涨停"
        assert out_bars[90 - 60]["limit_label"] == "跌停"

        # Program features populated
        feats = body["program_features"]
        assert "zone" in feats
        assert "swing_structure" in feats
        assert "barbwire_score" in feats


def test_market_klines_tradingview_passes_exchange_and_skips_ashare_limits() -> None:
    bars_raw = _make_daily_bars_newest_first(80, limit_up_offset=60)
    fake_source = _FakeDataSource(
        bars=bars_raw,
        timeframes=["1m", "5m", "15m", "1h", "4h", "1d", "1w"],
    )
    svc = MarketService(source_factory=lambda _kind: fake_source)

    with _make_client(svc) as client:
        resp = client.get(
            "/api/market/klines",
            params={
                "source": "tradingview",
                "symbol": "XAUUSD",
                "tf": "1h",
                "bars": 40,
                "exchange": "OANDA",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert fake_source.exchange == "OANDA"
        assert body["exchange"] == "OANDA"
        assert all(b["limit_label"] == "" for b in body["bars"])


def test_market_klines_uniform_error_envelopes_on_failures() -> None:
    # 1. Transient data source failure -> 502
    failing_source = _FakeDataSource(
        fail_with=DataSourceTransientError("upstream timeout"),
        timeframes=["1d"],
    )
    svc_fail = MarketService(source_factory=lambda _kind: failing_source)
    with _make_client(svc_fail) as client:
        r_502 = client.get(
            "/api/market/klines",
            params={"source": "ashare", "symbol": "000001", "tf": "1d", "bars": 30},
        )
        assert r_502.status_code == 502
        assert r_502.json()["error"]["code"] == "market_data_unavailable"
        assert "upstream timeout" in r_502.json()["error"]["message"]

        # 2. Invalid timeframe -> 400
        r_tf = client.get(
            "/api/market/klines",
            params={"source": "ashare", "symbol": "000001", "tf": "2h", "bars": 30},
        )
        assert r_tf.status_code == 400
        assert r_tf.json()["error"]["code"] == "invalid_timeframe"

        # 3. Unknown API route -> 404 uniform error envelope
        r_404 = client.get("/api/does-not-exist")
        assert r_404.status_code == 404
        assert r_404.json()["error"]["code"] == "not_found"

    # 4. Insufficient closed bars -> 422
    tiny_source = _FakeDataSource(
        bars=_make_daily_bars_newest_first(1),
        timeframes=["1d"],
    )
    svc_tiny = MarketService(source_factory=lambda _kind: tiny_source)
    with _make_client(svc_tiny) as client:
        r_422 = client.get(
            "/api/market/klines",
            params={"source": "ashare", "symbol": "000001", "tf": "1d", "bars": 30},
        )
        assert r_422.status_code == 422
        assert r_422.json()["error"]["code"] == "insufficient_bars"


def test_market_fetch_closed_frame_supports_large_lookback_preserves_amount_and_degrades() -> None:
    # 1. Large lookback (> 500 chart cap, e.g., Kronos-mini up to 2048) with forming head bar
    #    Use "1h" so forming-bar exclusion is deterministic 24/7 regardless of CN daily market hours
    bars_raw = _make_daily_bars_newest_first(760, include_forming_head=True)
    fake_source = _FakeDataSource(bars=bars_raw, timeframes=["1d", "1h"])
    svc = MarketService(source_factory=lambda _kind: fake_source)

    snap = svc.fetch_closed_frame(
        source="ashare",
        symbol="600519",
        timeframe="1h",
        bars=750,
        max_bars=2048,
    )
    assert snap.source == "ashare"
    assert snap.symbol == "600519"
    assert snap.timeframe == "1h"
    assert snap.requested_bars == 750
    assert len(snap.frame.bars) == 750
    # Forming bar at index 0 excluded -> K1 equals bars_raw[1]
    assert snap.frame.bars[0].seq == 1
    assert snap.frame.bars[0].closed is True
    assert snap.frame.bars[0].ts_open == bars_raw[1].ts_open
    # Turnover amount preserved verbatim from raw source bars
    assert snap.frame.bars[0].amount == bars_raw[1].amount
    assert snap.frame.bars[0].amount > 0.0

    # 2. Short-history graceful degradation (requests 400, only 45 closed + 1 forming available)
    short_raw = _make_daily_bars_newest_first(45, include_forming_head=True)
    short_source = _FakeDataSource(bars=short_raw, timeframes=["1h", "1d"])
    svc_short = MarketService(source_factory=lambda _kind: short_source)

    short_snap = svc_short.fetch_closed_frame(
        source="ashare",
        symbol="300725",
        timeframe="1h",
        bars=400,
    )
    assert len(short_snap.frame.bars) == 45
    assert short_snap.frame.bars[0].ts_open == short_raw[1].ts_open

    # 3. TradingView EXCHANGE:SYMBOL splitting
    tv_source = _FakeDataSource(bars=short_raw, timeframes=["1h", "1d"])
    svc_tv = MarketService(source_factory=lambda _kind: tv_source)
    tv_snap = svc_tv.fetch_closed_frame(
        source="tradingview",
        symbol="BINANCE:BTCUSDT",
        timeframe="1h",
        bars=30,
    )
    assert tv_snap.exchange == "BINANCE"
    assert tv_snap.symbol == "BTCUSDT"
    assert tv_source.exchange == "BINANCE"
    assert len(tv_snap.frame.bars) == 30
