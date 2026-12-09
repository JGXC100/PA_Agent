"""Pure-mock unit tests for EastMoney client fallback chain and EastMoneySource."""
from __future__ import annotations

import threading
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pytest

import pa_agent.data.eastmoney_client as em_client
import pa_agent.data.eastmoney_source as em_source
from pa_agent.data.base import DataSourceTransientError, KlineBar
from pa_agent.data.eastmoney_client import (
    EastMoneyTransientError,
    fetch_spot_price,
    fetch_stock_daily,
    fetch_stock_minute,
    fetch_stock_order_book,
    fetch_stock_quote,
)
from pa_agent.data.eastmoney_quote import DepthSource, OrderBookLevel, StockOrderBook
from pa_agent.data.eastmoney_source import EastMoneySource, reset_quote_cooldown

_CN_TZ = ZoneInfo("Asia/Shanghai")
# Saturday (non-trading day) for off-session kline fallback tests
_WEEKEND_CN = datetime(2026, 3, 7, 12, 0, tzinfo=_CN_TZ)
# Tuesday 10:30 (live A-share trading session) for intraday quote/circuit-breaker tests
_TRADING_SESSION_CN = datetime(2026, 3, 3, 10, 30, tzinfo=_CN_TZ)


@pytest.fixture(autouse=True)
def _clean_quote_cooldown() -> Any:
    """Keep process-wide quote circuit-breaker state isolated across tests."""
    reset_quote_cooldown()
    yield
    reset_quote_cooldown()


def _sample_daily_rows(count: int, *, start: datetime = datetime(2026, 1, 2)) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(count):
        base = 10.0 + i * 0.1
        rows.append(
            {
                "time": start + timedelta(days=i),
                "open": base,
                "high": base + 0.5,
                "low": base - 0.3,
                "close": base + 0.2,
                "volume": 1000.0 + i,
                "amount": 10000.0 + i,
                "pct_chg": 1.0,
            }
        )
    return rows


def _sample_minute_rows(
    count: int,
    *,
    start: datetime = datetime(2026, 3, 2, 9, 30),
    step_minutes: int = 15,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(count):
        base = 20.0 + i * 0.05
        rows.append(
            {
                "time": start + timedelta(minutes=i * step_minutes),
                "open": base,
                "high": base + 0.2,
                "low": base - 0.1,
                "close": base + 0.1,
                "volume": 500.0 + i,
                "amount": 5000.0 + i,
                "pct_chg": None,
            }
        )
    return rows


def _sample_book(
    code: str = "000001",
    price: float = 12.34,
    source: DepthSource = "tencent_free",
) -> StockOrderBook:
    return StockOrderBook(
        code=code,
        name="平安银行",
        price=price,
        pct_chg=1.5,
        open=12.10,
        high=12.50,
        low=12.00,
        prev_close=12.15,
        volume=50000,
        amount=61500000.0,
        bids=[OrderBookLevel(12.33, 100)],
        asks=[OrderBookLevel(12.34, 120)],
        depth_levels=5,
        depth_source=source,
    )


# ── eastmoney_client fallback contracts ───────────────────────────────────────


def test_fetch_stock_order_book_falls_back_from_ten_depth_to_quote_to_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Ten-depth succeeds -> fltt=1 cents parsing
    monkeypatch.setattr(
        em_client,
        "fetch_stock_ten_depth_payload",
        lambda _sym: {"f57": "000001", "f58": "平安银行", "f43": 1234, "f39": 1235, "f40": 10},
    )
    book = fetch_stock_order_book("000001")
    assert book is not None
    assert book.price == pytest.approx(12.34)
    assert book.depth_source == "push2_free"

    # 2. Ten-depth empty -> falls back to full quote payload (fltt=2 yuan)
    monkeypatch.setattr(em_client, "fetch_stock_ten_depth_payload", lambda _sym: None)
    monkeypatch.setattr(
        em_client,
        "fetch_stock_quote_payload",
        lambda _sym: {"f57": "000001", "f58": "平安银行", "f43": 12.56, "f19": 12.55, "f20": 80},
    )
    book2 = fetch_stock_order_book("000001")
    assert book2 is not None
    assert book2.price == pytest.approx(12.56)

    # 3. Both East Money endpoints empty -> free fallback order book
    monkeypatch.setattr(em_client, "fetch_stock_quote_payload", lambda _sym: None)
    fallback = _sample_book(price=12.88, source="tencent_free")
    monkeypatch.setattr(em_client, "fallback_order_book", lambda _sym: fallback)
    book3 = fetch_stock_order_book("000001")
    assert book3 is fallback


def test_fetch_stock_quote_and_spot_price_use_fallback_when_eastmoney_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(em_client, "fetch_stock_quote_payload", lambda _sym: None)
    monkeypatch.setattr(
        em_client,
        "fallback_spot_quote",
        lambda _sym: {"code": "600519", "name": "贵州茅台", "price": 1520.0},
    )
    quote = fetch_stock_quote("600519")
    assert quote == {"code": "600519", "name": "贵州茅台", "price": 1520.0}
    assert fetch_spot_price("600519") == pytest.approx(1520.0)


def test_fetch_stock_daily_uses_fallback_on_transient_error_and_raises_when_both_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise EastMoneyTransientError("connection reset")

    expected = _sample_daily_rows(5)
    monkeypatch.setattr(em_client, "fallback_daily", lambda *_a, **_kw: expected)
    assert (
        fetch_stock_daily(
            "000001",
            start_date="20260101",
            end_date="20260110",
            fetch_json=_boom,
        )
        == expected
    )

    # When fallback also returns empty, the original transient error propagates.
    monkeypatch.setattr(em_client, "fallback_daily", lambda *_a, **_kw: [])
    with pytest.raises(EastMoneyTransientError):
        fetch_stock_daily(
            "000001",
            start_date="20260101",
            end_date="20260110",
            fetch_json=_boom,
        )


def test_fetch_stock_minute_uses_fallback_on_transient_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise EastMoneyTransientError("timeout")

    expected = _sample_minute_rows(6)
    monkeypatch.setattr(em_client, "fallback_minute", lambda *_a, **_kw: expected)

    rows = fetch_stock_minute(
        "000001",
        period="15",
        start_date="2026-03-01 09:30:00",
        end_date="2026-03-03 15:00:00",
        fetch_json=_boom,
    )
    assert rows == expected


# ── EastMoneySource public lifecycle & fallback chains ────────────────────────


def test_eastmoney_source_subscribe_validation_and_disconnect_calls_public_logout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logged_out: list[bool] = []
    monkeypatch.setattr(em_source, "logout_baostock", lambda: logged_out.append(True))

    src = EastMoneySource()
    src.connect()
    with pytest.raises(ValueError, match="Unsupported timeframe"):
        src.subscribe("000001", "2h")
    with pytest.raises(ValueError, match="A股代码无效"):
        src.subscribe("   ", "1d")

    src.subscribe("sh600519", "1d")
    src.disconnect()
    assert logged_out == [True]


def test_eastmoney_source_daily_chain_tencent_then_eastmoney_then_baostock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now_mono = [10_000.0]
    calls: list[str] = []
    monkeypatch.setattr(em_source, "get_kline_adjust", lambda: "qfq")

    # 1. Tencent succeeds first -> East Money & Baostock not called
    monkeypatch.setattr(
        em_source,
        "tencent_period",
        lambda *_a, **_kw: (calls.append("tencent") or _sample_daily_rows(20)),
    )
    monkeypatch.setattr(
        em_source,
        "fetch_stock_daily",
        lambda *_a, **_kw: (calls.append("eastmoney") or _sample_daily_rows(20)),
    )
    monkeypatch.setattr(
        em_source,
        "fetch_daily_history_baostock",
        lambda *_a, **_kw: (calls.append("baostock") or []),
    )

    src = EastMoneySource(
        kline_budget_s=2.0,
        baostock_budget_s=2.0,
        now_fn=lambda: _WEEKEND_CN,
        monotonic_fn=lambda: now_mono[0],
    )
    src.connect()
    src.subscribe("000001", "1d")
    bars = src.latest_snapshot(10)
    assert len(bars) == 10
    assert all(isinstance(b, KlineBar) for b in bars)
    assert calls == ["tencent"]

    # Cache hit on immediate second call (no extra fetches)
    cached = src.latest_snapshot(10)
    assert len(cached) == 10
    assert calls == ["tencent"]

    # 2. Advance past cache TTL; Tencent empty -> falls back to East Money
    now_mono[0] += 3600.0
    calls.clear()
    monkeypatch.setattr(em_source, "tencent_period", lambda *_a, **_kw: (calls.append("tencent") or []))
    bars2 = src.latest_snapshot(10)
    assert len(bars2) == 10
    assert calls == ["tencent", "eastmoney"]

    # 3. Tencent & East Money empty -> falls back to Baostock
    now_mono[0] += 3600.0
    calls.clear()
    monkeypatch.setattr(em_source, "fetch_stock_daily", lambda *_a, **_kw: (calls.append("eastmoney") or []))
    baostock_rows = [
        {
            "ts_open": int((datetime(2026, 1, 2) + timedelta(days=i)).timestamp() * 1000),
            "open": 10.0 + i,
            "high": 10.5 + i,
            "low": 9.8 + i,
            "close": 10.2 + i,
            "volume": 1000.0,
            "amount": 10000.0,
            "pct_chg": None,
        }
        for i in range(15)
    ]
    monkeypatch.setattr(
        em_source,
        "fetch_daily_history_baostock",
        lambda *_a, **_kw: (calls.append("baostock") or baostock_rows),
    )
    bars3 = src.latest_snapshot(10)
    assert len(bars3) == 10
    assert calls == ["tencent", "eastmoney", "baostock"]

    # 4. All three fail -> DataSourceTransientError
    now_mono[0] += 3600.0
    monkeypatch.setattr(em_source, "fetch_daily_history_baostock", lambda *_a, **_kw: [])
    with pytest.raises(DataSourceTransientError):
        src.latest_snapshot(10)


def test_eastmoney_source_4h_resamples_from_60m_minute_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _unexpected(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Unexpected fallback call when Tencent 60m succeeds")

    hourly = _sample_minute_rows(40, start=datetime(2026, 3, 2, 10, 30), step_minutes=60)
    monkeypatch.setattr(em_source, "tencent_minute", lambda *_a, **_kw: hourly)
    monkeypatch.setattr(em_source, "fetch_stock_minute", _unexpected)
    monkeypatch.setattr(em_source, "fetch_minute_history_baostock", _unexpected)

    src = EastMoneySource(
        kline_budget_s=2.0,
        now_fn=lambda: _WEEKEND_CN,
        monotonic_fn=lambda: 1000.0,
    )
    src.connect()
    src.subscribe("600519", "4h")
    bars = src.latest_snapshot(5)
    assert len(bars) >= 1
    assert all(isinstance(b, KlineBar) for b in bars)


def test_eastmoney_source_quote_timeout_trips_circuit_breaker_to_free_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now_mono = [1_000.0]
    monkeypatch.setattr(em_source, "get_kline_adjust", lambda: "qfq")

    release = threading.Event()
    done = threading.Event()
    em_book_calls = 0
    free_book_calls = 0

    def _slow_em_book(_sym: str) -> StockOrderBook | None:
        nonlocal em_book_calls
        try:
            em_book_calls += 1
            release.wait(timeout=2.0)
            return None
        finally:
            done.set()

    def _fast_free_book(_sym: str) -> StockOrderBook:
        nonlocal free_book_calls
        free_book_calls += 1
        return _sample_book(code="000001", price=13.50, source="tencent_free")

    monkeypatch.setattr(em_source, "fetch_stock_order_book", _slow_em_book)
    monkeypatch.setattr(em_source, "fallback_order_book", _fast_free_book)
    monkeypatch.setattr(em_source, "tencent_period", lambda *_a, **_kw: _sample_daily_rows(20))

    src = EastMoneySource(
        quote_budget_s=0.05,
        kline_budget_s=2.0,
        now_fn=lambda: _TRADING_SESSION_CN,
        monotonic_fn=lambda: now_mono[0],
    )
    src.connect()
    src.subscribe("000001", "1d")
    try:
        bars = src.latest_snapshot(10)
    finally:
        release.set()
        assert done.wait(timeout=2.0), "Timed-out quote worker thread did not exit cleanly"

    assert len(bars) == 10
    # First call timed out East Money once, tripped cooldown, and subsequent
    # same-snapshot order book call went straight to the free fallback.
    assert em_book_calls == 1
    assert free_book_calls >= 2
