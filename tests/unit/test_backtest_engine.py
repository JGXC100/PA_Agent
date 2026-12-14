"""Unit & integration tests for pa_agent.backtest (look-ahead invariance, T+1, limit locks, runner)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from pa_agent.ai.market_features import compute_simple_market_features
from pa_agent.ai.prompt_assembler import PromptAssembler
from pa_agent.backtest import (
    BacktestConfig,
    BacktestRunner,
    DecisionCacheStore,
    HistoricalSeries,
    OrderIntent,
    PrefilterRuleEngine,
    export_backtest_json,
    export_backtest_markdown,
    export_trades_csv,
    simulate_trade_lifecycle,
    slice_as_of,
    verify_no_lookahead_leakage,
)
from pa_agent.backtest.__main__ import build_arg_parser
from pa_agent.config.paths import PROMPT_DIR
from pa_agent.data.base import KlineBar, KlineFrame
from pa_agent.scanner import build_fast_scan_messages
from pa_agent.util.threading import CancelToken

_DAY_MS = 86_400_000
# 2024-01-02 00:00:00 UTC (trading day aligned)
_START_TS = 1_704_153_600_000


def _bar(
    day_idx: int,
    o: float,
    h: float,
    low: float,
    c: float,
    vol: float = 100_000.0,
    amount: float = 50_000_000.0,
) -> KlineBar:
    return KlineBar(
        seq=0,
        ts_open=float(_START_TS + day_idx * _DAY_MS),
        open=o,
        high=h,
        low=low,
        close=c,
        volume=vol,
        amount=amount,
        closed=True,
    )


def _make_multi_regime_series(symbol: str = "600519", n: int = 180) -> HistoricalSeries:
    bars: list[KlineBar] = []
    px = 50.0
    for i in range(n):
        if i < 110:
            # Steady uptrend
            o = px
            c = px + 0.55
            h = c + 0.25
            low = o - 0.20
            px = c
        elif i < 125:
            # Controlled pullback
            o = px
            c = px - 0.30
            h = o + 0.15
            low = c - 0.15
            px = c
        elif i < 160:
            # Second uptrend leg
            o = px
            c = px + 0.65
            h = c + 0.25
            low = o - 0.15
            px = c
        else:
            # Late decline
            o = px
            c = px - 0.50
            h = o + 0.20
            low = c - 0.25
            px = c
        bars.append(_bar(i, round(o, 3), round(h, 3), round(low, 3), round(c, 3)))
    return HistoricalSeries.from_bars(symbol, "1d", bars)


# ── Look-ahead leakage invariance tests ───────────────────────────────────────


def test_slice_as_of_and_prompts_have_zero_lookahead_leakage() -> None:
    """Mutating ALL bars after as_of_index (10x price, 100x volume) must produce
    byte-for-byte identical KlineFrame, indicators, features, fast prompt, and Stage 1 prompt."""
    series = _make_multi_regime_series("301047", n=160)
    as_of = 120
    assembler = PromptAssembler(PROMPT_DIR)

    # 1. Bars + recomputed EMA20/ATR14 + snapshot timestamp
    assert verify_no_lookahead_leakage(
        series,
        as_of,
        lambda f: (f.bars, f.indicators, f.snapshot_ts_local_ms),
        window_bars=60,
    )

    # 2. Deterministic market features
    assert verify_no_lookahead_leakage(
        series,
        as_of,
        lambda f: compute_simple_market_features(f),
        window_bars=60,
    )

    # 3. Single-stage fast scanner prompt
    assert verify_no_lookahead_leakage(
        series,
        as_of,
        lambda f: build_fast_scan_messages(f),
        window_bars=60,
    )

    # 4. Full Stage 1 V2 desktop prompt (system + user)
    assert verify_no_lookahead_leakage(
        series,
        as_of,
        lambda f: assembler.build_stage1(f),
        window_bars=60,
    )

    # Verify snapshot_ts_local_ms is pinned to historical bar, not wall clock
    frame = slice_as_of(series, as_of, window_bars=60)
    assert frame.snapshot_ts_local_ms == int(series.bars_asc[as_of].ts_open)
    assert frame.bars[0].ts_open == series.bars_asc[as_of].ts_open


# ── Conservative execution simulator tests ────────────────────────────────────


def test_ashare_t1_blocks_same_day_stop_exit_while_general_exits_same_bar() -> None:
    bars = [
        _bar(0, 10.0, 10.2, 9.9, 10.0),     # decision bar (idx 0)
        _bar(1, 10.0, 10.1, 9.2, 9.3),      # entry at 10.0, crashes below stop 9.5 SAME DAY!
        _bar(2, 9.1, 9.4, 9.0, 9.2),        # next trading day opens at 9.1
    ]
    series = HistoricalSeries.from_bars("600519", "1d", bars)
    intent = OrderIntent(
        symbol="600519",
        timeframe="1d",
        decision_bar_ts_ms=int(bars[0].ts_open),
        order_type="限价单",
        order_direction="做多",
        entry_price=10.0,
        stop_loss_price=9.5,
        take_profit_price=11.0,
    )

    ashare_cfg = BacktestConfig(market_rule="ashare", slippage_bps=0.0, commission_bps=0.0, stamp_duty_bps=0.0)
    out_cn = simulate_trade_lifecycle(series, 0, intent, equity=100_000.0, config=ashare_cfg)
    assert out_cn.filled and out_cn.trade is not None
    assert out_cn.trade.t1_blocked_exit is True
    assert out_cn.trade.exit_bar_ts_ms == int(bars[2].ts_open)
    assert out_cn.trade.exit_price == pytest.approx(9.1)

    gen_cfg = BacktestConfig(market_rule="general", slippage_bps=0.0, commission_bps=0.0, stamp_duty_bps=0.0)
    out_gen = simulate_trade_lifecycle(series, 0, intent, equity=100_000.0, config=gen_cfg)
    assert out_gen.filled and out_gen.trade is not None
    assert out_gen.trade.t1_blocked_exit is False
    assert out_gen.trade.exit_bar_ts_ms == int(bars[1].ts_open)
    assert out_gen.trade.exit_price == pytest.approx(9.5)


def test_ashare_limit_up_blocks_buy_and_limit_down_delays_stop_exit() -> None:
    # 600519 has 10% limit
    # Case 1: 一字涨停 on idx 1 blocks breakout buy; fills on idx 2 instead
    bars_up = [
        _bar(0, 10.0, 10.0, 9.8, 10.0),       # prev_close = 10.0
        _bar(1, 11.0, 11.0, 11.0, 11.0),      # 一字涨停 (+10%) -> cannot buy!
        _bar(2, 11.1, 11.6, 10.9, 11.5),      # opens tradable -> fills at open 11.1
        _bar(3, 11.5, 12.6, 11.4, 12.5),      # hits TP1 12.2
    ]
    series_up = HistoricalSeries.from_bars("600519", "1d", bars_up)
    intent_up = OrderIntent(
        symbol="600519",
        timeframe="1d",
        decision_bar_ts_ms=int(bars_up[0].ts_open),
        order_type="突破单",
        order_direction="做多",
        entry_price=10.2,
        stop_loss_price=9.5,
        take_profit_price=12.2,
    )
    cfg = BacktestConfig(market_rule="ashare", slippage_bps=0.0, commission_bps=0.0, stamp_duty_bps=0.0)
    out_up = simulate_trade_lifecycle(series_up, 0, intent_up, equity=100_000.0, config=cfg)
    assert out_up.filled and out_up.trade is not None
    assert out_up.trade.entry_bar_ts_ms == int(bars_up[2].ts_open)
    assert out_up.trade.entry_price == pytest.approx(11.1)

    # Case 2: 一字跌停 on idx 2 blocks stop-loss exit; exits on idx 3 open instead
    bars_dn = [
        _bar(0, 10.0, 10.1, 9.9, 10.0),
        _bar(1, 10.0, 10.2, 9.95, 10.0),      # enters at 10.0
        _bar(2, 9.0, 9.0, 9.0, 9.0),          # 一字跌停 (-10%) below stop 9.5 -> cannot sell!
        _bar(3, 8.6, 8.9, 8.5, 8.8),          # tradable next day -> forced exit at open 8.6
    ]
    series_dn = HistoricalSeries.from_bars("600519", "1d", bars_dn)
    intent_dn = OrderIntent(
        symbol="600519",
        timeframe="1d",
        decision_bar_ts_ms=int(bars_dn[0].ts_open),
        order_type="限价单",
        order_direction="做多",
        entry_price=10.0,
        stop_loss_price=9.5,
        take_profit_price=11.0,
    )
    out_dn = simulate_trade_lifecycle(series_dn, 0, intent_dn, equity=100_000.0, config=cfg)
    assert out_dn.filled and out_dn.trade is not None
    assert out_dn.trade.limit_delayed_bars == 1
    assert out_dn.trade.exit_bar_ts_ms == int(bars_dn[3].ts_open)
    assert out_dn.trade.exit_price == pytest.approx(8.6)


def test_same_bar_stop_and_tp_always_resolves_conservatively_to_stop() -> None:
    bars = [
        _bar(0, 10.0, 10.1, 9.9, 10.0),
        _bar(1, 10.0, 10.2, 9.9, 10.1),       # fills at 10.0
        _bar(2, 10.1, 11.5, 9.2, 11.2),       # touches BOTH stop (9.5) and TP1 (11.0)!
    ]
    series = HistoricalSeries.from_bars("ETHUSDT", "1d", bars)
    intent = OrderIntent(
        symbol="ETHUSDT",
        timeframe="1d",
        decision_bar_ts_ms=int(bars[0].ts_open),
        order_type="限价单",
        order_direction="做多",
        entry_price=10.0,
        stop_loss_price=9.5,
        take_profit_price=11.0,
    )
    cfg = BacktestConfig(market_rule="general", slippage_bps=0.0, commission_bps=0.0)
    out = simulate_trade_lifecycle(series, 0, intent, equity=100_000.0, config=cfg)
    assert out.filled and out.trade is not None
    assert out.trade.exit_reason == "stop_loss"
    assert out.trade.net_pnl < 0


def test_tp1_scale_out_and_tp2_runner() -> None:
    bars = [
        _bar(0, 10.0, 10.1, 9.9, 10.0),
        _bar(1, 10.0, 10.2, 9.9, 10.1),       # fills at 10.0
        _bar(2, 10.2, 11.2, 10.1, 11.0),      # hits TP1 (11.0), closes 50%, moves stop to BE (10.0)
        _bar(3, 11.0, 12.2, 10.9, 12.0),      # hits TP2 (12.0), closes remaining 50%
    ]
    series = HistoricalSeries.from_bars("600519", "1d", bars)
    intent = OrderIntent(
        symbol="600519",
        timeframe="1d",
        decision_bar_ts_ms=int(bars[0].ts_open),
        order_type="限价单",
        order_direction="做多",
        entry_price=10.0,
        stop_loss_price=9.5,
        take_profit_price=11.0,
        take_profit_price_2=12.0,
    )
    cfg = BacktestConfig(
        market_rule="ashare",
        tp1_scale_out_ratio=0.5,
        move_stop_to_be_at_tp1=True,
        slippage_bps=0.0,
        commission_bps=0.0,
        stamp_duty_bps=0.0,
    )
    out = simulate_trade_lifecycle(series, 0, intent, equity=100_000.0, config=cfg)
    assert out.filled and out.trade is not None
    assert out.trade.tp1_hit is True
    assert out.trade.exit_reason == "tp2"
    # Average exit of 50% @ 11.0 and 50% @ 12.0 = 11.5 (3.0R on 0.5 risk!)
    assert out.trade.exit_price == pytest.approx(11.5)
    assert out.trade.r_multiple == pytest.approx(3.0)


# ── Rolling runner, decision cache, budget cap, exports & CLI ─────────────────


def test_backtest_runner_cache_reuse_and_exports(tmp_path: Path) -> None:
    series = _make_multi_regime_series("600519", n=180)
    engine = PrefilterRuleEngine(min_score=65)
    cache_path = tmp_path / "bt_cache.jsonl"

    cfg = BacktestConfig(
        window_bars=60,
        warmup_bars=20,
        step_bars=5,
        market_rule="ashare",
        long_only=True,
    )
    runner1 = BacktestRunner(cache=DecisionCacheStore(cache_path))
    rep1 = runner1.run(series, engine, cfg)
    assert rep1.total_evaluations > 0
    assert rep1.filled_trades >= 1
    assert len(rep1.equity_curve) == rep1.filled_trades + 1
    assert len(rep1.cycle_attribution) >= 1

    # Re-run with a poisoned engine that raises if called -> cache serves 100% of decisions!
    class _ForbiddenEngine:
        @property
        def name(self) -> str:
            return engine.name

        def evaluate(self, frame: KlineFrame, *, cancel_token: CancelToken) -> OrderIntent:
            raise AssertionError("Should have hit DecisionCacheStore")

    runner2 = BacktestRunner(cache=DecisionCacheStore(cache_path))
    rep2 = runner2.run(
        series,
        _ForbiddenEngine(),
        BacktestConfig(
            window_bars=60,
            warmup_bars=20,
            step_bars=5,
            market_rule="ashare",
            long_only=True,
            commission_bps=10.0,  # re-simulating with higher fee costs 0 engine calls!
        ),
    )
    assert rep2.filled_trades == rep1.filled_trades
    assert rep2.final_equity < rep1.final_equity

    # Exports
    j_path = export_backtest_json(rep1, tmp_path / "out/report.json")
    c_path = export_trades_csv(rep1, tmp_path / "out/trades.csv")
    m_path = export_backtest_markdown(rep1, tmp_path / "out/report.md")
    assert json.loads(j_path.read_text(encoding="utf-8"))["filled_trades"] == rep1.filled_trades
    assert "600519" in c_path.read_text(encoding="utf-8-sig")
    assert "历史回测报告" in m_path.read_text(encoding="utf-8")


def test_backtest_runner_budget_circuit_breaker_and_cli_parser() -> None:
    series = _make_multi_regime_series("600519", n=140)
    calls = 0

    class _ExpensiveEngine:
        @property
        def name(self) -> str:
            return "expensive_mock"

        def evaluate(self, frame: KlineFrame, *, cancel_token: CancelToken) -> OrderIntent:
            nonlocal calls
            calls += 1
            return OrderIntent(
                symbol=frame.symbol,
                timeframe=frame.timeframe,
                decision_bar_ts_ms=int(frame.bars[0].ts_open),
                order_type="不下单",
                cost_cny=0.05,
            )

    runner = BacktestRunner()
    rep = runner.run(
        series,
        _ExpensiveEngine(),
        BacktestConfig(window_bars=60, warmup_bars=20, step_bars=1, max_budget_cny=0.12),
    )
    assert rep.budget_stopped is True
    assert calls == 3
    assert rep.total_ai_cost_cny == pytest.approx(0.15)

    parser = build_arg_parser()
    args = parser.parse_args(
        ["--symbol", "301047", "--tf", "1d", "--engine", "fast", "--step", "5", "--allow-short"]
    )
    assert args.symbol == "301047"
    assert args.engine == "fast"
    assert args.step == 5
    assert args.long_only is False


def test_backtest_runner_on_intent_captures_filled_and_expired_on_fresh_and_cached_runs(
    tmp_path: Path,
) -> None:
    """on_intent receives every evaluated OrderIntent (filled, expired, non-actionable) on fresh & cache hits."""
    series = _make_multi_regime_series("600519", n=90)
    cache_path = tmp_path / "signals_cache.jsonl"

    class _MixedIntentEngine:
        def __init__(self) -> None:
            self.calls = 0

        @property
        def name(self) -> str:
            return "mixed_test_engine"

        def evaluate(self, frame: KlineFrame, *, cancel_token: CancelToken) -> OrderIntent:
            _ = cancel_token
            self.calls += 1
            k1 = frame.bars[0]
            ts_ms = int(k1.ts_open)
            if self.calls == 1:
                # Actionable limit buy far below market -> will EXPIRE unfilled
                return OrderIntent(
                    symbol=frame.symbol,
                    timeframe=frame.timeframe,
                    decision_bar_ts_ms=ts_ms,
                    order_type="限价单",
                    order_direction="做多",
                    entry_price=round(k1.close * 0.5, 4),
                    stop_loss_price=round(k1.close * 0.45, 4),
                    take_profit_price=round(k1.close * 0.65, 4),
                    cycle_position="trading_range",
                    trade_confidence=72,
                    reasoning="far-limit-planned",
                )
            if self.calls == 2:
                # Actionable market buy -> will FILL
                return OrderIntent(
                    symbol=frame.symbol,
                    timeframe=frame.timeframe,
                    decision_bar_ts_ms=ts_ms,
                    order_type="市价单",
                    order_direction="做多",
                    entry_price=k1.close,
                    stop_loss_price=round(k1.close * 0.90, 4),
                    take_profit_price=round(k1.close * 1.03, 4),
                    cycle_position="normal_channel",
                    trade_confidence=85,
                    reasoning="market-fill",
                )
            return OrderIntent(
                symbol=frame.symbol,
                timeframe=frame.timeframe,
                decision_bar_ts_ms=ts_ms,
                order_type="不下单",
                reasoning="wait",
            )

    cfg = BacktestConfig(
        window_bars=50,
        warmup_bars=10,
        step_bars=3,
        market_rule="general",
        long_only=True,
        order_expiry_bars=2,
        max_hold_bars=5,
    )

    eng1 = _MixedIntentEngine()
    captured_fresh: list[tuple[int, OrderIntent, object]] = []
    rep1 = BacktestRunner(cache=DecisionCacheStore(cache_path)).run(
        series,
        eng1,
        cfg,
        on_intent=lambda idx, intent, outcome: captured_fresh.append((idx, intent, outcome)),
    )
    assert rep1.total_evaluations == len(captured_fresh)
    actionable_fresh = [row for row in captured_fresh if row[1].is_actionable]
    assert len(actionable_fresh) == 2
    assert actionable_fresh[0][2] is not None and getattr(actionable_fresh[0][2], "expired", False) is True
    assert actionable_fresh[1][2] is not None and getattr(actionable_fresh[1][2], "filled", False) is True
    assert all(not row[1].from_cache for row in actionable_fresh)

    # Re-run from cache with forbidden engine: on_intent must STILL capture both filled & expired signals!
    class _ForbiddenMixedEngine:
        @property
        def name(self) -> str:
            return "mixed_test_engine"

        def evaluate(self, frame: KlineFrame, *, cancel_token: CancelToken) -> OrderIntent:
            raise AssertionError("Expected 100% cache hit")

    captured_cached: list[tuple[int, OrderIntent, object]] = []
    rep2 = BacktestRunner(cache=DecisionCacheStore(cache_path)).run(
        series,
        _ForbiddenMixedEngine(),
        cfg,
        on_intent=lambda idx, intent, outcome: captured_cached.append((idx, intent, outcome)),
    )
    assert rep2.total_evaluations == len(captured_cached) == rep1.total_evaluations
    actionable_cached = [row for row in captured_cached if row[1].is_actionable]
    assert len(actionable_cached) == 2
    assert all(row[1].from_cache for row in actionable_cached)
    assert getattr(actionable_cached[0][2], "expired", False) is True
    assert getattr(actionable_cached[1][2], "filled", False) is True

