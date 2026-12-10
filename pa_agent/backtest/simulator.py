"""Conservative bar-by-bar trade execution simulator (A-share T+1 & limit locks)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from zoneinfo import ZoneInfo

from pa_agent.backtest.models import (
    BacktestConfig,
    ExitReason,
    OrderIntent,
    TradeRecord,
)
from pa_agent.backtest.slicer import HistoricalSeries
from pa_agent.data.ashare_limits import limit_bar_label
from pa_agent.data.base import KlineBar

_CN_TZ = ZoneInfo("Asia/Shanghai")


def _cn_trade_date(ts_open_ms: int) -> date:
    ts = ts_open_ms * 1000 if ts_open_ms < 1_000_000_000_000 else ts_open_ms
    return datetime.fromtimestamp(ts / 1000.0, tz=_CN_TZ).date()


@dataclass(frozen=True)
class SimulationOutcome:
    """Result of attempting to execute one ``OrderIntent`` on future bars."""

    filled: bool
    trade: TradeRecord | None = None
    exit_bar_index: int | None = None
    expired: bool = False


def _limit_flags(
    bar: KlineBar,
    prev_close: float | None,
    *,
    symbol: str,
    config: BacktestConfig,
) -> tuple[bool, bool]:
    """Return ``(is_locked_up, is_locked_down)`` under A-share rules."""
    if config.market_rule != "ashare":
        return False, False
    label = limit_bar_label(
        bar,
        prev_close=prev_close,
        symbol=symbol,
        stock_name=config.stock_name,
    )
    return label == "一字涨停", label == "一字跌停"


def _try_fill_entry(
    intent: OrderIntent,
    bar: KlineBar,
    *,
    is_locked_up: bool,
    is_locked_down: bool,
    slip: float,
) -> float | None:
    side = intent.order_direction
    ot = intent.order_type
    if side == "做多":
        if is_locked_up:
            return None
        if ot == "市价单":
            return bar.open * (1.0 + slip)
        assert intent.entry_price is not None
        ep = intent.entry_price
        if ot == "限价单":
            if bar.open <= ep:
                return bar.open
            if bar.low <= ep:
                return ep
            return None
        if ot == "突破单":
            if bar.open >= ep:
                return bar.open * (1.0 + slip)
            if bar.high >= ep:
                return ep * (1.0 + slip)
            return None
        return None

    if side == "做空":
        if is_locked_down:
            return None
        if ot == "市价单":
            return bar.open * (1.0 - slip)
        assert intent.entry_price is not None
        ep = intent.entry_price
        if ot == "限价单":
            if bar.open >= ep:
                return bar.open
            if bar.high >= ep:
                return ep
            return None
        if ot == "突破单":
            if bar.open <= ep:
                return bar.open * (1.0 - slip)
            if bar.low <= ep:
                return ep * (1.0 - slip)
            return None
        return None

    return None


def _compute_fees(
    *,
    entry_notional: float,
    exit_notional: float,
    is_long: bool,
    config: BacktestConfig,
) -> float:
    comm = (entry_notional + exit_notional) * (config.commission_bps / 10_000.0)
    stamp = (
        exit_notional * (config.stamp_duty_bps / 10_000.0)
        if (config.market_rule == "ashare" and is_long)
        else 0.0
    )
    return comm + stamp


def simulate_trade_lifecycle(
    series: HistoricalSeries,
    decision_idx: int,
    intent: OrderIntent,
    *,
    equity: float,
    config: BacktestConfig,
) -> SimulationOutcome:
    """Simulate one ``OrderIntent`` strictly on bars ``decision_idx + 1 .. N-1``.

    Conservative invariants:
    - Entry can NEVER occur on ``decision_idx`` (the bar whose close produced the decision).
    - Under ``market_rule == "ashare"``, long exits are blocked on the entry trading date
      (T+1), buys are blocked on ``一字涨停``, and sells are blocked on ``一字跌停``.
    - When both stop-loss and take-profit lie inside the same bar's range, stop-loss
      is ALWAYS evaluated first.
    """
    if not intent.is_actionable:
        return SimulationOutcome(filled=False, expired=False)
    if config.long_only and intent.order_direction == "做空":
        return SimulationOutcome(filled=False, expired=False)

    bars = series.bars_asc
    n_bars = len(bars)
    if decision_idx + 1 >= n_bars:
        return SimulationOutcome(filled=False, expired=True)

    assert intent.order_direction is not None
    assert intent.stop_loss_price is not None
    assert intent.take_profit_price is not None

    side = intent.order_direction
    is_long = side == "做多"
    stop_px = float(intent.stop_loss_price)
    tp1_px = float(intent.take_profit_price)
    tp2_px = float(intent.take_profit_price_2) if intent.take_profit_price_2 is not None else None
    slip = max(0.0, config.slippage_bps) / 10_000.0

    # ── Phase 1: Seek entry fill strictly on bars [decision_idx+1 .. expiry] ──
    last_entry_idx = min(n_bars - 1, decision_idx + max(1, config.order_expiry_bars))
    entry_idx: int | None = None
    entry_px: float | None = None
    for idx in range(decision_idx + 1, last_entry_idx + 1):
        prev_close = bars[idx - 1].close if idx > 0 else None
        locked_up, locked_down = _limit_flags(
            bars[idx], prev_close, symbol=series.symbol, config=config
        )
        fill = _try_fill_entry(
            intent,
            bars[idx],
            is_locked_up=locked_up,
            is_locked_down=locked_down,
            slip=slip,
        )
        if fill is not None and fill > 0.0:
            entry_idx = idx
            entry_px = fill
            break

    if entry_idx is None or entry_px is None:
        return SimulationOutcome(filled=False, expired=True)

    planned_entry = float(intent.entry_price) if intent.entry_price is not None else entry_px
    initial_risk_per_share = abs(entry_px - stop_px)
    if initial_risk_per_share <= 1e-9:
        initial_risk_per_share = max(entry_px * 0.005, 0.01)

    risk_budget = max(0.0, equity) * max(0.0001, config.risk_per_trade_pct)
    raw_shares = risk_budget / initial_risk_per_share
    max_shares = max(0.0, equity) / entry_px if entry_px > 0 else 0.0
    shares = min(raw_shares, max_shares)
    if shares <= 0.0:
        return SimulationOutcome(filled=False, expired=False)

    # ── Phase 2: Manage open position bar-by-bar ──────────────────────────────
    entry_day = _cn_trade_date(int(bars[entry_idx].ts_open))
    remaining_shares = shares
    realized_gross = 0.0
    realized_exit_notional = 0.0
    tp1_hit = False
    active_stop = stop_px
    limit_delayed_bars = 0
    t1_blocked_exit = False
    exit_reason: ExitReason = "end_of_data"
    exit_idx = entry_idx
    weighted_exit_num = 0.0
    weighted_exit_den = 0.0

    def _close_portion(qty: float, px: float) -> None:
        nonlocal remaining_shares, realized_gross, realized_exit_notional
        nonlocal weighted_exit_num, weighted_exit_den
        qty = min(qty, remaining_shares)
        if qty <= 0.0:
            return
        pnl = (px - entry_px) * qty if is_long else (entry_px - px) * qty
        realized_gross += pnl
        realized_exit_notional += px * qty
        weighted_exit_num += px * qty
        weighted_exit_den += qty
        remaining_shares -= qty

    for m in range(entry_idx, n_bars):
        bar = bars[m]
        prev_close = bars[m - 1].close if m > 0 else None
        locked_up, locked_down = _limit_flags(
            bar, prev_close, symbol=series.symbol, config=config
        )
        bar_day = _cn_trade_date(int(bar.ts_open))
        is_t1_blocked = (
            config.market_rule == "ashare"
            and is_long
            and bar_day == entry_day
        )

        # Check whether stop was breached even if T+1 blocks exit today
        stop_breached = (bar.low <= active_stop) if is_long else (bar.high >= active_stop)
        if is_t1_blocked:
            if stop_breached:
                t1_blocked_exit = True
            # Still cannot exit on entry day under A-share T+1
            if m == n_bars - 1:
                # End of dataset on entry day: mark-to-market at close
                _close_portion(remaining_shares, bar.close)
                exit_reason = "end_of_data"
                exit_idx = m
                break
            continue

        # On entry bar itself (general market without T+1), only check catastrophic stop
        # or normal stop-before-TP conservatively.
        cannot_exit_limit = (locked_down if is_long else locked_up)
        if cannot_exit_limit:
            if stop_breached or (m - entry_idx >= config.max_hold_bars) or (m == n_bars - 1):
                limit_delayed_bars += 1
            if m == n_bars - 1:
                _close_portion(remaining_shares, bar.close)
                exit_reason = "end_of_data"
                exit_idx = m
                break
            continue

        # 1) Stop-loss ALWAYS evaluated first on the bar (conservative ordering)
        if is_long:
            if bar.open <= active_stop:
                _close_portion(remaining_shares, bar.open * (1.0 - slip))
                exit_reason = "breakeven" if (tp1_hit and config.move_stop_to_be_at_tp1) else "stop_loss"
                exit_idx = m
                break
            if bar.low <= active_stop:
                _close_portion(remaining_shares, active_stop * (1.0 - slip))
                exit_reason = "breakeven" if (tp1_hit and config.move_stop_to_be_at_tp1) else "stop_loss"
                exit_idx = m
                break
        else:
            if bar.open >= active_stop:
                _close_portion(remaining_shares, bar.open * (1.0 + slip))
                exit_reason = "breakeven" if (tp1_hit and config.move_stop_to_be_at_tp1) else "stop_loss"
                exit_idx = m
                break
            if bar.high >= active_stop:
                _close_portion(remaining_shares, active_stop * (1.0 + slip))
                exit_reason = "breakeven" if (tp1_hit and config.move_stop_to_be_at_tp1) else "stop_loss"
                exit_idx = m
                break

        # 2) Take-profit 1 (only if stop was NOT hit on bar m)
        if not tp1_hit:
            tp1_touched = (bar.high >= tp1_px) if is_long else (bar.low <= tp1_px)
            if tp1_touched:
                fill_tp1 = (
                    max(bar.open, tp1_px) if is_long else min(bar.open, tp1_px)
                )
                tp1_hit = True
                if tp2_px is None or config.tp1_scale_out_ratio >= 0.999:
                    _close_portion(remaining_shares, fill_tp1)
                    exit_reason = "tp1"
                    exit_idx = m
                    break
                scale_qty = remaining_shares * max(0.0, min(1.0, config.tp1_scale_out_ratio))
                _close_portion(scale_qty, fill_tp1)
                if config.move_stop_to_be_at_tp1:
                    active_stop = entry_px
                # If gapped straight past TP2 on open, close runner at open; else hold to next bar
                if (is_long and bar.open >= tp2_px) or (not is_long and bar.open <= tp2_px):
                    _close_portion(remaining_shares, bar.open)
                    exit_reason = "tp2"
                    exit_idx = m
                    break
        elif tp2_px is not None:
            # 3) Take-profit 2 on runner
            tp2_touched = (bar.high >= tp2_px) if is_long else (bar.low <= tp2_px)
            if tp2_touched:
                fill_tp2 = (
                    max(bar.open, tp2_px) if is_long else min(bar.open, tp2_px)
                )
                _close_portion(remaining_shares, fill_tp2)
                exit_reason = "tp2"
                exit_idx = m
                break

        # 4) Max hold or end of dataset
        hold = m - entry_idx
        if hold >= config.max_hold_bars:
            px_out = bar.close * (1.0 - slip) if is_long else bar.close * (1.0 + slip)
            _close_portion(remaining_shares, px_out)
            exit_reason = "max_hold"
            exit_idx = m
            break
        if m == n_bars - 1:
            px_out = bar.close * (1.0 - slip) if is_long else bar.close * (1.0 + slip)
            _close_portion(remaining_shares, px_out)
            exit_reason = "end_of_data"
            exit_idx = m
            break

    entry_notional = entry_px * shares
    fees = _compute_fees(
        entry_notional=entry_notional,
        exit_notional=realized_exit_notional,
        is_long=is_long,
        config=config,
    )
    net_pnl = realized_gross - fees
    initial_risk_total = initial_risk_per_share * shares
    r_mult = net_pnl / initial_risk_total if initial_risk_total > 0 else 0.0
    ret_pct = (net_pnl / equity * 100.0) if equity > 0 else 0.0
    avg_exit = weighted_exit_num / weighted_exit_den if weighted_exit_den > 0 else entry_px

    trade = TradeRecord(
        symbol=series.symbol,
        timeframe=series.timeframe,
        decision_bar_ts_ms=intent.decision_bar_ts_ms,
        entry_bar_ts_ms=int(bars[entry_idx].ts_open),
        exit_bar_ts_ms=int(bars[exit_idx].ts_open),
        order_type=intent.order_type,
        order_direction=side,
        planned_entry=round(planned_entry, 4),
        entry_price=round(entry_px, 4),
        stop_loss_price=round(stop_px, 4),
        take_profit_price=round(tp1_px, 4),
        take_profit_price_2=round(tp2_px, 4) if tp2_px is not None else None,
        exit_price=round(avg_exit, 4),
        shares=round(shares, 4),
        gross_pnl=round(realized_gross, 4),
        fees=round(fees, 4),
        net_pnl=round(net_pnl, 4),
        r_multiple=round(r_mult, 4),
        return_pct=round(ret_pct, 4),
        exit_reason=exit_reason,
        tp1_hit=tp1_hit,
        hold_bars=exit_idx - entry_idx,
        cycle_position=intent.cycle_position,
        setup_type=intent.setup_type,
        limit_delayed_bars=limit_delayed_bars,
        t1_blocked_exit=t1_blocked_exit,
    )
    return SimulationOutcome(filled=True, trade=trade, exit_bar_index=exit_idx, expired=False)
