"""Typed domain models and configuration for look-ahead-free PA backtesting."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from pa_agent.data.snapshot import INDICATOR_WARMUP_BARS
from pa_agent.scanner.models import PricingPreset

MarketRule = Literal["ashare", "general"]
OrderKind = Literal["限价单", "突破单", "市价单", "不下单"]
OrderSide = Literal["做多", "做空"]
ExitReason = Literal["stop_loss", "tp1", "tp2", "breakeven", "max_hold", "end_of_data"]
BacktestEngineKind = Literal["prefilter", "fast", "deep"]


@dataclass(frozen=True)
class OrderIntent:
    """Normalized order proposal produced strictly from bars <= decision_bar_ts_ms."""

    symbol: str
    timeframe: str
    decision_bar_ts_ms: int
    order_type: OrderKind
    order_direction: OrderSide | None = None
    entry_price: float | None = None
    stop_loss_price: float | None = None
    take_profit_price: float | None = None
    take_profit_price_2: float | None = None
    cycle_position: str = "unknown"
    setup_type: str = "none"
    estimated_win_rate: int | None = None
    trade_confidence: int | None = None
    reasoning: str = ""
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_cny: float = 0.0
    from_cache: bool = False
    error: str = ""

    @property
    def is_actionable(self) -> bool:
        if self.error or self.order_type == "不下单":
            return False
        if self.order_direction not in ("做多", "做空"):
            return False
        if self.stop_loss_price is None or self.take_profit_price is None:
            return False
        return not (self.order_type in ("限价单", "突破单") and self.entry_price is None)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OrderIntent:
        raw_ot = str(data.get("order_type") or "不下单")
        ot: OrderKind = (
            raw_ot if raw_ot in ("限价单", "突破单", "市价单", "不下单") else "不下单"  # type: ignore[assignment]
        )
        raw_od = data.get("order_direction")
        od: OrderSide | None = (
            raw_od if raw_od in ("做多", "做空") else None
        )
        return cls(
            symbol=str(data.get("symbol") or ""),
            timeframe=str(data.get("timeframe") or ""),
            decision_bar_ts_ms=int(data.get("decision_bar_ts_ms") or 0),
            order_type=ot,
            order_direction=od,
            entry_price=_opt_float(data.get("entry_price")),
            stop_loss_price=_opt_float(data.get("stop_loss_price")),
            take_profit_price=_opt_float(data.get("take_profit_price")),
            take_profit_price_2=_opt_float(data.get("take_profit_price_2")),
            cycle_position=str(data.get("cycle_position") or "unknown"),
            setup_type=str(data.get("setup_type") or "none"),
            estimated_win_rate=_opt_int(data.get("estimated_win_rate")),
            trade_confidence=_opt_int(data.get("trade_confidence")),
            reasoning=str(data.get("reasoning") or ""),
            prompt_tokens=int(data.get("prompt_tokens") or 0),
            cached_prompt_tokens=int(data.get("cached_prompt_tokens") or 0),
            completion_tokens=int(data.get("completion_tokens") or 0),
            cost_cny=float(data.get("cost_cny") or 0.0),
            from_cache=bool(data.get("from_cache", False)),
            error=str(data.get("error") or ""),
        )


@dataclass(frozen=True)
class BacktestConfig:
    """Configuration for rolling look-ahead-free historical backtesting."""

    window_bars: int = 100
    warmup_bars: int = INDICATOR_WARMUP_BARS
    step_bars: int = 1
    market_rule: MarketRule = "ashare"
    long_only: bool = True
    order_expiry_bars: int = 3
    max_hold_bars: int = 20
    tp1_scale_out_ratio: float = 0.5
    move_stop_to_be_at_tp1: bool = True
    commission_bps: float = 3.0
    stamp_duty_bps: float = 5.0
    slippage_bps: float = 2.0
    initial_equity: float = 100_000.0
    risk_per_trade_pct: float = 0.01
    allow_overlapping_positions: bool = False
    stock_name: str = ""
    pricing_preset: PricingPreset = "deepseek_flash_offpeak"
    max_budget_cny: float | None = None


@dataclass(frozen=True)
class TradeRecord:
    """Complete execution audit record for one simulated trade."""

    symbol: str
    timeframe: str
    decision_bar_ts_ms: int
    entry_bar_ts_ms: int
    exit_bar_ts_ms: int
    order_type: OrderKind
    order_direction: OrderSide
    planned_entry: float
    entry_price: float
    stop_loss_price: float
    take_profit_price: float
    take_profit_price_2: float | None
    exit_price: float
    shares: float
    gross_pnl: float
    fees: float
    net_pnl: float
    r_multiple: float
    return_pct: float
    exit_reason: ExitReason
    tp1_hit: bool
    hold_bars: int
    cycle_position: str
    setup_type: str
    limit_delayed_bars: int = 0
    t1_blocked_exit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EquityPoint:
    """Equity and drawdown snapshot at one closed trade or end-of-run point."""

    ts_ms: int
    equity: float
    drawdown_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CycleAttribution:
    """Performance breakdown grouped by diagnosed market cycle."""

    cycle_position: str
    trades: int
    wins: int
    win_rate: float
    avg_r: float
    total_net_pnl: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BacktestReport:
    """Full backtest summary, trade ledger, equity curve, and cycle attribution."""

    symbol: str
    timeframe: str
    engine_name: str
    market_rule: MarketRule
    long_only: bool
    step_bars: int
    start_ts_ms: int
    end_ts_ms: int
    total_evaluations: int
    actionable_intents: int
    filled_trades: int
    expired_orders: int
    win_count: int
    loss_count: int
    win_rate: float
    profit_factor: float | None
    avg_r: float
    expectancy_r: float
    initial_equity: float
    final_equity: float
    total_return_pct: float
    max_drawdown_pct: float
    total_ai_cost_cny: float
    budget_stopped: bool
    trades: tuple[TradeRecord, ...] = ()
    equity_curve: tuple[EquityPoint, ...] = ()
    cycle_attribution: tuple[CycleAttribution, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "engine_name": self.engine_name,
            "market_rule": self.market_rule,
            "long_only": self.long_only,
            "step_bars": self.step_bars,
            "start_ts_ms": self.start_ts_ms,
            "end_ts_ms": self.end_ts_ms,
            "total_evaluations": self.total_evaluations,
            "actionable_intents": self.actionable_intents,
            "filled_trades": self.filled_trades,
            "expired_orders": self.expired_orders,
            "win_count": self.win_count,
            "loss_count": self.loss_count,
            "win_rate": round(self.win_rate, 6),
            "profit_factor": round(self.profit_factor, 4) if self.profit_factor is not None else None,
            "avg_r": round(self.avg_r, 4),
            "expectancy_r": round(self.expectancy_r, 4),
            "initial_equity": round(self.initial_equity, 2),
            "final_equity": round(self.final_equity, 2),
            "total_return_pct": round(self.total_return_pct, 4),
            "max_drawdown_pct": round(self.max_drawdown_pct, 4),
            "total_ai_cost_cny": round(self.total_ai_cost_cny, 6),
            "budget_stopped": self.budget_stopped,
            "trades": [t.to_dict() for t in self.trades],
            "equity_curve": [p.to_dict() for p in self.equity_curve],
            "cycle_attribution": [c.to_dict() for c in self.cycle_attribution],
        }


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _opt_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        return round(float(val))
    except (TypeError, ValueError):
        return None
