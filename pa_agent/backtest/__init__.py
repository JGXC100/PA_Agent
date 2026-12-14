"""Look-ahead-free historical backtesting package for PA Agent."""
from __future__ import annotations

from pa_agent.backtest.models import (
    BacktestConfig,
    BacktestEngineKind,
    BacktestReport,
    CycleAttribution,
    EquityPoint,
    ExitReason,
    MarketRule,
    OrderIntent,
    OrderKind,
    OrderSide,
    TradeRecord,
)
from pa_agent.backtest.runner import (
    BacktestDecisionEngine,
    BacktestIntentCallback,
    BacktestProgressCallback,
    BacktestRunner,
    DecisionCacheStore,
    FastScannerEngine,
    PrefilterRuleEngine,
    TwoStageBacktestEngine,
    export_backtest_json,
    export_backtest_markdown,
    export_trades_csv,
)
from pa_agent.backtest.simulator import SimulationOutcome, simulate_trade_lifecycle
from pa_agent.backtest.slicer import (
    HistoricalSeries,
    mutate_future_bars,
    slice_as_of,
    verify_no_lookahead_leakage,
)

__all__ = [
    "BacktestConfig",
    "BacktestDecisionEngine",
    "BacktestEngineKind",
    "BacktestIntentCallback",
    "BacktestProgressCallback",
    "BacktestReport",
    "BacktestRunner",
    "CycleAttribution",
    "DecisionCacheStore",
    "EquityPoint",
    "ExitReason",
    "FastScannerEngine",
    "HistoricalSeries",
    "MarketRule",
    "OrderIntent",
    "OrderKind",
    "OrderSide",
    "PrefilterRuleEngine",
    "SimulationOutcome",
    "TradeRecord",
    "TwoStageBacktestEngine",
    "export_backtest_json",
    "export_backtest_markdown",
    "export_trades_csv",
    "mutate_future_bars",
    "simulate_trade_lifecycle",
    "slice_as_of",
    "verify_no_lookahead_leakage",
]
