"""CLI entrypoint for look-ahead-free PA historical backtesting.

Examples
--------
Zero-token deterministic PA rule backtest (free, instant):
    python -m pa_agent.backtest --symbol 301047 --tf 1d --engine prefilter --bars 300

Weekly-rebalance single-stage AI backtest with decision cache:
    python -m pa_agent.backtest --symbol 301047 --tf 1d --engine fast --step 5 \\
        --bars 260 --cache logs/bt_301047.jsonl --out-dir logs/bt_out

Full two-stage AI backtest (strictly isolated, empty experience history):
    python -m pa_agent.backtest --symbol 301047 --tf 1d --engine deep --step 5 \\
        --bars 220 --max-budget-cny 10 --cache logs/bt_deep.jsonl --out-dir logs/bt_deep
"""
from __future__ import annotations

import argparse
import contextlib
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from pa_agent.ai.adjudicator import StageAdjudicator
from pa_agent.ai.prompt_assembler import PromptAssembler
from pa_agent.ai.provider import LLMClient, format_assistant_turn
from pa_agent.ai.router import route_strategy_files
from pa_agent.backtest.models import (
    BacktestConfig,
    BacktestEngineKind,
    MarketRule,
)
from pa_agent.backtest.runner import (
    BacktestDecisionEngine,
    BacktestRunner,
    DecisionCacheStore,
    FastScannerEngine,
    PrefilterRuleEngine,
    TwoStageBacktestEngine,
    export_backtest_json,
    export_backtest_markdown,
    export_trades_csv,
    make_fast_config_for_backtest,
)
from pa_agent.backtest.slicer import HistoricalSeries
from pa_agent.config.paths import PROMPT_DIR, SETTINGS_JSON_PATH
from pa_agent.config.settings import load_settings
from pa_agent.data.base import KlineFrame
from pa_agent.data.factory import DataSourceKind, create_data_source, normalize_data_source_kind
from pa_agent.orchestrator import TwoStageOrchestrator
from pa_agent.records.experience_reader import ExperienceReader
from pa_agent.records.pending_writer import PendingWriter
from pa_agent.records.schema import AnalysisRecord
from pa_agent.scanner.models import PRICING_PRESETS, PrefilterConfig, PricingPreset
from pa_agent.scanner.single_stage import SingleStageScanner
from pa_agent.util.threading import CancelToken


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pa_agent.backtest",
        description="Look-ahead-free rolling historical backtest engine for PA Agent.",
    )
    parser.add_argument("--symbol", required=True, help="Symbol to backtest (e.g. 301047, 600519).")
    parser.add_argument("--tf", "--timeframe", dest="timeframe", default="1d", help="Timeframe (default: 1d).")
    parser.add_argument("--source", default="akshare", help="DataSource kind (default: akshare).")
    parser.add_argument(
        "--engine",
        choices=("prefilter", "fast", "deep"),
        default="prefilter",
        help="Decision engine: prefilter (0-token), fast (single-stage AI), deep (2-stage AI).",
    )
    parser.add_argument("--bars", type=int, default=300, help="Total historical closed bars to fetch (default: 300).")
    parser.add_argument("--window", type=int, default=100, help="Lookback window per evaluation (default: 100).")
    parser.add_argument("--step", type=int, default=1, help="Evaluate every N bars (1=daily, 5=weekly; default: 1).")
    parser.add_argument(
        "--market-rule",
        choices=("ashare", "general"),
        default="ashare",
        help="Execution rule set: ashare (T+1 + limit locks + stamp duty) or general.",
    )
    dir_group = parser.add_mutually_exclusive_group()
    dir_group.add_argument("--long-only", dest="long_only", action="store_true", default=True)
    dir_group.add_argument("--allow-short", dest="long_only", action="store_false")

    parser.add_argument("--stance", default="balanced", help="AI decision stance (default: balanced).")
    parser.add_argument("--expiry-bars", type=int, default=3, help="Pending order expiry in future bars (default: 3).")
    parser.add_argument("--max-hold", type=int, default=20, help="Maximum holding bars (default: 20).")
    parser.add_argument("--initial-equity", type=float, default=100_000.0, help="Initial equity (default: 100000).")
    parser.add_argument("--risk-pct", type=float, default=0.01, help="Risk per trade fraction (default: 0.01).")
    parser.add_argument("--max-budget-cny", type=float, default=None, help="Hard CNY budget ceiling for AI calls.")
    parser.add_argument(
        "--pricing",
        choices=tuple(PRICING_PRESETS.keys()),
        default="deepseek_flash_offpeak",
        help="Pricing preset (default: deepseek_flash_offpeak).",
    )
    parser.add_argument("--cache", type=Path, default=None, help="JSONL decision cache path for free re-simulation.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory to export JSON/CSV/Markdown reports.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    engine_kind = cast(BacktestEngineKind, args.engine)
    market_rule = cast(MarketRule, args.market_rule)
    pricing = cast(PricingPreset, args.pricing)
    source_kind: DataSourceKind = normalize_data_source_kind(args.source)

    src = create_data_source(source_kind)
    try:
        src.connect()
        src.subscribe(args.symbol, args.timeframe)
        raw_bars = src.latest_snapshot(args.bars)
    finally:
        with contextlib.suppress(Exception):
            src.disconnect()

    series = HistoricalSeries.from_bars(args.symbol, args.timeframe, raw_bars)
    if len(series) <= args.window + 1:
        print(f"Not enough historical closed bars ({len(series)}) for window={args.window}.", file=sys.stderr)
        return 2

    config = BacktestConfig(
        window_bars=args.window,
        step_bars=args.step,
        market_rule=market_rule,
        long_only=args.long_only,
        order_expiry_bars=args.expiry_bars,
        max_hold_bars=args.max_hold,
        initial_equity=args.initial_equity,
        risk_per_trade_pct=args.risk_pct,
        pricing_preset=pricing,
        max_budget_cny=args.max_budget_cny,
    )

    tmp_dir_ctx: tempfile.TemporaryDirectory[str] | None = None
    engine: BacktestDecisionEngine
    if engine_kind == "prefilter":
        engine = PrefilterRuleEngine(prefilter_config=PrefilterConfig(long_only=args.long_only))
    else:
        settings = load_settings(SETTINGS_JSON_PATH)
        settings.general.decision_stance = args.stance
        client = LLMClient(settings.provider)
        if engine_kind == "fast":
            fast_cfg = make_fast_config_for_backtest(
                long_only=args.long_only,
                stance=args.stance,
                pricing=pricing,
            )
            engine = FastScannerEngine(
                SingleStageScanner(client, fast_cfg),
                prefilter_config=PrefilterConfig(long_only=args.long_only),
            )
        else:
            # Strict look-ahead isolation: empty experience dir & temp pending dir
            tmp_dir_ctx = tempfile.TemporaryDirectory(prefix="pa_bt_")
            tmp_root = Path(tmp_dir_ctx.name)
            empty_exp_dir = tmp_root / "exp_empty"
            empty_exp_dir.mkdir(parents=True, exist_ok=True)
            pending_dir = tmp_root / "pending"
            assembler = PromptAssembler(PROMPT_DIR, prompt_settings=settings.prompt)
            adjudicator = StageAdjudicator(
                settings.validation,
                format_assistant_turn=lambda c, r: format_assistant_turn(settings.provider, c, r),
            )
            orchestrator = TwoStageOrchestrator(
                client=client,
                assembler=assembler,
                router=route_strategy_files,
                adjudicator=adjudicator,
                pending_writer=PendingWriter(pending_dir, api_key=settings.provider.api_key),
                exp_reader=ExperienceReader(empty_exp_dir),
                settings=settings,
            )

            def _submit(frame: KlineFrame, ct: CancelToken) -> AnalysisRecord:
                return orchestrator.submit(
                    frame,
                    ct,
                    on_event=lambda _ev: None,
                    previous_record=None,
                )

            engine = TwoStageBacktestEngine(_submit, pricing_preset=pricing)

    cache = DecisionCacheStore(args.cache) if args.cache else None
    runner = BacktestRunner(cache=cache)
    try:
        report = runner.run(series, engine, config)
    finally:
        if tmp_dir_ctx is not None:
            tmp_dir_ctx.cleanup()

    if args.out_dir is not None:
        export_backtest_json(report, args.out_dir / "backtest_report.json")
        export_trades_csv(report, args.out_dir / "trades.csv")
        export_backtest_markdown(report, args.out_dir / "backtest_report.md")
        print(f"Backtest reports written to {args.out_dir}", file=sys.stderr)

    pf_str = f"{report.profit_factor:.2f}" if report.profit_factor is not None else "N/A"
    print(
        f"Backtest ({report.symbol} {report.timeframe} [{report.engine_name}]): "
        f"evals={report.total_evaluations}, trades={report.filled_trades}, "
        f"win_rate={report.win_rate * 100:.1f}%, PF={pf_str}, avg_R={report.avg_r:+.2f}, "
        f"return={report.total_return_pct:+.2f}%, maxDD={report.max_drawdown_pct:.2f}%, "
        f"AI_cost=¥{report.total_ai_cost_cny:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
