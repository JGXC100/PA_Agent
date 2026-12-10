"""CLI entrypoint for single-symbol & whole-market PA scanning.

Examples
--------
Single-symbol fast scan:
    python -m pa_agent.scanner --symbol 301047 --tf 1d --mode fast

Single-symbol full two-stage deep analysis:
    python -m pa_agent.scanner --symbol 301047 --tf 1d --mode deep --save-records

Whole-market A-share Saturday funnel scan:
    python -m pa_agent.scanner --universe ashare --tf 1d --mode funnel \\
        --long-only --top-deep 100 --max-budget-cny 50 \\
        --checkpoint logs/scan_checkpoint.jsonl --out-dir logs/scan_out
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from pa_agent.ai.adjudicator import StageAdjudicator
from pa_agent.ai.prompt_assembler import PromptAssembler
from pa_agent.ai.provider import LLMClient, format_assistant_turn
from pa_agent.ai.router import route_strategy_files
from pa_agent.config.paths import (
    EXPERIENCE_DIR,
    PROMPT_DIR,
    RECORDS_PENDING_DIR,
    SETTINGS_JSON_PATH,
)
from pa_agent.config.settings import load_settings
from pa_agent.data.base import KlineFrame
from pa_agent.data.factory import DataSourceKind, normalize_data_source_kind
from pa_agent.orchestrator import TwoStageOrchestrator
from pa_agent.records.experience_reader import ExperienceReader
from pa_agent.records.pending_writer import PendingWriter
from pa_agent.records.schema import AnalysisRecord
from pa_agent.scanner.checkpoint import ScanCheckpointStore
from pa_agent.scanner.funnel import (
    DeepAnalyzer,
    MarketFunnelRunner,
    export_csv_report,
    export_json_report,
    export_markdown_report,
)
from pa_agent.scanner.models import (
    PRICING_PRESETS,
    FastScanConfig,
    FunnelConfig,
    PrefilterConfig,
    PricingPreset,
    ScanMode,
)
from pa_agent.scanner.single_stage import SingleStageScanner
from pa_agent.scanner.universe import (
    DataSourceFrameLoader,
    fetch_ashare_universe,
    load_symbols_from_file,
)
from pa_agent.util.threading import CancelToken


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pa_agent.scanner",
        description="PA Agent single-symbol / whole-market funnel scanner.",
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--symbol", help="Single symbol to scan (e.g. 301047, ETHUSDT).")
    target.add_argument("--symbols", help="Comma-separated symbol list (e.g. 301047,600519).")
    target.add_argument("--symbols-file", type=Path, help="Path to TXT/CSV symbol list.")
    target.add_argument(
        "--universe",
        choices=("ashare",),
        help="Built-in live market universe (e.g. ashare = full A-share stock list).",
    )

    parser.add_argument("--tf", "--timeframe", dest="timeframe", default="1d", help="Timeframe (default: 1d).")
    parser.add_argument(
        "--source",
        default="akshare",
        help="DataSource kind (akshare, ashare, tushare, tradingview, yfinance, mt5).",
    )
    parser.add_argument(
        "--mode",
        choices=("prefilter", "fast", "deep", "funnel"),
        default="funnel",
        help="Scan mode (default: funnel).",
    )
    parser.add_argument("--bars", type=int, default=100, help="Closed bars per symbol (default: 100).")
    parser.add_argument("--fast-bars", type=int, default=60, help="Bars rendered in fast scan prompt (default: 60).")
    parser.add_argument("--stance", default="balanced", help="Decision stance (conservative|balanced|aggressive|extreme_aggressive).")

    dir_group = parser.add_mutually_exclusive_group()
    dir_group.add_argument("--long-only", dest="long_only", action="store_true", default=True, help="Screen long setups only (default).")
    dir_group.add_argument("--allow-short", dest="long_only", action="store_false", help="Allow both long and short setups.")

    parser.add_argument("--min-avg-amount", type=float, default=0.0, help="Minimum 5-bar avg turnover amount (0 = disabled).")
    parser.add_argument("--include-st", action="store_true", help="Do not exclude ST/*ST symbols.")
    parser.add_argument("--skip-prefilter", action="store_true", help="Bypass zero-token prefilter.")
    parser.add_argument("--top-fast", type=int, default=None, help="Cap number of symbols sent to fast scan.")
    parser.add_argument("--top-deep", type=int, default=100, help="Cap number of candidates sent to deep 2-stage scan (default: 100).")
    parser.add_argument("--min-deep-score", type=int, default=65, help="Minimum fast scan score to enter deep stage (default: 65).")
    parser.add_argument("--concurrency", type=int, default=4, help="Concurrent fast-scan workers (default: 4).")
    parser.add_argument("--max-budget-cny", type=float, default=None, help="Hard CNY spend ceiling (circuit-breaker).")
    parser.add_argument(
        "--pricing",
        choices=tuple(PRICING_PRESETS.keys()),
        default="deepseek_flash_offpeak",
        help="Pricing preset for budget tracking (default: deepseek_flash_offpeak).",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="JSONL checkpoint path for resume.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for JSON/CSV/Markdown reports.")
    parser.add_argument(
        "--save-records",
        action="store_true",
        help="Persist deep two-stage AnalysisRecords into desktop records/pending/ for GUI review.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Truncate symbol list to first N symbols (useful for smoke runs).")
    return parser


def _resolve_symbols(args: argparse.Namespace) -> tuple[list[str], dict[str, str]]:
    if args.symbol:
        return [args.symbol.strip()], {}
    if args.symbols:
        syms = [s.strip() for s in args.symbols.split(",") if s.strip()]
        return syms, {}
    if args.symbols_file:
        return load_symbols_from_file(args.symbols_file)
    return fetch_ashare_universe()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    symbols, names = _resolve_symbols(args)
    if args.limit is not None and args.limit > 0:
        symbols = symbols[: args.limit]
    if not symbols:
        print("No symbols to scan.", file=sys.stderr)
        return 2

    mode = cast(ScanMode, args.mode)
    pricing = cast(PricingPreset, args.pricing)
    source_kind: DataSourceKind = normalize_data_source_kind(args.source)
    single_explicit = bool(args.symbol)
    skip_prefilter = bool(args.skip_prefilter or (single_explicit and mode in ("fast", "deep")))

    config = FunnelConfig(
        mode=mode,
        timeframe=args.timeframe,
        bars_limit=args.bars,
        prefilter=PrefilterConfig(
            long_only=args.long_only,
            exclude_st=not args.include_st,
            min_avg_amount_5d=args.min_avg_amount,
        ),
        fast=FastScanConfig(
            long_only=args.long_only,
            decision_stance=args.stance,
            max_bars=args.fast_bars,
            min_deep_score=args.min_deep_score,
            pricing_preset=pricing,
        ),
        skip_prefilter=skip_prefilter,
        top_fast=args.top_fast,
        top_deep=args.top_deep,
        min_deep_score=args.min_deep_score,
        concurrency=args.concurrency,
        max_budget_cny=args.max_budget_cny,
        pricing_preset=pricing,
    )

    fast_scanner: SingleStageScanner | None = None
    deep_analyzer: DeepAnalyzer | None = None
    tmp_dir_ctx: tempfile.TemporaryDirectory[str] | None = None

    if mode in ("fast", "deep", "funnel"):
        settings = load_settings(SETTINGS_JSON_PATH)
        settings.general.decision_stance = args.stance
        client = LLMClient(settings.provider)
        if mode in ("fast", "funnel"):
            fast_scanner = SingleStageScanner(client, config.fast)
        if mode in ("deep", "funnel"):
            if args.save_records:
                pending_dir = RECORDS_PENDING_DIR
            else:
                tmp_dir_ctx = tempfile.TemporaryDirectory(prefix="pa_scanner_")
                pending_dir = Path(tmp_dir_ctx.name)
            assembler = PromptAssembler(PROMPT_DIR, prompt_settings=settings.prompt)
            adjudicator = StageAdjudicator(
                settings.validation,
                format_assistant_turn=lambda c, r: format_assistant_turn(settings.provider, c, r),
            )
            pending_writer = PendingWriter(pending_dir, api_key=settings.provider.api_key)
            exp_reader = ExperienceReader(EXPERIENCE_DIR)
            orchestrator = TwoStageOrchestrator(
                client=client,
                assembler=assembler,
                router=route_strategy_files,
                adjudicator=adjudicator,
                pending_writer=pending_writer,
                exp_reader=exp_reader,
                settings=settings,
            )

            def _run_deep(frame: KlineFrame, cancel_token: CancelToken) -> AnalysisRecord:
                return orchestrator.submit(
                    frame,
                    cancel_token,
                    on_event=lambda _ev: None,
                )

            deep_analyzer = _run_deep

    loader = DataSourceFrameLoader(source_kind)
    checkpoint = ScanCheckpointStore(args.checkpoint) if args.checkpoint else None
    runner = MarketFunnelRunner(
        frame_loader=loader.load,
        fast_scanner=fast_scanner,
        deep_analyzer=deep_analyzer,
        checkpoint=checkpoint,
    )

    def _progress(stage: str, done: int, total: int, sym: str) -> None:
        if done == 1 or done == total or done % 25 == 0:
            print(f"[{stage}] {done}/{total} ({sym})", file=sys.stderr)

    try:
        summary = runner.run(
            symbols,
            config,
            names=names,
            on_progress=_progress,
        )
    finally:
        loader.close()
        if tmp_dir_ctx is not None:
            tmp_dir_ctx.cleanup()

    if args.out_dir is not None:
        out_dir: Path = args.out_dir
        export_json_report(summary, out_dir / "scan_summary.json")
        export_csv_report(summary, out_dir / "scan_results.csv")
        export_markdown_report(summary, out_dir / "scan_report.md")
        print(f"Reports written to {out_dir}", file=sys.stderr)

    print(
        f"Done ({summary.mode} {summary.timeframe}): total={summary.total_symbols}, "
        f"fetched={summary.fetched_count}, prefilter_passed={summary.prefilter_passed}, "
        f"fast={summary.fast_scanned} (cached={summary.fast_from_cache}), "
        f"deep={summary.deep_analyzed} (orders={summary.deep_actionable_orders}), "
        f"cost=¥{summary.total_cost_cny:.4f}"
        + (" [BUDGET_STOPPED]" if summary.budget_stopped else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
