"""Pluggable rolling historical backtest runner, decision cache, and report exporters."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from pa_agent.ai.market_features import compute_simple_market_features
from pa_agent.backtest.models import (
    BacktestConfig,
    BacktestReport,
    CycleAttribution,
    EquityPoint,
    OrderIntent,
    OrderKind,
    OrderSide,
    TradeRecord,
)
from pa_agent.backtest.simulator import SimulationOutcome, simulate_trade_lifecycle
from pa_agent.backtest.slicer import HistoricalSeries, slice_as_of
from pa_agent.data.base import KlineFrame
from pa_agent.records.schema import AnalysisRecord
from pa_agent.scanner.funnel import deep_result_from_record
from pa_agent.scanner.models import FastScanConfig, PrefilterConfig, PricingPreset
from pa_agent.scanner.prefilter import evaluate_prefilter
from pa_agent.scanner.single_stage import SingleStageScanner
from pa_agent.util.threading import CancelToken

BacktestProgressCallback = Callable[[int, int, int], None]
BacktestIntentCallback = Callable[[int, OrderIntent, SimulationOutcome | None], None]


class BacktestDecisionEngine(Protocol):
    """Pluggable strategy interface receiving ONLY a strictly truncated ``KlineFrame``."""

    @property
    def name(self) -> str: ...

    def evaluate(
        self,
        frame: KlineFrame,
        *,
        cancel_token: CancelToken,
    ) -> OrderIntent: ...


class DecisionCacheStore:
    """Append-only JSONL cache for backtest decisions keyed by ``(engine, symbol, tf, ts)``."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._cache: dict[tuple[str, str, str, int], OrderIntent] = {}
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            lines = self._path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        for raw in lines:
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            eng = str(row.get("engine") or "")
            payload = row.get("intent")
            if not eng or not isinstance(payload, dict) or payload.get("error"):
                continue
            intent = OrderIntent.from_dict(payload)
            key = (eng, intent.symbol, intent.timeframe, intent.decision_bar_ts_ms)
            self._cache[key] = replace(intent, from_cache=True)

    def get(
        self,
        engine_name: str,
        symbol: str,
        timeframe: str,
        decision_bar_ts_ms: int,
    ) -> OrderIntent | None:
        return self._cache.get((engine_name, symbol, timeframe, decision_bar_ts_ms))

    def put(self, engine_name: str, intent: OrderIntent) -> None:
        if intent.error:
            return
        key = (engine_name, intent.symbol, intent.timeframe, intent.decision_bar_ts_ms)
        self._cache[key] = replace(intent, from_cache=True)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {"engine": engine_name, "intent": intent.to_dict()},
                    ensure_ascii=False,
                )
                + "\n"
            )
            fh.flush()


class PrefilterRuleEngine:
    """Zero-token deterministic PA rule baseline for instant offline backtesting."""

    def __init__(
        self,
        *,
        prefilter_config: PrefilterConfig | None = None,
        min_score: int = 70,
        rr_tp1: float = 1.5,
        rr_tp2: float = 2.5,
        stock_name: str = "",
    ) -> None:
        self._cfg = prefilter_config or PrefilterConfig(long_only=True)
        self._min_score = min_score
        self._rr_tp1 = rr_tp1
        self._rr_tp2 = rr_tp2
        self._stock_name = stock_name

    @property
    def name(self) -> str:
        return f"prefilter_rule_s{self._min_score}"

    def evaluate(
        self,
        frame: KlineFrame,
        *,
        cancel_token: CancelToken,
    ) -> OrderIntent:
        _ = cancel_token
        k1 = frame.bars[0]
        ts_ms = int(k1.ts_open)
        pf = evaluate_prefilter(frame, self._cfg, name=self._stock_name)
        if not pf.passed or pf.score < self._min_score:
            return OrderIntent(
                symbol=frame.symbol,
                timeframe=frame.timeframe,
                decision_bar_ts_ms=ts_ms,
                order_type="不下单",
                cycle_position="unknown",
                reasoning=pf.reject_reason or f"score={pf.score}<{self._min_score}",
            )

        atr1 = frame.indicators.atr14[0] if frame.indicators.atr14 else math.nan
        if not math.isfinite(atr1) or atr1 <= 0.0:
            atr1 = max(k1.high - k1.low, k1.close * 0.02)

        feats = compute_simple_market_features(frame)
        is_long = self._cfg.long_only or pf.direction != "bearish"
        if is_long:
            entry = k1.close
            stop = round(min(k1.low, k1.close - 1.2 * atr1), 4)
            risk = max(entry - stop, atr1 * 0.5)
            stop = round(entry - risk, 4)
            tp1 = round(entry + risk * self._rr_tp1, 4)
            tp2 = round(entry + risk * self._rr_tp2, 4)
            side: OrderSide = "做多"
            cycle = "normal_channel" if pf.direction == "bullish" else "trading_range"
            setup = feats.hl_count.bull_candidate if feats.hl_count.bull_candidate != "none" else "tr_boundary"
        else:
            entry = k1.close
            stop = round(max(k1.high, k1.close + 1.2 * atr1), 4)
            risk = max(stop - entry, atr1 * 0.5)
            stop = round(entry + risk, 4)
            tp1 = round(entry - risk * self._rr_tp1, 4)
            tp2 = round(entry - risk * self._rr_tp2, 4)
            side = "做空"
            cycle = "normal_channel"
            setup = feats.hl_count.bear_candidate if feats.hl_count.bear_candidate != "none" else "tr_boundary"

        return OrderIntent(
            symbol=frame.symbol,
            timeframe=frame.timeframe,
            decision_bar_ts_ms=ts_ms,
            order_type="限价单",
            order_direction=side,
            entry_price=round(entry, 4),
            stop_loss_price=stop,
            take_profit_price=tp1,
            take_profit_price_2=tp2,
            cycle_position=cycle,
            setup_type=setup,
            trade_confidence=pf.score,
            reasoning=",".join(pf.reasons),
        )


class FastScannerEngine:
    """Adapter running ``SingleStageScanner`` as a look-ahead-free backtest engine."""

    def __init__(
        self,
        scanner: SingleStageScanner,
        *,
        prefilter_config: PrefilterConfig | None = None,
        min_action_score: int = 65,
        stock_name: str = "",
    ) -> None:
        self._scanner = scanner
        self._pf_cfg = prefilter_config or PrefilterConfig(long_only=scanner.config.long_only)
        self._min_score = min_action_score
        self._stock_name = stock_name

    @property
    def name(self) -> str:
        return f"fast_scan_{self._scanner.config.decision_stance}"

    def evaluate(
        self,
        frame: KlineFrame,
        *,
        cancel_token: CancelToken,
    ) -> OrderIntent:
        ts_ms = int(frame.bars[0].ts_open)
        pf = evaluate_prefilter(frame, self._pf_cfg, name=self._stock_name)
        if not pf.passed:
            return OrderIntent(
                symbol=frame.symbol,
                timeframe=frame.timeframe,
                decision_bar_ts_ms=ts_ms,
                order_type="不下单",
                reasoning=f"prefilter_skip:{pf.reject_reason}",
            )

        res = self._scanner.scan_one(frame, prefilter=pf, cancel_token=cancel_token)
        if res.error:
            return OrderIntent(
                symbol=frame.symbol,
                timeframe=frame.timeframe,
                decision_bar_ts_ms=ts_ms,
                order_type="不下单",
                error=res.error,
            )

        has_prices = (
            res.action == "deep_dive"
            and res.score >= self._min_score
            and res.order_direction in ("做多", "做空")
            and res.entry_hint is not None
            and res.stop_hint is not None
            and res.tp1_hint is not None
        )
        side: OrderSide | None = (
            res.order_direction if res.order_direction in ("做多", "做空") else None  # type: ignore[assignment]
        )
        return OrderIntent(
            symbol=frame.symbol,
            timeframe=frame.timeframe,
            decision_bar_ts_ms=ts_ms,
            order_type="限价单" if has_prices else "不下单",
            order_direction=side if has_prices else None,
            entry_price=res.entry_hint if has_prices else None,
            stop_loss_price=res.stop_hint if has_prices else None,
            take_profit_price=res.tp1_hint if has_prices else None,
            take_profit_price_2=None,
            cycle_position=res.cycle_position,
            setup_type=res.setup_type,
            trade_confidence=res.score,
            reasoning=res.summary,
            prompt_tokens=res.prompt_tokens,
            cached_prompt_tokens=res.cached_prompt_tokens,
            completion_tokens=res.completion_tokens,
            cost_cny=res.cost_cny,
        )


class TwoStageBacktestEngine:
    """Adapter running a real ``TwoStageOrchestrator`` cleanly in isolation (no future history)."""

    def __init__(
        self,
        submit_fn: Callable[[KlineFrame, CancelToken], AnalysisRecord],
        *,
        pricing_preset: PricingPreset = "deepseek_flash_offpeak",
        tag: str = "two_stage_v2",
    ) -> None:
        self._submit = submit_fn
        self._pricing: PricingPreset = pricing_preset
        self._tag = tag

    @property
    def name(self) -> str:
        return self._tag

    def evaluate(
        self,
        frame: KlineFrame,
        *,
        cancel_token: CancelToken,
    ) -> OrderIntent:
        ts_ms = int(frame.bars[0].ts_open)
        record = self._submit(frame, cancel_token)
        deep = deep_result_from_record(
            record,
            last_bar_ts_ms=ts_ms,
            pricing_preset=self._pricing,
        )
        raw_ot = deep.order_type
        ot: OrderKind = (
            raw_ot if raw_ot in ("限价单", "突破单", "市价单", "不下单") else "不下单"  # type: ignore[assignment]
        )
        od: OrderSide | None = (
            deep.order_direction if deep.order_direction in ("做多", "做空") else None  # type: ignore[assignment]
        )
        return OrderIntent(
            symbol=frame.symbol,
            timeframe=frame.timeframe,
            decision_bar_ts_ms=ts_ms,
            order_type=ot,
            order_direction=od,
            entry_price=deep.entry_price,
            stop_loss_price=deep.stop_loss_price,
            take_profit_price=deep.take_profit_price,
            take_profit_price_2=deep.take_profit_price_2,
            cycle_position=deep.cycle_position,
            estimated_win_rate=deep.estimated_win_rate,
            trade_confidence=deep.trade_confidence,
            reasoning=deep.reasoning,
            prompt_tokens=deep.prompt_tokens,
            cached_prompt_tokens=deep.cached_prompt_tokens,
            completion_tokens=deep.completion_tokens,
            cost_cny=deep.cost_cny,
            error=deep.error,
        )


class BacktestRunner:
    """Walks a ``HistoricalSeries`` chronologically with strict look-ahead isolation."""

    def __init__(self, *, cache: DecisionCacheStore | None = None) -> None:
        self._cache = cache

    def run(
        self,
        series: HistoricalSeries,
        engine: BacktestDecisionEngine,
        config: BacktestConfig | None = None,
        *,
        start_index: int | None = None,
        end_index: int | None = None,
        cancel_token: CancelToken | None = None,
        on_progress: BacktestProgressCallback | None = None,
        on_intent: BacktestIntentCallback | None = None,
    ) -> BacktestReport:
        cfg = config or BacktestConfig()
        token = cancel_token or CancelToken()
        n = len(series)
        min_start = cfg.window_bars - 1
        if n <= min_start + 1:
            raise ValueError(
                f"HistoricalSeries too short ({n} bars) for window_bars={cfg.window_bars}"
            )

        default_start = min(n - 2, max(min_start, cfg.window_bars + cfg.warmup_bars - 1))
        lo = max(min_start, start_index if start_index is not None else default_start)
        hi = min(n - 2, end_index if end_index is not None else n - 2)
        step = max(1, cfg.step_bars)

        eval_indices = list(range(lo, hi + 1, step))
        equity = float(cfg.initial_equity)
        peak_equity = equity
        max_dd_pct = 0.0
        equity_curve: list[EquityPoint] = [
            EquityPoint(ts_ms=int(series.bars_asc[lo].ts_open), equity=round(equity, 2), drawdown_pct=0.0)
        ]

        trades: list[TradeRecord] = []
        total_evals = 0
        actionable_cnt = 0
        expired_cnt = 0
        total_ai_cost = 0.0
        budget_stopped = False
        locked_until_idx = -1

        for step_no, idx in enumerate(eval_indices, start=1):
            if token.is_set():
                break
            if not cfg.allow_overlapping_positions and idx < locked_until_idx:
                continue

            ts_ms = int(series.bars_asc[idx].ts_open)
            cached = (
                self._cache.get(engine.name, series.symbol, series.timeframe, ts_ms)
                if self._cache is not None
                else None
            )
            if cached is not None:
                intent = cached
            else:
                if cfg.max_budget_cny is not None and total_ai_cost >= cfg.max_budget_cny:
                    budget_stopped = True
                    break
                frame = slice_as_of(
                    series,
                    idx,
                    window_bars=cfg.window_bars,
                    warmup_bars=cfg.warmup_bars,
                )
                intent = engine.evaluate(frame, cancel_token=token)
                total_ai_cost += max(0.0, intent.cost_cny)
                if self._cache is not None and not intent.error:
                    self._cache.put(engine.name, intent)

            total_evals += 1
            if on_progress:
                on_progress(step_no, len(eval_indices), idx)

            if not intent.is_actionable:
                if on_intent is not None:
                    on_intent(idx, intent, None)
                continue
            if cfg.long_only and intent.order_direction == "做空":
                if on_intent is not None:
                    on_intent(idx, intent, None)
                continue

            actionable_cnt += 1
            outcome = simulate_trade_lifecycle(
                series,
                idx,
                intent,
                equity=equity,
                config=cfg,
            )
            if outcome.expired:
                expired_cnt += 1
            elif outcome.filled and outcome.trade is not None:
                tr = outcome.trade
                trades.append(tr)
                equity += tr.net_pnl
                if equity > peak_equity:
                    peak_equity = equity
                dd_pct = ((peak_equity - equity) / peak_equity * 100.0) if peak_equity > 0 else 0.0
                if dd_pct > max_dd_pct:
                    max_dd_pct = dd_pct
                equity_curve.append(
                    EquityPoint(
                        ts_ms=tr.exit_bar_ts_ms,
                        equity=round(equity, 2),
                        drawdown_pct=round(dd_pct, 4),
                    )
                )
                if not cfg.allow_overlapping_positions and outcome.exit_bar_index is not None:
                    locked_until_idx = outcome.exit_bar_index

            if on_intent is not None:
                on_intent(idx, intent, outcome)

        wins = [t for t in trades if t.net_pnl > 0.0]
        losses = [t for t in trades if t.net_pnl <= 0.0]
        n_trades = len(trades)
        win_rate = (len(wins) / n_trades) if n_trades else 0.0
        gross_win = sum(t.net_pnl for t in wins)
        gross_loss = abs(sum(t.net_pnl for t in losses))
        profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (math.inf if gross_win > 0 else None)
        avg_r = (sum(t.r_multiple for t in trades) / n_trades) if n_trades else 0.0
        avg_win_r = (sum(t.r_multiple for t in wins) / len(wins)) if wins else 0.0
        avg_loss_r = (abs(sum(t.r_multiple for t in losses)) / len(losses)) if losses else 0.0
        expectancy_r = win_rate * avg_win_r - (1.0 - win_rate) * avg_loss_r
        total_return_pct = ((equity - cfg.initial_equity) / cfg.initial_equity * 100.0) if cfg.initial_equity > 0 else 0.0

        # Group attribution by market cycle
        by_cycle: dict[str, list[TradeRecord]] = defaultdict(list)
        for tr in trades:
            by_cycle[tr.cycle_position].append(tr)
        attributions = tuple(
            CycleAttribution(
                cycle_position=cyc,
                trades=len(items),
                wins=sum(1 for x in items if x.net_pnl > 0.0),
                win_rate=round(sum(1 for x in items if x.net_pnl > 0.0) / len(items), 4),
                avg_r=round(sum(x.r_multiple for x in items) / len(items), 4),
                total_net_pnl=round(sum(x.net_pnl for x in items), 2),
            )
            for cyc, items in sorted(by_cycle.items(), key=lambda kv: len(kv[1]), reverse=True)
        )

        pf_clean: float | None = None
        if profit_factor is not None and math.isfinite(profit_factor):
            pf_clean = profit_factor

        return BacktestReport(
            symbol=series.symbol,
            timeframe=series.timeframe,
            engine_name=engine.name,
            market_rule=cfg.market_rule,
            long_only=cfg.long_only,
            step_bars=step,
            start_ts_ms=int(series.bars_asc[lo].ts_open),
            end_ts_ms=int(series.bars_asc[hi].ts_open),
            total_evaluations=total_evals,
            actionable_intents=actionable_cnt,
            filled_trades=n_trades,
            expired_orders=expired_cnt,
            win_count=len(wins),
            loss_count=len(losses),
            win_rate=win_rate,
            profit_factor=pf_clean,
            avg_r=avg_r,
            expectancy_r=expectancy_r,
            initial_equity=cfg.initial_equity,
            final_equity=equity,
            total_return_pct=total_return_pct,
            max_drawdown_pct=max_dd_pct,
            total_ai_cost_cny=total_ai_cost,
            budget_stopped=budget_stopped,
            trades=tuple(trades),
            equity_curve=tuple(equity_curve),
            cycle_attribution=attributions,
        )


def export_backtest_json(report: BacktestReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def export_trades_csv(report: BacktestReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "symbol",
        "timeframe",
        "decision_bar_ts_ms",
        "entry_bar_ts_ms",
        "exit_bar_ts_ms",
        "order_type",
        "order_direction",
        "planned_entry",
        "entry_price",
        "stop_loss_price",
        "take_profit_price",
        "take_profit_price_2",
        "exit_price",
        "shares",
        "gross_pnl",
        "fees",
        "net_pnl",
        "r_multiple",
        "return_pct",
        "exit_reason",
        "tp1_hit",
        "hold_bars",
        "cycle_position",
        "setup_type",
        "limit_delayed_bars",
        "t1_blocked_exit",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for tr in report.trades:
            writer.writerow(tr.to_dict())
    return path


def export_backtest_markdown(report: BacktestReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pf_txt = f"{report.profit_factor:.2f}" if report.profit_factor is not None else "N/A"
    lines = [
        f"# PA Agent 历史回测报告（{report.symbol} {report.timeframe} / {report.engine_name}）",
        "",
        f"- 市场规则：`{report.market_rule}` | 仅做多：`{report.long_only}` | 步长：每 {report.step_bars} 根评估 1 次",
        f"- 评估次数：{report.total_evaluations} | 有效信号：{report.actionable_intents} | 成交笔数：**{report.filled_trades}** | 过期挂单：{report.expired_orders}",
        f"- 胜率：**{report.win_rate * 100:.1f}%**（{report.win_count}胜 / {report.loss_count}负） | 盈亏比(PF)：**{pf_txt}** | 平均 R：**{report.avg_r:+.2f}R** | 期望 R：**{report.expectancy_r:+.2f}R**",
        f"- 净收益：**{report.total_return_pct:+.2f}%**（{report.initial_equity:,.0f} -> {report.final_equity:,.2f}） | 最大回撤：**{report.max_drawdown_pct:.2f}%** | AI 成本：¥{report.total_ai_cost_cny:.4f}",
        "",
        "## 按市场周期归因",
        "",
        "| 周期 | 笔数 | 胜场 | 胜率 | 平均 R | 净盈亏 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for attr in report.cycle_attribution:
        lines.append(
            f"| {attr.cycle_position} | {attr.trades} | {attr.wins} | {attr.win_rate * 100:.1f}% | {attr.avg_r:+.2f}R | {attr.total_net_pnl:+.2f} |"
        )
    if not report.cycle_attribution:
        lines.append("| (无成交) | 0 | 0 | 0.0% | 0.00R | 0.00 |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def make_fast_config_for_backtest(
    *,
    long_only: bool = True,
    stance: str = "balanced",
    pricing: PricingPreset = "deepseek_flash_offpeak",
) -> FastScanConfig:
    """Convenience builder for ``FastScannerEngine`` inside backtests."""
    return FastScanConfig(
        long_only=long_only,
        decision_stance=stance,
        pricing_preset=pricing,
    )
