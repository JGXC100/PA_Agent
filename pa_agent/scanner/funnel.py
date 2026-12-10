"""End-to-end single-symbol & whole-market funnel runner with budget & checkpointing."""
from __future__ import annotations

import csv
import json
import logging
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from pa_agent.ai.provider import AIUsage
from pa_agent.data.base import KlineFrame
from pa_agent.records.schema import AnalysisRecord
from pa_agent.scanner.checkpoint import ScanCheckpointStore
from pa_agent.scanner.models import (
    DeepScanResult,
    FastScanResult,
    FunnelConfig,
    FunnelItem,
    FunnelSummary,
    PrefilterResult,
    PricingPreset,
    resolve_pricing_rate,
)
from pa_agent.scanner.prefilter import evaluate_prefilter
from pa_agent.scanner.single_stage import SingleStageScanner
from pa_agent.util.threading import CancelToken

logger = logging.getLogger(__name__)

FrameLoader = Callable[[str, str, int], KlineFrame | None]
DeepAnalyzer = Callable[[KlineFrame, CancelToken], AnalysisRecord]
ProgressCallback = Callable[[str, int, int, str], None]


def deep_result_from_record(
    record: AnalysisRecord,
    *,
    last_bar_ts_ms: int,
    pricing_preset: PricingPreset = "deepseek_flash_offpeak",
) -> DeepScanResult:
    """Project a full ``AnalysisRecord`` from ``TwoStageOrchestrator`` into ``DeepScanResult``."""
    s1 = record.stage1_diagnosis or {}
    s2 = record.stage2_decision or {}
    raw_dec = s2.get("decision")
    dec: dict[str, Any] = raw_dec if isinstance(raw_dec, dict) else {}
    usage_dict = record.usage_total or {}
    prompt_tok = int(usage_dict.get("prompt_tokens") or 0)
    cached_tok = int(usage_dict.get("cached_prompt_tokens") or 0)
    comp_tok = int(usage_dict.get("completion_tokens") or 0)
    usage = AIUsage(
        prompt_tokens=prompt_tok,
        cached_prompt_tokens=cached_tok,
        completion_tokens=comp_tok,
        total_tokens=prompt_tok + comp_tok,
    )
    cost = resolve_pricing_rate(pricing_preset).cost_cny(usage)

    err_text = ""
    if record.exception:
        err_text = str(
            record.exception.get("message")
            or record.exception.get("type")
            or "deep_analysis_error"
        )

    def _f(v: Any) -> float | None:
        if v is None or v == "":
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    def _i(v: Any) -> int | None:
        if v is None or v == "":
            return None
        try:
            return round(float(v))
        except (TypeError, ValueError):
            return None

    return DeepScanResult(
        symbol=record.meta.symbol,
        timeframe=record.meta.timeframe,
        last_bar_ts_ms=last_bar_ts_ms,
        cycle_position=str(s1.get("cycle_position") or "unknown"),
        direction=str(s1.get("direction") or "neutral"),
        order_type=str(dec.get("order_type") or "不下单"),
        order_direction=dec.get("order_direction"),
        entry_price=_f(dec.get("entry_price")),
        stop_loss_price=_f(dec.get("stop_loss_price")),
        take_profit_price=_f(dec.get("take_profit_price")),
        take_profit_price_2=_f(dec.get("take_profit_price_2")),
        estimated_win_rate=_i(dec.get("estimated_win_rate")),
        trade_confidence=_i(dec.get("trade_confidence")),
        reasoning=str(dec.get("reasoning") or ""),
        record_id=record.record_id,
        prompt_tokens=prompt_tok,
        cached_prompt_tokens=cached_tok,
        completion_tokens=comp_tok,
        cost_cny=cost,
        from_cache=False,
        error=err_text,
    )


class _BudgetTracker:
    """Thread-safe cumulative CNY spend tracker with optional hard circuit-breaker."""

    def __init__(self, max_budget_cny: float | None) -> None:
        self._max = max_budget_cny
        self._spent = 0.0
        self._stopped = False
        self._lock = threading.Lock()

    def can_spend(self) -> bool:
        with self._lock:
            if self._max is None:
                return True
            if self._spent >= self._max:
                self._stopped = True
                return False
            return True

    def add(self, cost_cny: float) -> None:
        with self._lock:
            self._spent += max(0.0, cost_cny)
            if self._max is not None and self._spent >= self._max:
                self._stopped = True

    @property
    def spent(self) -> float:
        with self._lock:
            return self._spent

    @property
    def stopped(self) -> bool:
        with self._lock:
            return self._stopped


class MarketFunnelRunner:
    """Runs prefilter, fast single-stage scan, deep two-stage analysis, or full funnel.

    Works identically for 1 symbol (single request) or 4,000+ symbols (whole market).
    """

    def __init__(
        self,
        *,
        frame_loader: FrameLoader,
        fast_scanner: SingleStageScanner | None = None,
        deep_analyzer: DeepAnalyzer | None = None,
        checkpoint: ScanCheckpointStore | None = None,
    ) -> None:
        self._frame_loader = frame_loader
        self._fast_scanner = fast_scanner
        self._deep_analyzer = deep_analyzer
        self._checkpoint = checkpoint

    def run(
        self,
        symbols: Sequence[str],
        config: FunnelConfig,
        *,
        names: dict[str, str] | None = None,
        cancel_token: CancelToken | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> FunnelSummary:
        """Execute the configured scan mode across *symbols*."""
        token = cancel_token or CancelToken()
        name_map = names or {}
        budget = _BudgetTracker(config.max_budget_cny)
        clean_symbols = [s.strip() for s in symbols if s and s.strip()]

        # ── Layer 0: Fetch frames & zero-token prefilter ──────────────────────
        frames: dict[str, KlineFrame] = {}
        fetch_errors: dict[str, str] = {}
        prefilters: dict[str, PrefilterResult] = {}

        total = len(clean_symbols)
        for idx, sym in enumerate(clean_symbols, start=1):
            if token.is_set():
                break
            try:
                frame = self._frame_loader(sym, config.timeframe, config.bars_limit)
            except Exception as exc:
                fetch_errors[sym] = f"{type(exc).__name__}: {exc}"
                frame = None
            if frame is None:
                if sym not in fetch_errors:
                    fetch_errors[sym] = "no_data"
                if on_progress:
                    on_progress("fetch", idx, total, sym)
                continue
            frames[sym] = frame
            prefilters[sym] = evaluate_prefilter(
                frame,
                config.prefilter,
                name=name_map.get(sym, ""),
            )
            if on_progress:
                on_progress("prefilter", idx, total, sym)

        passed_symbols = [
            sym
            for sym in clean_symbols
            if sym in frames and (config.skip_prefilter or prefilters[sym].passed)
        ]
        passed_symbols.sort(
            key=lambda s: prefilters[s].score if s in prefilters else 0,
            reverse=True,
        )

        # ── Layer 1: Single-stage fast AI scan ────────────────────────────────
        fast_results: dict[str, FastScanResult] = {}
        if config.mode in ("fast", "funnel"):
            if self._fast_scanner is None:
                raise ValueError(f"fast_scanner is required for mode={config.mode!r}")
            fast_targets = (
                passed_symbols[: config.top_fast]
                if config.top_fast is not None and config.top_fast > 0
                else passed_symbols
            )
            fast_results = self._run_fast_stage(
                fast_targets,
                frames=frames,
                prefilters=prefilters,
                config=config,
                budget=budget,
                cancel_token=token,
                on_progress=on_progress,
            )

        # ── Layer 2: Full two-stage deep analysis ─────────────────────────────
        deep_results: dict[str, DeepScanResult] = {}
        if config.mode in ("deep", "funnel"):
            if self._deep_analyzer is None:
                raise ValueError(f"deep_analyzer is required for mode={config.mode!r}")
            if config.mode == "deep":
                deep_targets = passed_symbols
            else:
                candidates = [
                    sym
                    for sym, res in fast_results.items()
                    if not res.error
                    and res.action == "deep_dive"
                    and res.score >= config.min_deep_score
                ]
                candidates.sort(key=lambda s: fast_results[s].score, reverse=True)
                deep_targets = candidates[: max(0, config.top_deep)]

            deep_results = self._run_deep_stage(
                deep_targets,
                frames=frames,
                config=config,
                budget=budget,
                cancel_token=token,
                on_progress=on_progress,
            )

        # ── Aggregate & rank final items ──────────────────────────────────────
        items: list[FunnelItem] = []
        for sym in clean_symbols:
            items.append(
                FunnelItem(
                    symbol=sym,
                    timeframe=config.timeframe,
                    name=name_map.get(sym, ""),
                    prefilter=prefilters.get(sym),
                    fast=fast_results.get(sym),
                    deep=deep_results.get(sym),
                    fetch_error=fetch_errors.get(sym, ""),
                )
            )
        items.sort(key=_item_sort_key, reverse=True)

        total_prompt = 0
        total_cached = 0
        total_comp = 0
        total_cost = 0.0
        fast_cached = 0
        deep_cached = 0
        deep_orders = 0

        for res in fast_results.values():
            if res.from_cache:
                fast_cached += 1
            else:
                total_prompt += res.prompt_tokens
                total_cached += res.cached_prompt_tokens
                total_comp += res.completion_tokens
                total_cost += res.cost_cny

        for res_d in deep_results.values():
            if res_d.from_cache:
                deep_cached += 1
            else:
                total_prompt += res_d.prompt_tokens
                total_cached += res_d.cached_prompt_tokens
                total_comp += res_d.completion_tokens
                total_cost += res_d.cost_cny
            if not res_d.error and res_d.order_type != "不下单":
                deep_orders += 1

        return FunnelSummary(
            mode=config.mode,
            timeframe=config.timeframe,
            total_symbols=len(clean_symbols),
            fetched_count=len(frames),
            prefilter_passed=sum(1 for r in prefilters.values() if r.passed),
            fast_scanned=len(fast_results),
            fast_from_cache=fast_cached,
            deep_analyzed=len(deep_results),
            deep_from_cache=deep_cached,
            deep_actionable_orders=deep_orders,
            budget_stopped=budget.stopped,
            total_prompt_tokens=total_prompt,
            total_cached_prompt_tokens=total_cached,
            total_completion_tokens=total_comp,
            total_cost_cny=total_cost,
            items=tuple(items),
        )

    def _run_fast_stage(
        self,
        targets: list[str],
        *,
        frames: dict[str, KlineFrame],
        prefilters: dict[str, PrefilterResult],
        config: FunnelConfig,
        budget: _BudgetTracker,
        cancel_token: CancelToken,
        on_progress: ProgressCallback | None,
    ) -> dict[str, FastScanResult]:
        assert self._fast_scanner is not None
        scanner = self._fast_scanner
        results: dict[str, FastScanResult] = {}
        to_call: list[str] = []

        for sym in targets:
            frame = frames[sym]
            last_ts = int(frame.bars[0].ts_open) if frame.bars else 0
            cached = (
                self._checkpoint.get_fast(sym, config.timeframe, last_ts)
                if self._checkpoint is not None
                else None
            )
            if cached is not None:
                results[sym] = cached
            else:
                to_call.append(sym)

        total = len(targets)
        done = len(results)

        def _worker(sym: str) -> tuple[str, FastScanResult | None]:
            if cancel_token.is_set() or not budget.can_spend():
                return sym, None
            res = scanner.scan_one(
                frames[sym],
                prefilter=prefilters.get(sym),
                cancel_token=cancel_token,
            )
            if not res.error:
                budget.add(res.cost_cny)
                if self._checkpoint is not None:
                    self._checkpoint.put_fast(res)
            return sym, res

        workers = max(1, min(config.concurrency, len(to_call) or 1))
        if workers == 1:
            for sym in to_call:
                _, res = _worker(sym)
                if res is not None:
                    results[sym] = res
                    done += 1
                    if on_progress:
                        on_progress("fast", done, total, sym)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                fut_map = {pool.submit(_worker, sym): sym for sym in to_call}
                for fut in as_completed(fut_map):
                    sym, res = fut.result()
                    if res is not None:
                        results[sym] = res
                        done += 1
                        if on_progress:
                            on_progress("fast", done, total, sym)

        return results

    def _run_deep_stage(
        self,
        targets: list[str],
        *,
        frames: dict[str, KlineFrame],
        config: FunnelConfig,
        budget: _BudgetTracker,
        cancel_token: CancelToken,
        on_progress: ProgressCallback | None,
    ) -> dict[str, DeepScanResult]:
        assert self._deep_analyzer is not None
        analyzer = self._deep_analyzer
        results: dict[str, DeepScanResult] = {}
        total = len(targets)

        for idx, sym in enumerate(targets, start=1):
            if cancel_token.is_set():
                break
            frame = frames[sym]
            last_ts = int(frame.bars[0].ts_open) if frame.bars else 0
            cached = (
                self._checkpoint.get_deep(sym, config.timeframe, last_ts)
                if self._checkpoint is not None
                else None
            )
            if cached is not None:
                results[sym] = cached
                if on_progress:
                    on_progress("deep", idx, total, sym)
                continue

            if not budget.can_spend():
                break

            try:
                record = analyzer(frame, cancel_token)
                res = deep_result_from_record(
                    record,
                    last_bar_ts_ms=last_ts,
                    pricing_preset=config.pricing_preset,
                )
            except Exception as exc:
                res = DeepScanResult(
                    symbol=sym,
                    timeframe=config.timeframe,
                    last_bar_ts_ms=last_ts,
                    cycle_position="unknown",
                    direction="neutral",
                    order_type="不下单",
                    order_direction=None,
                    entry_price=None,
                    stop_loss_price=None,
                    take_profit_price=None,
                    take_profit_price_2=None,
                    estimated_win_rate=None,
                    trade_confidence=None,
                    reasoning="",
                    error=f"{type(exc).__name__}: {exc}",
                )

            results[sym] = res
            if not res.error:
                budget.add(res.cost_cny)
                if self._checkpoint is not None:
                    self._checkpoint.put_deep(res)
            if on_progress:
                on_progress("deep", idx, total, sym)

        return results


def _item_sort_key(item: FunnelItem) -> tuple[int, int, int, int]:
    deep_order = 1 if (item.deep and not item.deep.error and item.deep.order_type != "不下单") else 0
    deep_conf = (item.deep.trade_confidence or 0) if item.deep else 0
    fast_score = item.fast.score if item.fast else 0
    pre_score = item.prefilter.score if (item.prefilter and item.prefilter.passed) else -1
    return (deep_order, deep_conf, fast_score, pre_score)


def export_json_report(summary: FunnelSummary, path: Path) -> Path:
    """Write full structured scan summary JSON to *path*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(summary.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def export_csv_report(summary: FunnelSummary, path: Path) -> Path:
    """Write flat per-symbol CSV table for Excel / pandas screening."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "symbol",
        "name",
        "timeframe",
        "prefilter_passed",
        "prefilter_score",
        "prefilter_direction",
        "prefilter_reject",
        "fast_action",
        "fast_score",
        "fast_cycle",
        "fast_setup",
        "fast_entry",
        "fast_stop",
        "fast_tp1",
        "deep_order_type",
        "deep_direction",
        "deep_entry",
        "deep_stop",
        "deep_tp1",
        "deep_tp2",
        "deep_win_rate",
        "deep_confidence",
        "summary",
        "error",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for item in summary.items:
            p = item.prefilter
            f = item.fast
            d = item.deep
            err = item.fetch_error or (f.error if f else "") or (d.error if d else "")
            writer.writerow(
                {
                    "symbol": item.symbol,
                    "name": item.name,
                    "timeframe": item.timeframe,
                    "prefilter_passed": p.passed if p else False,
                    "prefilter_score": p.score if p else 0,
                    "prefilter_direction": p.direction if p else "",
                    "prefilter_reject": p.reject_reason if p else "",
                    "fast_action": f.action if f else "",
                    "fast_score": f.score if f else "",
                    "fast_cycle": f.cycle_position if f else "",
                    "fast_setup": f.setup_type if f else "",
                    "fast_entry": f.entry_hint if f else "",
                    "fast_stop": f.stop_hint if f else "",
                    "fast_tp1": f.tp1_hint if f else "",
                    "deep_order_type": d.order_type if d else "",
                    "deep_direction": d.order_direction if d else "",
                    "deep_entry": d.entry_price if d else "",
                    "deep_stop": d.stop_loss_price if d else "",
                    "deep_tp1": d.take_profit_price if d else "",
                    "deep_tp2": d.take_profit_price_2 if d else "",
                    "deep_win_rate": d.estimated_win_rate if d else "",
                    "deep_confidence": d.trade_confidence if d else "",
                    "summary": (d.reasoning if d and d.reasoning else (f.summary if f else "")),
                    "error": err,
                }
            )
    return path


def export_markdown_report(summary: FunnelSummary, path: Path, *, max_rows: int = 100) -> Path:
    """Write a concise human-readable Markdown screening report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# PA Agent 市场扫描报告（mode={summary.mode}, tf={summary.timeframe}）",
        "",
        f"- 扫描标的：{summary.total_symbols} | 成功拉取：{summary.fetched_count} | 零Token预筛通过：{summary.prefilter_passed}",
        f"- 单阶段快扫：{summary.fast_scanned}（缓存复用 {summary.fast_from_cache}） | 两阶段精析：{summary.deep_analyzed}（缓存复用 {summary.deep_from_cache}，可执行下单 **{summary.deep_actionable_orders}**）",
        f"- 本次实耗 Token：Prompt {summary.total_prompt_tokens:,}（Hit {summary.total_cached_prompt_tokens:,}）+ Output {summary.total_completion_tokens:,} | 估算费用：**¥{summary.total_cost_cny:.4f}**"
        + ("（触发预算熔断）" if summary.budget_stopped else ""),
        "",
        "| 代码 | 名称 | 预筛分 | 快扫动作/分 | 周期 | 精析结论 | 入场 | 止损 | TP1 | TP2 | 胜率 | 简评 |",
        "|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    shown = 0
    for item in summary.items:
        if shown >= max_rows:
            break
        if summary.mode == "funnel" and item.fast is None and item.deep is None:
            continue
        p_score = item.prefilter.score if item.prefilter else 0
        f_txt = f"{item.fast.action}/{item.fast.score}" if item.fast else "—"
        cycle = (
            item.deep.cycle_position
            if item.deep
            else (item.fast.cycle_position if item.fast else (item.prefilter.direction if item.prefilter else "—"))
        )
        d = item.deep
        order_txt = f"{d.order_type}({d.order_direction or '-'})" if d else "—"
        e_txt = str(d.entry_price) if (d and d.entry_price is not None) else (str(item.fast.entry_hint) if (item.fast and item.fast.entry_hint is not None) else "—")
        s_txt = str(d.stop_loss_price) if (d and d.stop_loss_price is not None) else (str(item.fast.stop_hint) if (item.fast and item.fast.stop_hint is not None) else "—")
        t1_txt = str(d.take_profit_price) if (d and d.take_profit_price is not None) else (str(item.fast.tp1_hint) if (item.fast and item.fast.tp1_hint is not None) else "—")
        t2_txt = str(d.take_profit_price_2) if (d and d.take_profit_price_2 is not None) else "—"
        wr_txt = f"{d.estimated_win_rate}%" if (d and d.estimated_win_rate is not None) else "—"
        note = (d.reasoning if (d and d.reasoning) else (item.fast.summary if item.fast else "")).replace("|", " ").replace("\n", " ")[:60]
        lines.append(
            f"| {item.symbol} | {item.name or '—'} | {p_score} | {f_txt} | {cycle} | {order_txt} | {e_txt} | {s_txt} | {t1_txt} | {t2_txt} | {wr_txt} | {note} |"
        )
        shown += 1

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
