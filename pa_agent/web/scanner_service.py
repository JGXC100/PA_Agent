"""Whole-market funnel scanner web service: job orchestration, SSE telemetry, resume & exports."""
from __future__ import annotations

import json
import logging
import re
import tempfile
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, cast

from pa_agent.ai.adjudicator import StageAdjudicator
from pa_agent.ai.prompt_assembler import PromptAssembler
from pa_agent.ai.provider import LLMClient, format_assistant_turn
from pa_agent.ai.router import route_strategy_files
from pa_agent.config.paths import (
    EXPERIENCE_DIR,
    PROMPT_DIR,
    RECORDS_PENDING_DIR,
    SCANNER_LOGS_DIR,
    SETTINGS_JSON_PATH,
)
from pa_agent.config.settings import Settings, load_settings, provider_api_key_configured
from pa_agent.data.base import KlineFrame
from pa_agent.data.factory import DataSourceKind
from pa_agent.orchestrator import TwoStageOrchestrator
from pa_agent.records.experience_reader import ExperienceReader
from pa_agent.records.pending_writer import PendingWriter
from pa_agent.records.schema import AnalysisRecord
from pa_agent.scanner import (
    DataSourceFrameLoader,
    DeepScanResult,
    FastScanConfig,
    FastScanResult,
    FunnelConfig,
    FunnelItem,
    FunnelSummary,
    MarketFunnelRunner,
    PrefilterConfig,
    PrefilterResult,
    PricingPreset,
    ScanCheckpointStore,
    ScanMode,
    SingleStageScanner,
    deep_result_from_record,
    evaluate_prefilter,
    export_csv_report,
    export_json_report,
    export_markdown_report,
    fetch_ashare_universe,
)
from pa_agent.util.threading import CancelToken
from pa_agent.util.timefmt import now_local_ms
from pa_agent.web.errors import WebAPIError, sanitize_error_text
from pa_agent.web.jobs import (
    TERMINAL_STATUSES,
    JobCancelledError,
    JobContext,
    JobManager,
    JobSnapshot,
)
from pa_agent.web.schemas import JobStatus, WebSourceKind
from pa_agent.web.store import StoredJobRecord, WebStore

logger = logging.getLogger(__name__)

TargetType = Literal["symbol", "symbols", "ashare_universe"]
DecisionStance = Literal["conservative", "balanced", "aggressive", "extreme_aggressive"]
ScannerExportFormat = Literal["csv", "md", "json"]
ScannerSortField = Literal[
    "rank",
    "score",
    "fast_score",
    "deep_confidence",
    "prefilter_score",
    "stage",
    "symbol",
]
SortDirection = Literal["asc", "desc"]
ItemStage = Literal["deep", "fast", "prefilter", "fetch_error"]

_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_VALID_WEB_SOURCES: frozenset[str] = frozenset(
    {"ashare", "tradingview", "akshare", "tushare", "eastmoney_futures", "yfinance"}
)
_SUPPORTED_TIMEFRAMES: frozenset[str] = frozenset(
    {"1m", "3m", "5m", "15m", "30m", "45m", "1h", "2h", "3h", "4h", "1d", "1w", "1M"}
)
_AKSHARE_TIMEFRAMES: frozenset[str] = frozenset({"1h", "4h", "1d"})


class FrameLoaderHandle(Protocol):
    """Public seam matching :class:`pa_agent.scanner.DataSourceFrameLoader`."""

    def load(self, symbol: str, timeframe: str, bars_limit: int) -> KlineFrame | None: ...

    def close(self) -> None: ...


class FastScannerProtocol(Protocol):
    """Public seam matching :class:`pa_agent.scanner.SingleStageScanner`."""

    @property
    def config(self) -> FastScanConfig: ...

    def scan_one(
        self,
        frame: KlineFrame,
        *,
        prefilter: PrefilterResult | None = None,
        cancel_token: CancelToken | None = None,
    ) -> FastScanResult: ...


DeepAnalyzerFn = Callable[[KlineFrame, CancelToken], AnalysisRecord]


@dataclass(frozen=True)
class ScannerJobRequest:
    """Normalized scanner job configuration accepted by :class:`ScannerService`."""

    target_type: TargetType = "symbol"
    symbols: tuple[str, ...] = ()
    source: WebSourceKind = "ashare"
    timeframe: str = "1d"
    mode: ScanMode = "funnel"
    bars_limit: int = 100
    fast_bars: int = 60
    decision_stance: DecisionStance = "balanced"
    long_only: bool = True
    exclude_st: bool = True
    skip_prefilter: bool | None = None
    min_avg_amount_5d: float = 0.0
    top_fast: int | None = None
    top_deep: int = 100
    min_deep_score: int = 65
    concurrency: int = 4
    max_budget_cny: float | None = None
    pricing_preset: PricingPreset = "deepseek_flash_offpeak"
    save_records: bool = False
    limit: int | None = None
    resume_job_id: str | None = None

    def to_params_dict(self, *, checkpoint_path: str | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "target_type": self.target_type,
            "symbols": list(self.symbols),
            "source": self.source,
            "timeframe": self.timeframe,
            "mode": self.mode,
            "bars_limit": self.bars_limit,
            "fast_bars": self.fast_bars,
            "decision_stance": self.decision_stance,
            "long_only": self.long_only,
            "exclude_st": self.exclude_st,
            "skip_prefilter": self.skip_prefilter,
            "min_avg_amount_5d": self.min_avg_amount_5d,
            "top_fast": self.top_fast,
            "top_deep": self.top_deep,
            "min_deep_score": self.min_deep_score,
            "concurrency": self.concurrency,
            "max_budget_cny": self.max_budget_cny,
            "pricing_preset": self.pricing_preset,
            "save_records": self.save_records,
            "limit": self.limit,
            "resume_job_id": self.resume_job_id,
        }
        if checkpoint_path:
            out["checkpoint_path"] = checkpoint_path
        return out


@dataclass
class _LiveRunState:
    """Thread-safe mutable telemetry captured while a scanner job is executing."""

    job_id: str
    mode: ScanMode
    source: WebSourceKind
    timeframe: str
    checkpoint_path: Path
    total_symbols: int = 0
    stage: str = "queued"
    done: int = 0
    stage_total: int = 0
    current_symbol: str = ""
    fetched_count: int = 0
    fetch_error_count: int = 0
    prefilter_passed: int = 0
    fast_scanned: int = 0
    fast_from_cache: int = 0
    deep_analyzed: int = 0
    deep_from_cache: int = 0
    actionable_count: int = 0
    budget_stopped: bool = False
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_cny: float = 0.0
    names: dict[str, str] = field(default_factory=dict)
    frames: dict[str, KlineFrame] = field(default_factory=dict)
    fetch_errors: dict[str, str] = field(default_factory=dict)
    prefilters: dict[str, PrefilterResult] = field(default_factory=dict)
    fast_results: dict[str, FastScanResult] = field(default_factory=dict)
    deep_results: dict[str, DeepScanResult] = field(default_factory=dict)
    symbol_order: list[str] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def progress_payload(self) -> dict[str, Any]:
        with self.lock:
            return {
                "stage": self.stage,
                "done": self.done,
                "total": self.stage_total,
                "current_symbol": self.current_symbol,
                "cost_cny": round(self.cost_cny, 6),
                "actionable_count": self.actionable_count,
                "total_tokens": self.total_tokens,
                "prompt_tokens": self.prompt_tokens,
                "cached_prompt_tokens": self.cached_prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_symbols": self.total_symbols,
                "fetched_count": self.fetched_count,
                "fetch_error_count": self.fetch_error_count,
                "prefilter_passed": self.prefilter_passed,
                "fast_scanned": self.fast_scanned,
                "fast_from_cache": self.fast_from_cache,
                "deep_analyzed": self.deep_analyzed,
                "deep_from_cache": self.deep_from_cache,
            }

    def summary_dict(self) -> dict[str, Any]:
        with self.lock:
            return {
                "mode": self.mode,
                "source": self.source,
                "timeframe": self.timeframe,
                "total_symbols": self.total_symbols,
                "fetched_count": self.fetched_count,
                "fetch_error_count": self.fetch_error_count,
                "prefilter_passed": self.prefilter_passed,
                "fast_scanned": self.fast_scanned,
                "fast_from_cache": self.fast_from_cache,
                "deep_analyzed": self.deep_analyzed,
                "deep_from_cache": self.deep_from_cache,
                "deep_actionable_orders": self.actionable_count,
                "budget_stopped": self.budget_stopped,
                "total_prompt_tokens": self.prompt_tokens,
                "total_cached_prompt_tokens": self.cached_prompt_tokens,
                "total_completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
                "total_cost_cny": round(self.cost_cny, 6),
                "checkpoint_path": str(self.checkpoint_path),
                "can_resume": self.checkpoint_path.is_file(),
            }

    def snapshot_items(self) -> list[FunnelItem]:
        with self.lock:
            order = list(self.symbol_order)
            out: list[FunnelItem] = []
            for sym in order:
                if (
                    sym not in self.prefilters
                    and sym not in self.fast_results
                    and sym not in self.deep_results
                    and sym not in self.fetch_errors
                ):
                    continue
                out.append(
                    FunnelItem(
                        symbol=sym,
                        timeframe=self.timeframe,
                        name=self.names.get(sym, ""),
                        prefilter=self.prefilters.get(sym),
                        fast=self.fast_results.get(sym),
                        deep=self.deep_results.get(sym),
                        fetch_error=self.fetch_errors.get(sym, ""),
                    )
                )
            return out


def _validate_job_id(job_id: str) -> str:
    cleaned = (job_id or "").strip()
    if not cleaned or not _SAFE_JOB_ID_RE.match(cleaned):
        raise WebAPIError(400, "invalid_job_id", f"无效的任务 ID: {job_id!r}")
    return cleaned


def _dedup_symbols(symbols: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in symbols:
        sym = raw.strip()
        if sym and sym not in seen:
            seen.add(sym)
            out.append(sym)
    return tuple(out)


def _prefilter_from_dict(data: dict[str, Any]) -> PrefilterResult:
    reasons = data.get("reasons") or ()
    return PrefilterResult(
        symbol=str(data.get("symbol") or ""),
        timeframe=str(data.get("timeframe") or ""),
        passed=bool(data.get("passed", False)),
        score=int(data.get("score") or 0),
        direction=str(data.get("direction") or "neutral"),
        always_in=str(data.get("always_in") or "neutral"),
        zone=str(data.get("zone") or "unknown"),
        swing_structure=str(data.get("swing_structure") or "unknown"),
        bar_count=int(data.get("bar_count") or 0),
        last_bar_ts_ms=int(data.get("last_bar_ts_ms") or 0),
        last_close=float(data.get("last_close") or 0.0),
        avg_amount_5d=float(data.get("avg_amount_5d") or 0.0),
        reasons=tuple(str(r) for r in reasons if r),
        reject_reason=str(data.get("reject_reason") or ""),
        name=str(data.get("name") or ""),
    )


def funnel_summary_from_dict(data: dict[str, Any]) -> FunnelSummary:
    """Reconstruct a :class:`FunnelSummary` from a serialized JSON artifact."""
    raw_items = data.get("items") or []
    items: list[FunnelItem] = []
    for raw in raw_items:
        if not isinstance(raw, dict):
            continue
        p_raw = raw.get("prefilter")
        f_raw = raw.get("fast")
        d_raw = raw.get("deep")
        items.append(
            FunnelItem(
                symbol=str(raw.get("symbol") or ""),
                timeframe=str(raw.get("timeframe") or data.get("timeframe") or "1d"),
                name=str(raw.get("name") or ""),
                prefilter=_prefilter_from_dict(p_raw) if isinstance(p_raw, dict) else None,
                fast=FastScanResult.from_dict(f_raw) if isinstance(f_raw, dict) else None,
                deep=DeepScanResult.from_dict(d_raw) if isinstance(d_raw, dict) else None,
                fetch_error=str(raw.get("fetch_error") or ""),
            )
        )

    raw_mode = str(data.get("mode") or "funnel")
    mode: ScanMode = (
        cast(ScanMode, raw_mode)
        if raw_mode in ("prefilter", "fast", "deep", "funnel")
        else "funnel"
    )
    return FunnelSummary(
        mode=mode,
        timeframe=str(data.get("timeframe") or "1d"),
        total_symbols=int(data.get("total_symbols") or len(items)),
        fetched_count=int(data.get("fetched_count") or 0),
        prefilter_passed=int(data.get("prefilter_passed") or 0),
        fast_scanned=int(data.get("fast_scanned") or 0),
        fast_from_cache=int(data.get("fast_from_cache") or 0),
        deep_analyzed=int(data.get("deep_analyzed") or 0),
        deep_from_cache=int(data.get("deep_from_cache") or 0),
        deep_actionable_orders=int(data.get("deep_actionable_orders") or 0),
        budget_stopped=bool(data.get("budget_stopped", False)),
        total_prompt_tokens=int(data.get("total_prompt_tokens") or 0),
        total_cached_prompt_tokens=int(data.get("total_cached_prompt_tokens") or 0),
        total_completion_tokens=int(data.get("total_completion_tokens") or 0),
        total_cost_cny=float(data.get("total_cost_cny") or 0.0),
        items=tuple(items),
    )


def _item_stage(item: FunnelItem) -> ItemStage:
    if item.fetch_error:
        return "fetch_error"
    if item.deep is not None:
        return "deep"
    if item.fast is not None:
        return "fast"
    return "prefilter"


def _item_stage_rank(item: FunnelItem) -> int:
    if item.fetch_error:
        return -1
    if item.deep is not None:
        return 4 if (not item.deep.error and item.deep.order_type != "不下单") else 3
    if item.fast is not None:
        return 2
    if item.prefilter is not None and item.prefilter.passed:
        return 1
    return 0


def _item_effective_score(item: FunnelItem) -> int:
    if item.deep is not None and item.deep.trade_confidence is not None:
        return int(item.deep.trade_confidence)
    if item.fast is not None:
        return int(item.fast.score)
    if item.prefilter is not None:
        return int(item.prefilter.score)
    return 0


def _item_effective_direction(item: FunnelItem) -> str:
    if item.deep is not None:
        if item.deep.order_direction:
            return item.deep.order_direction
        if item.deep.direction:
            return item.deep.direction
    if item.fast is not None:
        if item.fast.order_direction:
            return item.fast.order_direction
        if item.fast.direction:
            return item.fast.direction
    if item.prefilter is not None:
        return item.prefilter.direction
    return "neutral"


def _item_effective_action(item: FunnelItem) -> str:
    if item.deep is not None and not item.deep.error and item.deep.order_type != "不下单":
        return "actionable"
    if item.fast is not None:
        return item.fast.action
    if item.prefilter is not None:
        return "passed" if item.prefilter.passed else "rejected"
    return "fetch_error" if item.fetch_error else "pending"


def _item_effective_order_type(item: FunnelItem) -> str:
    if item.deep is not None:
        return item.deep.order_type
    return ""


def _item_rank_key(item: FunnelItem) -> tuple[int, int, int, int]:
    deep_order = 1 if (item.deep and not item.deep.error and item.deep.order_type != "不下单") else 0
    deep_conf = (item.deep.trade_confidence or 0) if item.deep else 0
    fast_score = item.fast.score if item.fast else 0
    pre_score = item.prefilter.score if (item.prefilter and item.prefilter.passed) else -1
    return (deep_order, deep_conf, fast_score, pre_score)


def _direction_matches(item: FunnelItem, target: str) -> bool:
    norm = target.strip().lower()
    if not norm or norm == "all":
        return True

    long_aliases = {"bullish", "bull", "long", "做多"}
    short_aliases = {"bearish", "bear", "short", "做空"}
    neutral_aliases = {"neutral", "震荡", "中性"}

    candidates = [
        _item_effective_direction(item).strip().lower(),
        (item.deep.direction if item.deep else "").strip().lower(),
        (item.deep.order_direction or "" if item.deep else "").strip().lower(),
        (item.fast.direction if item.fast else "").strip().lower(),
        (item.fast.order_direction or "" if item.fast else "").strip().lower(),
        (item.prefilter.direction if item.prefilter else "").strip().lower(),
    ]
    non_empty = [c for c in candidates if c]
    if norm in long_aliases:
        return any(c in long_aliases for c in non_empty)
    if norm in short_aliases:
        return any(c in short_aliases for c in non_empty)
    if norm in neutral_aliases:
        return _item_effective_direction(item).strip().lower() in neutral_aliases
    return norm in non_empty


def _action_matches(item: FunnelItem, target: str) -> bool:
    norm = target.strip().lower()
    if not norm or norm == "all":
        return True
    if norm == "actionable":
        return bool(
            (item.deep is not None and not item.deep.error and item.deep.order_type != "不下单")
            or (item.fast is not None and not item.fast.error and item.fast.action == "deep_dive")
        )
    if norm in ("deep_dive", "watch", "skip"):
        return item.fast is not None and item.fast.action == norm
    if norm == "passed":
        return item.prefilter is not None and item.prefilter.passed
    if norm == "rejected":
        return item.prefilter is not None and not item.prefilter.passed
    if norm == "fetch_error":
        return bool(item.fetch_error)
    return _item_effective_action(item).lower() == norm


def _order_type_matches(item: FunnelItem, target: str) -> bool:
    norm = target.strip()
    if not norm or norm.lower() == "all":
        return True
    if norm.lower() == "actionable":
        return item.deep is not None and not item.deep.error and item.deep.order_type != "不下单"
    return item.deep is not None and item.deep.order_type == norm


def _serialize_item(item: FunnelItem) -> dict[str, Any]:
    raw = item.to_dict()
    raw["stage"] = _item_stage(item)
    raw["effective_score"] = _item_effective_score(item)
    raw["effective_direction"] = _item_effective_direction(item)
    raw["effective_action"] = _item_effective_action(item)
    raw["effective_order_type"] = _item_effective_order_type(item)
    return raw


def _summary_to_web_dict(
    summary: FunnelSummary,
    *,
    source: WebSourceKind,
    checkpoint_path: Path,
) -> dict[str, Any]:
    fetch_errors = sum(1 for item in summary.items if item.fetch_error)
    total_tokens = summary.total_prompt_tokens + summary.total_completion_tokens
    return {
        "mode": summary.mode,
        "source": source,
        "timeframe": summary.timeframe,
        "total_symbols": summary.total_symbols,
        "fetched_count": summary.fetched_count,
        "fetch_error_count": fetch_errors,
        "prefilter_passed": summary.prefilter_passed,
        "fast_scanned": summary.fast_scanned,
        "fast_from_cache": summary.fast_from_cache,
        "deep_analyzed": summary.deep_analyzed,
        "deep_from_cache": summary.deep_from_cache,
        "deep_actionable_orders": summary.deep_actionable_orders,
        "budget_stopped": summary.budget_stopped,
        "total_prompt_tokens": summary.total_prompt_tokens,
        "total_cached_prompt_tokens": summary.total_cached_prompt_tokens,
        "total_completion_tokens": summary.total_completion_tokens,
        "total_tokens": total_tokens,
        "total_cost_cny": round(summary.total_cost_cny, 6),
        "checkpoint_path": str(checkpoint_path),
        "can_resume": checkpoint_path.is_file(),
    }


class _TelemetryCheckpoint:
    """Thin proxy over :class:`ScanCheckpointStore` emitting live cache-hit telemetry."""

    def __init__(
        self,
        inner: ScanCheckpointStore,
        state: _LiveRunState,
        ctx: JobContext,
    ) -> None:
        self._inner = inner
        self._state = state
        self._ctx = ctx

    @property
    def path(self) -> Path:
        return self._inner.path

    def get_fast(
        self,
        symbol: str,
        timeframe: str,
        last_bar_ts_ms: int,
    ) -> FastScanResult | None:
        cached = self._inner.get_fast(symbol, timeframe, last_bar_ts_ms)
        if cached is not None:
            with self._state.lock:
                self._state.fast_results[symbol] = cached
                self._state.fast_scanned += 1
                self._state.fast_from_cache += 1
                cost = round(self._state.cost_cny, 6)
                tokens = self._state.total_tokens
                actionable = self._state.actionable_count
                name = self._state.names.get(symbol, "")
            self._ctx.emit(
                "item_completed",
                {
                    "stage": "fast",
                    "symbol": symbol,
                    "name": name,
                    "from_cache": True,
                    "fast": cached.to_dict(),
                    "cost_cny": cost,
                    "total_tokens": tokens,
                    "actionable_count": actionable,
                },
            )
        return cached

    def get_deep(
        self,
        symbol: str,
        timeframe: str,
        last_bar_ts_ms: int,
    ) -> DeepScanResult | None:
        cached = self._inner.get_deep(symbol, timeframe, last_bar_ts_ms)
        if cached is not None:
            with self._state.lock:
                self._state.deep_results[symbol] = cached
                self._state.deep_analyzed += 1
                self._state.deep_from_cache += 1
                if not cached.error and cached.order_type != "不下单":
                    self._state.actionable_count += 1
                cost = round(self._state.cost_cny, 6)
                tokens = self._state.total_tokens
                actionable = self._state.actionable_count
                name = self._state.names.get(symbol, "")
            self._ctx.emit(
                "item_completed",
                {
                    "stage": "deep",
                    "symbol": symbol,
                    "name": name,
                    "from_cache": True,
                    "deep": cached.to_dict(),
                    "cost_cny": cost,
                    "total_tokens": tokens,
                    "actionable_count": actionable,
                },
            )
        return cached

    def put_fast(self, result: FastScanResult) -> None:
        self._inner.put_fast(result)

    def put_deep(self, result: DeepScanResult) -> None:
        self._inner.put_deep(result)


class _TelemetryFastScanner:
    """Thin proxy over :class:`SingleStageScanner` tracking live cost, tokens & SSE items."""

    def __init__(
        self,
        inner: FastScannerProtocol,
        state: _LiveRunState,
        ctx: JobContext,
        secrets: tuple[str, ...],
    ) -> None:
        self._inner = inner
        self._state = state
        self._ctx = ctx
        self._secrets = secrets

    @property
    def config(self) -> FastScanConfig:
        return self._inner.config

    def scan_one(
        self,
        frame: KlineFrame,
        *,
        prefilter: PrefilterResult | None = None,
        cancel_token: CancelToken | None = None,
    ) -> FastScanResult:
        res = self._inner.scan_one(
            frame,
            prefilter=prefilter,
            cancel_token=cancel_token,
        )
        if res.error and self._secrets:
            masked_err = sanitize_error_text(res.error, secrets=self._secrets)
            if masked_err != res.error:
                res = FastScanResult.from_dict({**res.to_dict(), "error": masked_err})

        with self._state.lock:
            self._state.fast_results[res.symbol] = res
            self._state.fast_scanned += 1
            if not res.error and not res.from_cache:
                self._state.cost_cny += max(0.0, res.cost_cny)
                self._state.prompt_tokens += max(0, res.prompt_tokens)
                self._state.cached_prompt_tokens += max(0, res.cached_prompt_tokens)
                self._state.completion_tokens += max(0, res.completion_tokens)
            cost = round(self._state.cost_cny, 6)
            tokens = self._state.total_tokens
            actionable = self._state.actionable_count
            name = self._state.names.get(res.symbol, "")

        self._ctx.emit(
            "item_completed",
            {
                "stage": "fast",
                "symbol": res.symbol,
                "name": name,
                "from_cache": res.from_cache,
                "fast": res.to_dict(),
                "prefilter": prefilter.to_dict() if prefilter is not None else None,
                "cost_cny": cost,
                "total_tokens": tokens,
                "actionable_count": actionable,
            },
        )
        return res


class ScannerService:
    """Web service orchestrating whole-market funnel scans, checkpoints, and exports."""

    def __init__(
        self,
        *,
        job_manager: JobManager,
        store: WebStore,
        logs_dir: Path = SCANNER_LOGS_DIR,
        records_pending_dir: Path = RECORDS_PENDING_DIR,
        settings_loader: Callable[[], Settings] | None = None,
        universe_loader: Callable[[], tuple[list[str], dict[str, str]]] | None = None,
        frame_loader_factory: Callable[[DataSourceKind], FrameLoaderHandle] | None = None,
        fast_scanner_factory: Callable[[Settings, FastScanConfig], FastScannerProtocol]
        | None = None,
        deep_analyzer_factory: Callable[[Settings, Path], DeepAnalyzerFn] | None = None,
    ) -> None:
        self._job_manager = job_manager
        self._store = store
        self._logs_dir = Path(logs_dir)
        self._records_pending_dir = Path(records_pending_dir)
        self._settings_loader = settings_loader or (lambda: load_settings(SETTINGS_JSON_PATH))
        self._universe_loader = universe_loader or fetch_ashare_universe
        self._frame_loader_factory = frame_loader_factory
        self._fast_scanner_factory = fast_scanner_factory
        self._deep_analyzer_factory = deep_analyzer_factory
        self._live_states: dict[str, _LiveRunState] = {}
        self._live_lock = threading.Lock()
        self._reconcile_orphaned_jobs()

    def _reconcile_orphaned_jobs(self) -> None:
        """Mark interrupted pre-restart running/queued scanner jobs as cancelled."""
        for stored in self._store.list_jobs(kind="scanner", limit=200):
            if stored.status in ("queued", "running") and self._job_manager.get_job(
                stored.job_id
            ) is None:
                ckpt = self._resolve_checkpoint_path_for_record(stored)
                updated_summary = dict(stored.summary)
                updated_summary["interrupted"] = True
                updated_summary["checkpoint_path"] = str(ckpt)
                updated_summary["can_resume"] = ckpt.is_file()
                self._store.upsert_job(
                    job_id=stored.job_id,
                    kind="scanner",
                    status="cancelled",
                    summary=updated_summary,
                )

    def _resolve_checkpoint_path_for_record(self, stored: StoredJobRecord) -> Path:
        raw_ckpt = stored.summary.get("checkpoint_path") or stored.params.get("checkpoint_path")
        if isinstance(raw_ckpt, str) and raw_ckpt.strip():
            candidate = Path(raw_ckpt)
            try:
                resolved_dir = self._logs_dir.resolve()
                resolved_cand = candidate.resolve()
                if resolved_dir in resolved_cand.parents:
                    return resolved_cand
            except OSError:
                pass
        return self._logs_dir / f"{stored.job_id}.checkpoint.jsonl"

    def _validate_request(self, req: ScannerJobRequest) -> None:
        if req.source not in _VALID_WEB_SOURCES:
            raise WebAPIError(
                400,
                "invalid_source",
                f"不支持的 Web 数据源: {req.source!r}",
            )
        tf = req.timeframe.strip()
        if tf not in _SUPPORTED_TIMEFRAMES:
            raise WebAPIError(
                400,
                "invalid_timeframe",
                f"不支持的周期: {req.timeframe!r}",
            )
        if req.source == "akshare" and tf not in _AKSHARE_TIMEFRAMES:
            raise WebAPIError(
                400,
                "invalid_timeframe",
                f"akshare 数据源仅支持周期 {sorted(_AKSHARE_TIMEFRAMES)}, 不支持 {tf!r}; 请使用 ashare。",
            )
        if req.target_type in ("symbol", "symbols") and not req.symbols:
            raise WebAPIError(
                400,
                "invalid_symbols",
                "请至少提供一个标的代码。",
            )
        if req.target_type == "symbol" and len(req.symbols) > 1:
            raise WebAPIError(
                400,
                "invalid_symbols",
                "单股扫描模式仅允许传入 1 个标的, 多标的请选择 symbols 模式。",
            )

    def _resolve_resume_checkpoint(self, resume_job_id: str) -> tuple[Path, StoredJobRecord | None]:
        safe_id = _validate_job_id(resume_job_id)
        live = self._job_manager.get_job(safe_id)
        if live is not None and not live.is_terminal:
            raise WebAPIError(
                409,
                "job_still_running",
                f"任务 {safe_id} 仍在运行中, 请先取消后再续扫。",
            )

        prior = self._store.get_job(safe_id)
        if prior is not None and prior.kind != "scanner":
            raise WebAPIError(
                400,
                "invalid_resume_job",
                f"任务 {safe_id} 不是批扫任务, 无法续扫。",
            )
        ckpt_path = (
            self._resolve_checkpoint_path_for_record(prior)
            if prior is not None
            else (self._logs_dir / f"{safe_id}.checkpoint.jsonl")
        )
        if prior is None and not ckpt_path.is_file():
            raise WebAPIError(
                404,
                "resume_job_not_found",
                f"未找到可续扫的历史批扫任务或断点文件: {safe_id}",
            )
        return ckpt_path, prior

    def resolve_request_with_resume_defaults(
        self,
        raw_payload: dict[str, Any],
        explicit_fields: set[str],
    ) -> ScannerJobRequest:
        """Merge omitted fields from ``resume_job_id`` when a caller sends a partial resume payload."""
        merged = dict(raw_payload)
        resume_id = merged.get("resume_job_id")
        if isinstance(resume_id, str) and resume_id.strip():
            safe_id = _validate_job_id(resume_id)
            prior = self._store.get_job(safe_id)
            if prior is not None and prior.kind == "scanner":
                for key, prior_val in prior.params.items():
                    if key in ("resume_job_id", "checkpoint_path"):
                        continue
                    if key not in explicit_fields:
                        merged[key] = prior_val

        raw_syms = merged.get("symbols") or []
        if isinstance(raw_syms, str):
            raw_syms = [s for s in re.split(r"[\s,;\uff0c\uff1b]+", raw_syms) if s.strip()]
        symbols = _dedup_symbols(list(raw_syms))

        return ScannerJobRequest(
            target_type=cast(TargetType, merged.get("target_type", "symbol")),
            symbols=symbols,
            source=cast(WebSourceKind, merged.get("source", "ashare")),
            timeframe=str(merged.get("timeframe", "1d")).strip(),
            mode=cast(ScanMode, merged.get("mode", "funnel")),
            bars_limit=int(merged.get("bars_limit", 100)),
            fast_bars=int(merged.get("fast_bars", 60)),
            decision_stance=cast(DecisionStance, merged.get("decision_stance", "balanced")),
            long_only=bool(merged.get("long_only", True)),
            exclude_st=bool(merged.get("exclude_st", True)),
            skip_prefilter=(
                None
                if merged.get("skip_prefilter") is None
                else bool(merged.get("skip_prefilter"))
            ),
            min_avg_amount_5d=float(merged.get("min_avg_amount_5d", 0.0)),
            top_fast=(None if merged.get("top_fast") is None else int(merged["top_fast"])),
            top_deep=int(merged.get("top_deep", 100)),
            min_deep_score=int(merged.get("min_deep_score", 65)),
            concurrency=int(merged.get("concurrency", 4)),
            max_budget_cny=(
                None if merged.get("max_budget_cny") is None else float(merged["max_budget_cny"])
            ),
            pricing_preset=cast(
                PricingPreset, merged.get("pricing_preset", "deepseek_flash_offpeak")
            ),
            save_records=bool(merged.get("save_records", False)),
            limit=(None if merged.get("limit") is None else int(merged["limit"])),
            resume_job_id=(
                str(merged["resume_job_id"]).strip()
                if merged.get("resume_job_id")
                else None
            ),
        )

    def submit_job(self, req: ScannerJobRequest) -> dict[str, Any]:
        """Validate *req*, persist initial SQLite row, and launch background scanner worker."""
        self._validate_request(req)

        job_id = f"scan_{uuid.uuid4().hex[:12]}"
        if req.resume_job_id:
            checkpoint_path, _prior = self._resolve_resume_checkpoint(req.resume_job_id)
        else:
            checkpoint_path = self._logs_dir / f"{job_id}.checkpoint.jsonl"

        settings = self._settings_loader()
        needs_default_fast = req.mode in ("fast", "funnel") and self._fast_scanner_factory is None
        needs_default_deep = req.mode in ("deep", "funnel") and self._deep_analyzer_factory is None
        if (needs_default_fast or needs_default_deep) and not provider_api_key_configured(settings):
            raise WebAPIError(
                400,
                "api_key_not_configured",
                "尚未配置 AI API Key, 请先在「系统设置」中配置后再发起 AI 扫描 (零 Token 预筛模式无需 Key)。",
            )

        created_ms = now_local_ms()
        params_dict = req.to_params_dict(checkpoint_path=str(checkpoint_path))
        state = _LiveRunState(
            job_id=job_id,
            mode=req.mode,
            source=req.source,
            timeframe=req.timeframe,
            checkpoint_path=checkpoint_path,
            total_symbols=len(req.symbols),
        )
        with self._live_lock:
            self._live_states[job_id] = state

        self._store.upsert_job(
            job_id=job_id,
            kind="scanner",
            status="queued",
            params=params_dict,
            summary=state.summary_dict(),
            created_at_ms=created_ms,
            updated_at_ms=created_ms,
        )

        def _worker(ctx: JobContext) -> dict[str, Any]:
            return self._execute_job(
                ctx=ctx,
                req=req,
                state=state,
                checkpoint_path=checkpoint_path,
                params_dict=params_dict,
                base_settings=settings,
            )

        snap = self._job_manager.submit(
            "scanner",
            _worker,
            job_id=job_id,
            metadata={"mode": req.mode, "source": req.source, "timeframe": req.timeframe},
        )
        return {
            "job_id": snap.job_id,
            "status": snap.status,
            "created_at_ms": created_ms,
            "checkpoint_path": str(checkpoint_path),
        }

    def _build_default_deep_analyzer(
        self,
        run_settings: Settings,
        pending_dir: Path,
    ) -> DeepAnalyzerFn:
        client = LLMClient(run_settings.provider)
        assembler = PromptAssembler(PROMPT_DIR, prompt_settings=run_settings.prompt)
        adjudicator = StageAdjudicator(
            run_settings.validation,
            format_assistant_turn=lambda c, r: format_assistant_turn(
                run_settings.provider, c, r
            ),
        )
        pending_writer = PendingWriter(pending_dir, api_key=run_settings.provider.api_key)
        exp_reader = ExperienceReader(EXPERIENCE_DIR)
        orchestrator = TwoStageOrchestrator(
            client=client,
            assembler=assembler,
            router=route_strategy_files,
            adjudicator=adjudicator,
            pending_writer=pending_writer,
            exp_reader=exp_reader,
            settings=run_settings,
        )

        def _run_deep(frame: KlineFrame, cancel_token: CancelToken) -> AnalysisRecord:
            return orchestrator.submit(
                frame,
                cancel_token,
                on_event=lambda _ev: None,
            )

        return _run_deep

    def _execute_job(
        self,
        *,
        ctx: JobContext,
        req: ScannerJobRequest,
        state: _LiveRunState,
        checkpoint_path: Path,
        params_dict: dict[str, Any],
        base_settings: Settings,
    ) -> dict[str, Any]:
        api_secret = base_settings.provider.api_key or ""
        secrets = (api_secret,) if api_secret else ()
        tmp_dir_ctx: tempfile.TemporaryDirectory[str] | None = None
        loader: FrameLoaderHandle | None = None

        self._store.upsert_job(
            job_id=ctx.job_id,
            kind="scanner",
            status="running",
            summary=state.summary_dict(),
        )

        try:
            # Resolve target symbol list
            if req.target_type == "ashare_universe":
                with state.lock:
                    state.stage = "fetch"
                    state.current_symbol = "loading_universe"
                ctx.emit("progress", state.progress_payload())
                universe_syms, names = self._universe_loader()
                symbols = list(universe_syms)
                if req.limit is not None and req.limit > 0:
                    symbols = symbols[: req.limit]
            else:
                symbols = list(req.symbols)
                names = {}
                if req.limit is not None and req.limit > 0:
                    symbols = symbols[: req.limit]

            if not symbols:
                raise RuntimeError("未解析到任何可扫描的标的代码。")

            with state.lock:
                state.total_symbols = len(symbols)
                state.stage_total = len(symbols)
                state.stage = "fetch"
                state.current_symbol = ""
                state.names = dict(names)
                state.symbol_order = list(symbols)

            ctx.emit("progress", state.progress_payload(), sticky=True)

            effective_skip_prefilter = (
                req.skip_prefilter
                if req.skip_prefilter is not None
                else (req.target_type == "symbol" and req.mode in ("fast", "deep"))
            )
            funnel_cfg = FunnelConfig(
                mode=req.mode,
                timeframe=req.timeframe,
                bars_limit=req.bars_limit,
                prefilter=PrefilterConfig(
                    long_only=req.long_only,
                    exclude_st=req.exclude_st,
                    min_avg_amount_5d=req.min_avg_amount_5d,
                ),
                fast=FastScanConfig(
                    long_only=req.long_only,
                    decision_stance=req.decision_stance,
                    max_bars=req.fast_bars,
                    min_deep_score=req.min_deep_score,
                    pricing_preset=req.pricing_preset,
                ),
                skip_prefilter=effective_skip_prefilter,
                top_fast=req.top_fast,
                top_deep=req.top_deep,
                min_deep_score=req.min_deep_score,
                concurrency=req.concurrency,
                max_budget_cny=req.max_budget_cny,
                pricing_preset=req.pricing_preset,
            )

            run_settings = base_settings.model_copy(deep=True)
            run_settings.general.decision_stance = req.decision_stance

            fast_scanner_proxy: SingleStageScanner | None = None
            deep_analyzer_proxy: DeepAnalyzerFn | None = None

            if req.mode in ("fast", "funnel"):
                if self._fast_scanner_factory is not None:
                    inner_fast = self._fast_scanner_factory(run_settings, funnel_cfg.fast)
                else:
                    inner_fast = SingleStageScanner(
                        LLMClient(run_settings.provider), funnel_cfg.fast
                    )
                fast_scanner_proxy = cast(
                    SingleStageScanner,
                    _TelemetryFastScanner(inner_fast, state, ctx, secrets),
                )

            if req.mode in ("deep", "funnel"):
                if req.save_records:
                    target_pending_dir = self._records_pending_dir
                else:
                    tmp_dir_ctx = tempfile.TemporaryDirectory(prefix="pa_web_scanner_")
                    target_pending_dir = Path(tmp_dir_ctx.name)

                if self._deep_analyzer_factory is not None:
                    inner_deep = self._deep_analyzer_factory(run_settings, target_pending_dir)
                else:
                    inner_deep = self._build_default_deep_analyzer(
                        run_settings, target_pending_dir
                    )

                def _wrapped_deep(frame: KlineFrame, ct: CancelToken) -> AnalysisRecord:
                    last_ts = int(frame.bars[0].ts_open) if frame.bars else 0
                    try:
                        rec = inner_deep(frame, ct)
                    except Exception as exc:
                        masked = sanitize_error_text(
                            f"{type(exc).__name__}: {exc}", secrets=secrets
                        )
                        err_res = DeepScanResult(
                            symbol=frame.symbol,
                            timeframe=funnel_cfg.timeframe,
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
                            error=masked,
                        )
                        with state.lock:
                            state.deep_results[frame.symbol] = err_res
                            state.deep_analyzed += 1
                            cost = round(state.cost_cny, 6)
                            tokens = state.total_tokens
                            actionable = state.actionable_count
                            name = state.names.get(frame.symbol, "")
                        ctx.emit(
                            "item_completed",
                            {
                                "stage": "deep",
                                "symbol": frame.symbol,
                                "name": name,
                                "from_cache": False,
                                "deep": err_res.to_dict(),
                                "cost_cny": cost,
                                "total_tokens": tokens,
                                "actionable_count": actionable,
                            },
                        )
                        raise RuntimeError(masked) from None

                    deep_res = deep_result_from_record(
                        rec,
                        last_bar_ts_ms=last_ts,
                        pricing_preset=funnel_cfg.pricing_preset,
                    )
                    with state.lock:
                        state.deep_results[frame.symbol] = deep_res
                        state.deep_analyzed += 1
                        if not deep_res.error and not deep_res.from_cache:
                            state.cost_cny += max(0.0, deep_res.cost_cny)
                            state.prompt_tokens += max(0, deep_res.prompt_tokens)
                            state.cached_prompt_tokens += max(0, deep_res.cached_prompt_tokens)
                            state.completion_tokens += max(0, deep_res.completion_tokens)
                            if deep_res.order_type != "不下单":
                                state.actionable_count += 1
                        cost = round(state.cost_cny, 6)
                        tokens = state.total_tokens
                        actionable = state.actionable_count
                        name = state.names.get(frame.symbol, "")
                    ctx.emit(
                        "item_completed",
                        {
                            "stage": "deep",
                            "symbol": frame.symbol,
                            "name": name,
                            "from_cache": False,
                            "deep": deep_res.to_dict(),
                            "cost_cny": cost,
                            "total_tokens": tokens,
                            "actionable_count": actionable,
                        },
                    )
                    return rec

                deep_analyzer_proxy = _wrapped_deep

            source_kind = cast(DataSourceKind, req.source)
            if self._frame_loader_factory is not None:
                loader = self._frame_loader_factory(source_kind)
            else:
                loader = DataSourceFrameLoader(source_kind)

            def _wrapped_frame_loader(
                sym: str, timeframe: str, bars_limit: int
            ) -> KlineFrame | None:
                assert loader is not None
                try:
                    frame = loader.load(sym, timeframe, bars_limit)
                except Exception as exc:
                    masked_err = sanitize_error_text(
                        f"{type(exc).__name__}: {exc}", secrets=secrets
                    )
                    with state.lock:
                        state.fetch_errors[sym] = masked_err
                        state.fetch_error_count += 1
                    raise RuntimeError(masked_err) from None

                if frame is None:
                    with state.lock:
                        state.fetch_errors[sym] = "no_data"
                        state.fetch_error_count += 1
                    return None

                with state.lock:
                    state.frames[sym] = frame
                    state.fetched_count += 1
                return frame

            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            ckpt_store = ScanCheckpointStore(checkpoint_path)
            ckpt_proxy = cast(
                ScanCheckpointStore,
                _TelemetryCheckpoint(ckpt_store, state, ctx),
            )

            def _on_progress(stage: str, done: int, total: int, sym: str) -> None:
                item_event_payload: dict[str, Any] | None = None
                if stage == "fetch":
                    with state.lock:
                        err_msg = state.fetch_errors.get(sym, "no_data")
                        name = state.names.get(sym, "")
                        cost = round(state.cost_cny, 6)
                        tokens = state.total_tokens
                        actionable = state.actionable_count
                    item_event_payload = {
                        "stage": "fetch",
                        "symbol": sym,
                        "name": name,
                        "fetch_error": err_msg,
                        "cost_cny": cost,
                        "total_tokens": tokens,
                        "actionable_count": actionable,
                    }
                elif stage == "prefilter":
                    with state.lock:
                        frame = state.frames.get(sym)
                        name = state.names.get(sym, "")
                    if frame is not None:
                        pre = evaluate_prefilter(frame, funnel_cfg.prefilter, name=name)
                        with state.lock:
                            state.prefilters[sym] = pre
                            if pre.passed:
                                state.prefilter_passed += 1
                            cost = round(state.cost_cny, 6)
                            tokens = state.total_tokens
                            actionable = state.actionable_count
                        if req.mode == "prefilter" or pre.passed:
                            item_event_payload = {
                                "stage": "prefilter",
                                "symbol": sym,
                                "name": name,
                                "prefilter": pre.to_dict(),
                                "cost_cny": cost,
                                "total_tokens": tokens,
                                "actionable_count": actionable,
                            }

                with state.lock:
                    state.stage = stage
                    state.done = done
                    state.stage_total = total
                    state.current_symbol = sym

                if item_event_payload is not None:
                    ctx.emit("item_completed", item_event_payload)
                ctx.emit("progress", state.progress_payload())

            runner = MarketFunnelRunner(
                frame_loader=_wrapped_frame_loader,
                fast_scanner=fast_scanner_proxy,
                deep_analyzer=deep_analyzer_proxy,
                checkpoint=ckpt_proxy,
            )
            summary = runner.run(
                symbols,
                funnel_cfg,
                names=names,
                cancel_token=ctx.cancel_token,
                on_progress=_on_progress,
            )

            artifact_path = self._logs_dir / f"{ctx.job_id}.summary.json"
            export_json_report(summary, artifact_path)
            summary_web = _summary_to_web_dict(
                summary,
                source=req.source,
                checkpoint_path=checkpoint_path,
            )

            with state.lock:
                state.budget_stopped = summary.budget_stopped
                state.fetched_count = summary.fetched_count
                state.prefilter_passed = summary.prefilter_passed
                state.fast_scanned = summary.fast_scanned
                state.fast_from_cache = summary.fast_from_cache
                state.deep_analyzed = summary.deep_analyzed
                state.deep_from_cache = summary.deep_from_cache
                state.actionable_count = summary.deep_actionable_orders
                state.prompt_tokens = summary.total_prompt_tokens
                state.cached_prompt_tokens = summary.total_cached_prompt_tokens
                state.completion_tokens = summary.total_completion_tokens
                state.cost_cny = summary.total_cost_cny

            if ctx.is_cancelled():
                self._store.upsert_job(
                    job_id=ctx.job_id,
                    kind="scanner",
                    status="cancelled",
                    params=params_dict,
                    summary=summary_web,
                    artifact_path=str(artifact_path),
                )
                ctx.emit("cancelled", {"summary": summary_web}, sticky=True)
                raise JobCancelledError("Scanner job cancelled by user")

            self._store.upsert_job(
                job_id=ctx.job_id,
                kind="scanner",
                status="completed",
                params=params_dict,
                summary=summary_web,
                artifact_path=str(artifact_path),
            )
            ctx.emit("completed", {"summary": summary_web}, sticky=True)
            return {"summary": summary_web, "artifact_path": str(artifact_path)}

        except JobCancelledError:
            raise
        except Exception as exc:
            masked_msg = sanitize_error_text(str(exc), secrets=secrets)
            err_summary = state.summary_dict()
            err_summary["error"] = masked_msg
            self._store.upsert_job(
                job_id=ctx.job_id,
                kind="scanner",
                status="failed",
                params=params_dict,
                summary=err_summary,
            )
            ctx.emit(
                "failed",
                {"error": {"code": "scanner_failed", "message": masked_msg}, "summary": err_summary},
                sticky=True,
            )
            raise RuntimeError(masked_msg) from None
        finally:
            if loader is not None:
                try:
                    loader.close()
                except Exception:
                    logger.debug("Ignoring scanner loader close error for %s", ctx.job_id)
            if tmp_dir_ctx is not None:
                tmp_dir_ctx.cleanup()
            with self._live_lock:
                self._live_states.pop(ctx.job_id, None)

    def list_jobs(self, *, limit: int = 50, offset: int = 0) -> dict[str, Any]:
        """List recent scanner jobs from SQLite merged with live in-memory telemetry."""
        stored_rows = self._store.list_jobs(kind="scanner", limit=limit, offset=offset)
        total = self._store.count_jobs(kind="scanner")
        jobs_out: list[dict[str, Any]] = []
        for row in stored_rows:
            jobs_out.append(self._format_job_header(row))
        return {
            "total": total,
            "limit": max(1, min(500, int(limit))),
            "offset": max(0, int(offset)),
            "jobs": jobs_out,
        }

    def _format_job_header(self, row: StoredJobRecord) -> dict[str, Any]:
        live_snap: JobSnapshot | None = self._job_manager.get_job(row.job_id)
        with self._live_lock:
            live_state = self._live_states.get(row.job_id)

        status: JobStatus = row.status
        started_at_ms: int | None = None
        finished_at_ms: int | None = None
        error: dict[str, Any] | None = None

        if live_snap is not None:
            status = live_snap.status
            started_at_ms = live_snap.started_at_ms
            finished_at_ms = live_snap.finished_at_ms
            error = live_snap.error
        elif row.status == "failed" and row.summary.get("error"):
            error = {"code": "scanner_failed", "message": str(row.summary["error"])}

        if live_state is not None and status not in TERMINAL_STATUSES:
            summary = live_state.summary_dict()
            progress: dict[str, Any] | None = live_state.progress_payload()
        else:
            summary = dict(row.summary)
            ckpt = self._resolve_checkpoint_path_for_record(row)
            summary.setdefault("checkpoint_path", str(ckpt))
            summary["can_resume"] = ckpt.is_file()
            summary.setdefault("source", row.params.get("source", "ashare"))
            summary.setdefault("mode", row.params.get("mode", "funnel"))
            summary.setdefault("timeframe", row.params.get("timeframe", "1d"))
            if "total_tokens" not in summary:
                summary["total_tokens"] = int(summary.get("total_prompt_tokens") or 0) + int(
                    summary.get("total_completion_tokens") or 0
                )
            progress = None

        return {
            "job_id": row.job_id,
            "kind": row.kind,
            "status": status,
            "created_at_ms": row.created_at_ms,
            "updated_at_ms": row.updated_at_ms,
            "started_at_ms": started_at_ms,
            "finished_at_ms": finished_at_ms,
            "params": row.params,
            "summary": summary,
            "progress": progress,
            "error": error,
        }

    def _load_summary_for_job(self, row: StoredJobRecord) -> FunnelSummary | None:
        if not row.artifact_path:
            return None
        path = Path(row.artifact_path)
        if not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(raw, dict):
            return None
        return funnel_summary_from_dict(raw)

    def get_job_detail(
        self,
        job_id: str,
        *,
        action: str | None = None,
        direction: str | None = None,
        order_type: str | None = None,
        min_score: int | None = None,
        query: str | None = None,
        sort_by: ScannerSortField = "rank",
        sort_dir: SortDirection = "desc",
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Return full job status, summary, and filtered/sorted/paginated item rows."""
        safe_id = _validate_job_id(job_id)
        row = self._store.get_job(safe_id)
        if row is None or row.kind != "scanner":
            raise WebAPIError(404, "job_not_found", f"未找到批扫任务: {safe_id}")

        header = self._format_job_header(row)
        with self._live_lock:
            live_state = self._live_states.get(safe_id)

        all_items: list[FunnelItem]
        if live_state is not None and header["status"] not in TERMINAL_STATUSES:
            all_items = live_state.snapshot_items()
        else:
            loaded_summary = self._load_summary_for_job(row)
            all_items = list(loaded_summary.items) if loaded_summary is not None else []

        filtered: list[FunnelItem] = []
        q_norm = (query or "").strip().lower()
        for item in all_items:
            if action and not _action_matches(item, action):
                continue
            if direction and not _direction_matches(item, direction):
                continue
            if order_type and not _order_type_matches(item, order_type):
                continue
            if min_score is not None and _item_effective_score(item) < min_score:
                continue
            if q_norm and q_norm not in item.symbol.lower() and q_norm not in item.name.lower():
                continue
            filtered.append(item)

        reverse = sort_dir == "desc"
        if sort_by == "rank":
            filtered.sort(key=_item_rank_key, reverse=reverse)
        elif sort_by == "score":
            filtered.sort(key=lambda i: (_item_effective_score(i), _item_rank_key(i)), reverse=reverse)
        elif sort_by == "fast_score":
            filtered.sort(
                key=lambda i: (i.fast.score if i.fast is not None else -1, i.symbol),
                reverse=reverse,
            )
        elif sort_by == "deep_confidence":
            filtered.sort(
                key=lambda i: (
                    i.deep.trade_confidence
                    if (i.deep is not None and i.deep.trade_confidence is not None)
                    else -1,
                    i.symbol,
                ),
                reverse=reverse,
            )
        elif sort_by == "prefilter_score":
            filtered.sort(
                key=lambda i: (i.prefilter.score if i.prefilter is not None else -1, i.symbol),
                reverse=reverse,
            )
        elif sort_by == "stage":
            filtered.sort(
                key=lambda i: (_item_stage_rank(i), _item_effective_score(i)),
                reverse=reverse,
            )
        elif sort_by == "symbol":
            filtered.sort(key=lambda i: i.symbol, reverse=reverse)

        safe_limit = max(1, min(500, int(limit)))
        safe_offset = max(0, int(offset))
        page = filtered[safe_offset : safe_offset + safe_limit]

        return {
            **header,
            "total_items": len(all_items),
            "filtered_items": len(filtered),
            "limit": safe_limit,
            "offset": safe_offset,
            "items": [_serialize_item(item) for item in page],
        }

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        """Request cooperative cancellation for *job_id*, preserving its JSONL checkpoint."""
        safe_id = _validate_job_id(job_id)
        row = self._store.get_job(safe_id)
        if row is None or row.kind != "scanner":
            raise WebAPIError(404, "job_not_found", f"未找到批扫任务: {safe_id}")

        live_found = self._job_manager.cancel(safe_id)
        live_snap = self._job_manager.get_job(safe_id)
        if live_found and live_snap is not None and live_snap.status == "cancelled":
            ckpt = self._resolve_checkpoint_path_for_record(row)
            summary = dict(row.summary)
            summary["checkpoint_path"] = str(ckpt)
            summary["can_resume"] = ckpt.is_file()
            self._store.upsert_job(
                job_id=safe_id,
                kind="scanner",
                status="cancelled",
                summary=summary,
            )
            return {"job_id": safe_id, "status": "cancelled", "cancel_requested": True}

        if not live_found and row.status in ("queued", "running"):
            ckpt = self._resolve_checkpoint_path_for_record(row)
            summary = dict(row.summary)
            summary["checkpoint_path"] = str(ckpt)
            summary["can_resume"] = ckpt.is_file()
            self._store.upsert_job(
                job_id=safe_id,
                kind="scanner",
                status="cancelled",
                summary=summary,
            )
            return {"job_id": safe_id, "status": "cancelled", "cancel_requested": True}

        current_status = live_snap.status if live_snap is not None else row.status
        return {
            "job_id": safe_id,
            "status": current_status,
            "cancel_requested": live_found,
        }

    def get_stored_job(self, job_id: str) -> StoredJobRecord:
        """Fetch a validated scanner job row from SQLite or raise 404."""
        safe_id = _validate_job_id(job_id)
        row = self._store.get_job(safe_id)
        if row is None or row.kind != "scanner":
            raise WebAPIError(404, "job_not_found", f"未找到批扫任务: {safe_id}")
        return row

    def export_job(
        self,
        job_id: str,
        *,
        fmt: ScannerExportFormat = "json",
    ) -> tuple[bytes, str, str]:
        """Generate downloadable CSV, Markdown, or JSON report bytes for *job_id*."""
        row = self.get_stored_job(job_id)
        summary = self._load_summary_for_job(row)
        if summary is None:
            with self._live_lock:
                live_state = self._live_states.get(row.job_id)
            if live_state is not None:
                items = tuple(live_state.snapshot_items())
                s = live_state.summary_dict()
                summary = FunnelSummary(
                    mode=live_state.mode,
                    timeframe=live_state.timeframe,
                    total_symbols=int(s["total_symbols"]),
                    fetched_count=int(s["fetched_count"]),
                    prefilter_passed=int(s["prefilter_passed"]),
                    fast_scanned=int(s["fast_scanned"]),
                    fast_from_cache=int(s["fast_from_cache"]),
                    deep_analyzed=int(s["deep_analyzed"]),
                    deep_from_cache=int(s["deep_from_cache"]),
                    deep_actionable_orders=int(s["deep_actionable_orders"]),
                    budget_stopped=bool(s["budget_stopped"]),
                    total_prompt_tokens=int(s["total_prompt_tokens"]),
                    total_cached_prompt_tokens=int(s["total_cached_prompt_tokens"]),
                    total_completion_tokens=int(s["total_completion_tokens"]),
                    total_cost_cny=float(s["total_cost_cny"]),
                    items=items,
                )
            else:
                raise WebAPIError(
                    409,
                    "report_not_ready",
                    f"任务 {row.job_id} 尚未生成可导出的扫描报告。",
                )

        if fmt == "csv":
            out_path = self._logs_dir / f"{row.job_id}.results.csv"
            export_csv_report(summary, out_path)
            return (
                out_path.read_bytes(),
                "text/csv; charset=utf-8",
                f"scanner_{row.job_id}.csv",
            )
        if fmt == "md":
            out_path = self._logs_dir / f"{row.job_id}.report.md"
            export_markdown_report(summary, out_path, max_rows=max(100, len(summary.items)))
            return (
                out_path.read_bytes(),
                "text/markdown; charset=utf-8",
                f"scanner_{row.job_id}.md",
            )

        out_path = self._logs_dir / f"{row.job_id}.summary.json"
        if not out_path.is_file():
            export_json_report(summary, out_path)
        return (
            out_path.read_bytes(),
            "application/json; charset=utf-8",
            f"scanner_{row.job_id}.json",
        )
