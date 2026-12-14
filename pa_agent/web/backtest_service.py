"""Look-ahead-free historical backtest orchestration service for PA Agent Web.

Strictly Qt-free: coordinates data fetching, cache-isolated & look-ahead-isolated
backtest execution (prefilter / fast / deep), SSE progress streaming, SQLite job
persistence, disk artifact caching, and CSV / Markdown / JSON report exports.
"""
from __future__ import annotations

import contextlib
import json
import logging
import re
import tempfile
import threading
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast

from pa_agent.ai.adjudicator import StageAdjudicator
from pa_agent.ai.prompt_assembler import PromptAssembler
from pa_agent.ai.provider import LLMClient, format_assistant_turn
from pa_agent.ai.router import route_strategy_files
from pa_agent.backtest import (
    BacktestConfig,
    BacktestDecisionEngine,
    BacktestEngineKind,
    BacktestReport,
    BacktestRunner,
    CycleAttribution,
    DecisionCacheStore,
    EquityPoint,
    ExitReason,
    FastScannerEngine,
    HistoricalSeries,
    MarketRule,
    OrderIntent,
    OrderKind,
    OrderSide,
    PrefilterRuleEngine,
    SimulationOutcome,
    TradeRecord,
    TwoStageBacktestEngine,
    export_backtest_markdown,
    export_trades_csv,
)
from pa_agent.backtest.runner import make_fast_config_for_backtest
from pa_agent.config.paths import BACKTEST_LOGS_DIR, PROMPT_DIR, SETTINGS_JSON_PATH
from pa_agent.config.settings import (
    AIProviderSettings,
    DecisionStance,
    collect_settings_secrets,
    load_settings,
)
from pa_agent.data.ashare_common import normalize_ashare_symbol
from pa_agent.data.bar_close_wait import has_forming_bar_at_head
from pa_agent.data.base import (
    DataSource,
    DataSourceError,
    DataSourceTransientError,
    KlineBar,
    KlineFrame,
)
from pa_agent.data.factory import create_data_source
from pa_agent.data.snapshot import compute_indicators
from pa_agent.orchestrator import TwoStageOrchestrator
from pa_agent.records.experience_reader import ExperienceReader
from pa_agent.records.pending_writer import PendingWriter
from pa_agent.records.schema import AnalysisRecord
from pa_agent.scanner import PrefilterConfig, PricingPreset, SingleStageScanner
from pa_agent.util.threading import CancelToken
from pa_agent.util.timefmt import now_local_ms
from pa_agent.web.errors import WebAPIError, sanitize_error_text
from pa_agent.web.formatting import (
    clean_float,
    frame_to_market_kline_bars,
    sanitize_json_value,
)
from pa_agent.web.jobs import (
    JobCancelledError,
    JobContext,
    JobEvent,
    JobManager,
    JobNotFoundError,
    format_sse_event,
)
from pa_agent.web.market import (
    ASHARE_FAMILY_SOURCES,
    MarketService,
    validate_web_source,
)
from pa_agent.web.schemas import JobStatus, WebSourceKind
from pa_agent.web.store import StoredJobRecord, WebStore

logger = logging.getLogger(__name__)

BacktestExportFormat = Literal["csv", "md", "json"]
BacktestStage = Literal["queued", "fetch", "simulate", "completed", "cancelled", "failed"]
SignalStatus = Literal["filled", "expired", "unfilled"]
BacktestEngineFactory = Callable[["BacktestRunParams", str], BacktestDecisionEngine]
LLMClientFactory = Callable[[AIProviderSettings], LLMClient]
SourceFactory = Callable[[str], DataSource]

_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")
_VALID_ORDER_KINDS: frozenset[str] = frozenset({"限价单", "突破单", "市价单", "不下单"})
_VALID_ORDER_SIDES: frozenset[str] = frozenset({"做多", "做空"})
_VALID_EXIT_REASONS: frozenset[str] = frozenset(
    {"stop_loss", "tp1", "tp2", "breakeven", "max_hold", "end_of_data"}
)


def _safe_filename_token(raw: str) -> str:
    cleaned = _SAFE_TOKEN_RE.sub("_", (raw or "").strip()).strip("._")
    return cleaned or "unknown"


@dataclass(frozen=True)
class BacktestRunParams:
    """Validated parameters for one look-ahead-free historical backtest job."""

    source: WebSourceKind = "ashare"
    symbol: str = "600519"
    timeframe: str = "1d"
    exchange: str = ""
    engine: BacktestEngineKind = "prefilter"
    bars: int = 260
    window_bars: int = 100
    warmup_bars: int = 50
    step_bars: int = 1
    market_rule: MarketRule = "ashare"
    long_only: bool = True
    decision_stance: DecisionStance = "balanced"
    order_expiry_bars: int = 3
    max_hold_bars: int = 20
    initial_equity: float = 100_000.0
    risk_per_trade_pct: float = 0.01
    max_budget_cny: float | None = None
    pricing_preset: PricingPreset = "deepseek_flash_offpeak"
    use_cache: bool = True
    prefilter_min_score: int = 70
    allow_overlapping_positions: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BacktestExportPayload:
    """Downloadable report bytes and HTTP response metadata."""

    content: bytes
    media_type: str
    filename: str


class _NamespacedEngine:
    """Wraps a BacktestDecisionEngine with a direction/stance-namespaced cache key."""

    def __init__(self, inner: BacktestDecisionEngine, namespaced_name: str) -> None:
        self._inner = inner
        self._name = namespaced_name

    @property
    def name(self) -> str:
        return self._name

    def evaluate(self, frame: KlineFrame, *, cancel_token: CancelToken) -> OrderIntent:
        return self._inner.evaluate(frame, cancel_token=cancel_token)


class _ThreadSafeDecisionCacheStore(DecisionCacheStore):
    """Per-file lock wrapper around DecisionCacheStore using strictly public methods."""

    def __init__(self, path: Path, lock: threading.Lock) -> None:
        self._io_lock = lock
        with self._io_lock:
            super().__init__(path)

    def get(
        self,
        engine_name: str,
        symbol: str,
        timeframe: str,
        decision_bar_ts_ms: int,
    ) -> OrderIntent | None:
        with self._io_lock:
            return super().get(engine_name, symbol, timeframe, decision_bar_ts_ms)

    def put(self, engine_name: str, intent: OrderIntent) -> None:
        with self._io_lock:
            super().put(engine_name, intent)


def _build_display_bars(
    series: HistoricalSeries,
    *,
    source: WebSourceKind,
    display_name: str,
) -> list[dict[str, Any]]:
    """Build strictly ascending display K-lines + EMA20/ATR14 + A-share limits.

    Used purely for chart presentation; never fed into ``slice_as_of``.
    """
    bars_asc = series.bars_asc
    n_bars = len(bars_asc)
    if n_bars == 0:
        return []

    newest_first: list[KlineBar] = []
    for seq_no, bar in enumerate(reversed(bars_asc), start=1):
        newest_first.append(
            KlineBar(
                seq=seq_no,
                ts_open=bar.ts_open,
                open=bar.open,
                high=bar.high,
                low=bar.low,
                close=bar.close,
                volume=bar.volume,
                amount=bar.amount,
                pct_chg=bar.pct_chg,
                closed=True,
            )
        )

    indicators = compute_indicators(newest_first)
    frame = KlineFrame(
        symbol=series.symbol,
        timeframe=series.timeframe,
        bars=tuple(newest_first),
        indicators=indicators,
        snapshot_ts_local_ms=int(newest_first[0].ts_open),
    )
    market_bars = frame_to_market_kline_bars(
        frame,
        include_limit_labels=(source in ASHARE_FAMILY_SOURCES),
        stock_name=display_name,
    )
    return [bar.model_dump() for bar in market_bars]


def _trade_to_payload(
    tr: TradeRecord,
    *,
    trade_id: str,
    ts_to_idx: dict[int, int],
    intent: OrderIntent,
) -> dict[str, Any]:
    row = tr.to_dict()
    row["trade_id"] = trade_id
    row["decision_time"] = tr.decision_bar_ts_ms // 1000
    row["entry_time"] = tr.entry_bar_ts_ms // 1000
    row["exit_time"] = tr.exit_bar_ts_ms // 1000
    row["decision_bar_index"] = ts_to_idx.get(tr.decision_bar_ts_ms, 0)
    row["entry_bar_index"] = ts_to_idx.get(tr.entry_bar_ts_ms, 0)
    row["exit_bar_index"] = ts_to_idx.get(tr.exit_bar_ts_ms, 0)
    row["trade_confidence"] = intent.trade_confidence
    row["estimated_win_rate"] = intent.estimated_win_rate
    row["reasoning"] = intent.reasoning
    return row


def _signal_to_payload(
    *,
    signal_id: str,
    bar_index: int,
    intent: OrderIntent,
    outcome: SimulationOutcome,
    engine_kind: BacktestEngineKind,
    trade_id: str | None,
) -> dict[str, Any]:
    tr = outcome.trade if outcome.filled else None
    status: SignalStatus = (
        "filled" if (outcome.filled and tr is not None) else ("expired" if outcome.expired else "unfilled")
    )
    return {
        "signal_id": signal_id,
        "bar_index": bar_index,
        "decision_bar_ts_ms": intent.decision_bar_ts_ms,
        "decision_time": intent.decision_bar_ts_ms // 1000,
        "order_type": intent.order_type,
        "order_direction": intent.order_direction,
        "entry_price": clean_float(intent.entry_price),
        "stop_loss_price": clean_float(intent.stop_loss_price),
        "take_profit_price": clean_float(intent.take_profit_price),
        "take_profit_price_2": clean_float(intent.take_profit_price_2),
        "cycle_position": intent.cycle_position,
        "setup_type": intent.setup_type,
        "estimated_win_rate": intent.estimated_win_rate,
        "trade_confidence": intent.trade_confidence,
        "reasoning": intent.reasoning,
        "from_cache": intent.from_cache,
        "cost_cny": round(max(0.0, intent.cost_cny), 6),
        "engine": engine_kind,
        "filled": bool(outcome.filled and tr is not None),
        "signal_status": status,
        "trade_id": trade_id,
        "entry_bar_ts_ms": tr.entry_bar_ts_ms if tr is not None else None,
        "entry_time": (tr.entry_bar_ts_ms // 1000) if tr is not None else None,
        "filled_entry_price": tr.entry_price if tr is not None else None,
        "exit_bar_ts_ms": tr.exit_bar_ts_ms if tr is not None else None,
        "exit_time": (tr.exit_bar_ts_ms // 1000) if tr is not None else None,
        "exit_price": tr.exit_price if tr is not None else None,
        "exit_reason": tr.exit_reason if tr is not None else None,
        "net_pnl": tr.net_pnl if tr is not None else None,
        "r_multiple": tr.r_multiple if tr is not None else None,
        "return_pct": tr.return_pct if tr is not None else None,
        "hold_bars": tr.hold_bars if tr is not None else None,
    }


def _reconstruct_report_from_artifact(artifact: dict[str, Any]) -> BacktestReport:
    """Rebuild a canonical ``BacktestReport`` from a stored JSON artifact for CLI-parity exports."""
    rep = artifact.get("report")
    if not isinstance(rep, dict):
        raise WebAPIError(500, "corrupt_artifact", "Backtest artifact is missing report payload.")

    raw_trades = artifact.get("trades") or []
    trades: list[TradeRecord] = []
    for row in raw_trades:
        if not isinstance(row, dict):
            continue
        raw_ot = str(row.get("order_type") or "限价单")
        ot: OrderKind = cast(OrderKind, raw_ot if raw_ot in _VALID_ORDER_KINDS else "限价单")
        raw_od = str(row.get("order_direction") or "做多")
        od: OrderSide = cast(OrderSide, raw_od if raw_od in _VALID_ORDER_SIDES else "做多")
        raw_er = str(row.get("exit_reason") or "end_of_data")
        er: ExitReason = cast(
            ExitReason, raw_er if raw_er in _VALID_EXIT_REASONS else "end_of_data"
        )
        trades.append(
            TradeRecord(
                symbol=str(row.get("symbol") or rep.get("symbol") or ""),
                timeframe=str(row.get("timeframe") or rep.get("timeframe") or "1d"),
                decision_bar_ts_ms=int(row.get("decision_bar_ts_ms") or 0),
                entry_bar_ts_ms=int(row.get("entry_bar_ts_ms") or 0),
                exit_bar_ts_ms=int(row.get("exit_bar_ts_ms") or 0),
                order_type=ot,
                order_direction=od,
                planned_entry=float(row.get("planned_entry") or 0.0),
                entry_price=float(row.get("entry_price") or 0.0),
                stop_loss_price=float(row.get("stop_loss_price") or 0.0),
                take_profit_price=float(row.get("take_profit_price") or 0.0),
                take_profit_price_2=(
                    float(row["take_profit_price_2"])
                    if row.get("take_profit_price_2") is not None
                    else None
                ),
                exit_price=float(row.get("exit_price") or 0.0),
                shares=float(row.get("shares") or 0.0),
                gross_pnl=float(row.get("gross_pnl") or 0.0),
                fees=float(row.get("fees") or 0.0),
                net_pnl=float(row.get("net_pnl") or 0.0),
                r_multiple=float(row.get("r_multiple") or 0.0),
                return_pct=float(row.get("return_pct") or 0.0),
                exit_reason=er,
                tp1_hit=bool(row.get("tp1_hit", False)),
                hold_bars=int(row.get("hold_bars") or 0),
                cycle_position=str(row.get("cycle_position") or "unknown"),
                setup_type=str(row.get("setup_type") or "none"),
                limit_delayed_bars=int(row.get("limit_delayed_bars") or 0),
                t1_blocked_exit=bool(row.get("t1_blocked_exit", False)),
            )
        )

    raw_eq = artifact.get("equity_curve") or []
    equity_curve = tuple(
        EquityPoint(
            ts_ms=int(p.get("ts_ms") or 0),
            equity=float(p.get("equity") or 0.0),
            drawdown_pct=float(p.get("drawdown_pct") or 0.0),
        )
        for p in raw_eq
        if isinstance(p, dict)
    )

    raw_cycles = artifact.get("by_cycle") or rep.get("cycle_attribution") or []
    by_cycle = tuple(
        CycleAttribution(
            cycle_position=str(c.get("cycle_position") or "unknown"),
            trades=int(c.get("trades") or 0),
            wins=int(c.get("wins") or 0),
            win_rate=float(c.get("win_rate") or 0.0),
            avg_r=float(c.get("avg_r") or 0.0),
            total_net_pnl=float(c.get("total_net_pnl") or 0.0),
        )
        for c in raw_cycles
        if isinstance(c, dict)
    )

    raw_rule = str(rep.get("market_rule") or "ashare")
    market_rule: MarketRule = "general" if raw_rule == "general" else "ashare"

    return BacktestReport(
        symbol=str(rep.get("symbol") or ""),
        timeframe=str(rep.get("timeframe") or "1d"),
        engine_name=str(rep.get("engine_name") or rep.get("engine") or "prefilter"),
        market_rule=market_rule,
        long_only=bool(rep.get("long_only", True)),
        step_bars=int(rep.get("step_bars") or 1),
        start_ts_ms=int(rep.get("start_ts_ms") or 0),
        end_ts_ms=int(rep.get("end_ts_ms") or 0),
        total_evaluations=int(rep.get("total_evaluations") or 0),
        actionable_intents=int(rep.get("actionable_intents") or 0),
        filled_trades=int(rep.get("filled_trades") or 0),
        expired_orders=int(rep.get("expired_orders") or 0),
        win_count=int(rep.get("win_count") or 0),
        loss_count=int(rep.get("loss_count") or 0),
        win_rate=float(rep.get("win_rate") or 0.0),
        profit_factor=(
            float(rep["profit_factor"]) if rep.get("profit_factor") is not None else None
        ),
        avg_r=float(rep.get("avg_r") or 0.0),
        expectancy_r=float(rep.get("expectancy_r") or 0.0),
        initial_equity=float(rep.get("initial_equity") or 100_000.0),
        final_equity=float(rep.get("final_equity") or 100_000.0),
        total_return_pct=float(rep.get("total_return_pct") or 0.0),
        max_drawdown_pct=float(rep.get("max_drawdown_pct") or 0.0),
        total_ai_cost_cny=float(rep.get("total_ai_cost_cny") or 0.0),
        budget_stopped=bool(rep.get("budget_stopped", False)),
        trades=tuple(trades),
        equity_curve=equity_curve,
        cycle_attribution=by_cycle,
    )


class BacktestService:
    """Runs, persists, streams, and exports look-ahead-free historical backtests."""

    def __init__(
        self,
        *,
        job_manager: JobManager,
        store: WebStore,
        market_service: MarketService | None = None,
        source_factory: SourceFactory = create_data_source,
        logs_dir: Path | None = None,
        settings_path: Path | None = None,
        engine_factory: BacktestEngineFactory | None = None,
        llm_client_factory: LLMClientFactory | None = None,
    ) -> None:
        self._job_manager = job_manager
        self._store = store
        self._market_service = market_service
        self._source_factory = source_factory
        self._logs_dir = Path(logs_dir) if logs_dir is not None else BACKTEST_LOGS_DIR
        self._settings_path = settings_path or SETTINGS_JSON_PATH
        self._engine_factory = engine_factory
        self._llm_client_factory = llm_client_factory
        self._locks_guard = threading.Lock()
        self._source_locks: dict[str, threading.Lock] = {}
        self._cache_locks: dict[str, threading.Lock] = {}
        self._reconcile_orphaned_jobs()

    def _reconcile_stored_job(self, stored: StoredJobRecord) -> StoredJobRecord:
        """Transition a stale pre-restart running/queued backtest row to cancelled."""
        if stored.status in ("queued", "running") and self._job_manager.get_job(stored.job_id) is None:
            updated_summary = dict(stored.summary)
            updated_summary["interrupted"] = True
            updated_summary["interrupted_reason"] = (
                "服务重启导致回测任务中断, 已自动标记为已取消 (已完成决策已保留在缓存中)。"
            )
            return self._store.upsert_job(
                job_id=stored.job_id,
                kind="backtest",
                status="cancelled",
                params=stored.params,
                summary=updated_summary,
                artifact_path=stored.artifact_path,
                created_at_ms=stored.created_at_ms,
            )
        return stored

    def _reconcile_orphaned_jobs(self) -> None:
        """Mark interrupted pre-restart running/queued backtest jobs as cancelled."""
        for stored in self._store.list_jobs(kind="backtest", limit=500):
            if stored.status in ("queued", "running") and self._job_manager.get_job(stored.job_id) is None:
                self._reconcile_stored_job(stored)

    def _lock_for_source(self, source: WebSourceKind) -> threading.Lock:
        with self._locks_guard:
            lock = self._source_locks.get(source)
            if lock is None:
                lock = threading.Lock()
                self._source_locks[source] = lock
            return lock

    def _lock_for_cache(self, path: Path) -> threading.Lock:
        key = str(path.resolve())
        with self._locks_guard:
            lock = self._cache_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._cache_locks[key] = lock
            return lock

    def _normalize_params(self, params: BacktestRunParams) -> BacktestRunParams:
        kind = validate_web_source(params.source)
        raw_symbol = (params.symbol or "").strip()
        if not raw_symbol:
            raise WebAPIError(400, "invalid_symbol", "Symbol must not be empty.")

        resolved_exchange = (params.exchange or "").strip().upper()
        if kind == "tradingview" and ":" in raw_symbol and not resolved_exchange:
            ex_part, sym_part = raw_symbol.split(":", 1)
            resolved_exchange = ex_part.strip().upper()
            raw_symbol = sym_part.strip()

        norm_symbol = (
            normalize_ashare_symbol(raw_symbol)
            if kind in ASHARE_FAMILY_SOURCES
            else raw_symbol
        )
        if not norm_symbol:
            raise WebAPIError(
                400,
                "invalid_symbol",
                f"Invalid symbol {params.symbol!r} for source {kind!r}.",
            )

        if params.window_bars >= params.bars:
            raise WebAPIError(
                400,
                "invalid_parameter",
                f"bars ({params.bars}) must be strictly greater than window_bars ({params.window_bars}).",
                detail={"bars": params.bars, "window_bars": params.window_bars},
            )

        ds = self._source_factory(kind)
        supported_tfs = ds.supported_timeframes()
        if params.timeframe not in supported_tfs:
            raise WebAPIError(
                400,
                "invalid_timeframe",
                f"Unsupported timeframe {params.timeframe!r} for source {kind!r}.",
                detail={"timeframe": params.timeframe, "supported": supported_tfs},
            )

        return BacktestRunParams(
            source=kind,
            symbol=norm_symbol,
            timeframe=params.timeframe,
            exchange=resolved_exchange,
            engine=params.engine,
            bars=int(params.bars),
            window_bars=int(params.window_bars),
            warmup_bars=int(params.warmup_bars),
            step_bars=max(1, int(params.step_bars)),
            market_rule=params.market_rule,
            long_only=bool(params.long_only),
            decision_stance=params.decision_stance,
            order_expiry_bars=max(1, int(params.order_expiry_bars)),
            max_hold_bars=max(1, int(params.max_hold_bars)),
            initial_equity=float(params.initial_equity),
            risk_per_trade_pct=float(params.risk_per_trade_pct),
            max_budget_cny=(
                float(params.max_budget_cny) if params.max_budget_cny is not None else None
            ),
            pricing_preset=params.pricing_preset,
            use_cache=bool(params.use_cache),
            prefilter_min_score=int(params.prefilter_min_score),
            allow_overlapping_positions=bool(params.allow_overlapping_positions),
        )

    def submit_job(self, params: BacktestRunParams) -> dict[str, Any]:
        """Validate *params*, persist initial SQLite row, and enqueue background execution."""
        clean_params = self._normalize_params(params)
        job_id = uuid.uuid4().hex
        created_ms = now_local_ms()
        params_dict = clean_params.to_dict()

        self._store.upsert_job(
            job_id=job_id,
            kind="backtest",
            status="queued",
            params=params_dict,
            summary={
                "symbol": clean_params.symbol,
                "timeframe": clean_params.timeframe,
                "engine": clean_params.engine,
                "long_only": clean_params.long_only,
                "market_rule": clean_params.market_rule,
                "step_bars": clean_params.step_bars,
            },
            created_at_ms=created_ms,
            updated_at_ms=created_ms,
        )

        snapshot = self._job_manager.submit(
            "backtest",
            lambda ctx: self._run_backtest_worker(ctx, clean_params),
            job_id=job_id,
            metadata={
                "params": params_dict,
                "progress": {
                    "stage": "queued",
                    "done": 0,
                    "total": 0,
                    "current_symbol": clean_params.symbol,
                    "current_bar_ts_ms": None,
                    "cost_cny": 0.0,
                    "actionable_count": 0,
                    "filled_count": 0,
                    "cache_hits": 0,
                },
            },
        )
        return {"job_id": snapshot.job_id, "status": snapshot.status}

    def list_jobs(self, *, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        """List historical and active backtest jobs newest-first."""
        rows = self._store.list_jobs(kind="backtest", limit=limit, offset=offset)
        items: list[dict[str, Any]] = []
        for row in rows:
            live = self._job_manager.get_job(row.job_id)
            if live is None and row.status in ("queued", "running"):
                row = self._reconcile_stored_job(row)
            status: JobStatus = live.status if live is not None else row.status
            progress = (
                dict(live.metadata.get("progress", {}))
                if live is not None and isinstance(live.metadata.get("progress"), dict)
                else None
            )
            items.append(
                {
                    "job_id": row.job_id,
                    "status": status,
                    "created_at_ms": row.created_at_ms,
                    "updated_at_ms": row.updated_at_ms,
                    "params": row.params,
                    "summary": row.summary,
                    "progress": progress,
                }
            )
        return items

    def get_job_detail(self, job_id: str) -> dict[str, Any]:
        """Return full job status, report, display bars, signals, trades, equity curve, and cycle attribution."""
        live = self._job_manager.get_job(job_id)
        stored = self._store.get_job(job_id)
        if live is None and stored is None:
            raise WebAPIError(404, "job_not_found", f"Backtest job {job_id!r} not found.")
        if live is None and stored is not None and stored.status in ("queued", "running"):
            stored = self._reconcile_stored_job(stored)

        status: JobStatus = live.status if live is not None else (stored.status if stored else "failed")
        created_at_ms = (
            stored.created_at_ms
            if stored is not None
            else (live.created_at_ms if live is not None else now_local_ms())
        )
        updated_at_ms = (
            stored.updated_at_ms
            if stored is not None
            else (
                live.finished_at_ms or live.started_at_ms or live.created_at_ms
                if live is not None
                else created_at_ms
            )
        )
        params = (
            dict(stored.params)
            if stored is not None
            else dict(live.metadata.get("params", {})) if live is not None else {}
        )
        progress = (
            dict(live.metadata.get("progress", {}))
            if live is not None and isinstance(live.metadata.get("progress"), dict)
            else None
        )
        error = (
            dict(live.error)
            if live is not None and live.error is not None
            else (
                stored.summary.get("error")
                if stored is not None and isinstance(stored.summary.get("error"), dict)
                else None
            )
        )

        artifact: dict[str, Any] | None = None
        if live is not None and isinstance(live.result, dict):
            artifact = live.result
        elif stored is not None and stored.artifact_path:
            artifact = self._load_artifact(Path(stored.artifact_path))

        if artifact is not None:
            return {
                "job_id": job_id,
                "status": status,
                "created_at_ms": created_at_ms,
                "updated_at_ms": updated_at_ms,
                "params": params,
                "progress": progress or artifact.get("progress"),
                "error": error,
                "report": artifact.get("report"),
                "bars": artifact.get("bars", []),
                "signals": artifact.get("signals", []),
                "trades": artifact.get("trades", []),
                "equity_curve": artifact.get("equity_curve", []),
                "by_cycle": artifact.get("by_cycle", []),
            }

        return {
            "job_id": job_id,
            "status": status,
            "created_at_ms": created_at_ms,
            "updated_at_ms": updated_at_ms,
            "params": params,
            "progress": progress,
            "error": error,
            "report": None,
            "bars": [],
            "signals": [],
            "trades": [],
            "equity_curve": [],
            "by_cycle": [],
        }

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        """Request cooperative cancellation for a backtest job."""
        live = self._job_manager.get_job(job_id)
        stored = self._store.get_job(job_id)
        if live is None and stored is None:
            raise WebAPIError(404, "job_not_found", f"Backtest job {job_id!r} not found.")

        if live is not None:
            was_terminal = live.is_terminal
            self._job_manager.cancel(job_id)
            after = self._job_manager.get_job(job_id)
            next_status: JobStatus = after.status if after is not None else live.status
            if not was_terminal and next_status == "cancelled" and stored is not None:
                self._store.upsert_job(
                    job_id=job_id,
                    kind="backtest",
                    status="cancelled",
                    params=stored.params,
                    summary=stored.summary,
                )
            return {
                "job_id": job_id,
                "status": next_status,
                "cancelled": not was_terminal,
            }

        assert stored is not None
        if stored.status in ("queued", "running"):
            stored = self._reconcile_stored_job(stored)
            return {
                "job_id": job_id,
                "status": stored.status,
                "cancelled": True,
            }
        return {
            "job_id": job_id,
            "status": stored.status,
            "cancelled": False,
        }

    def ensure_job_exists(self, job_id: str) -> None:
        """Raise 404 WebAPIError if *job_id* exists in neither JobManager nor WebStore."""
        if self._job_manager.get_job(job_id) is None and self._store.get_job(job_id) is None:
            raise WebAPIError(404, "job_not_found", f"Backtest job {job_id!r} not found.")

    async def iter_job_stream(
        self,
        job_id: str,
        *,
        after_id: int = 0,
    ) -> AsyncIterator[str]:
        """Stream SSE frames from JobManager, or emit persisted terminal status if restarted."""
        try:
            async for chunk in self._job_manager.iter_sse(job_id, after_id=after_id):
                yield chunk
            return
        except JobNotFoundError:
            pass

        stored = self._store.get_job(job_id)
        if stored is None:
            raise WebAPIError(404, "job_not_found", f"Backtest job {job_id!r} not found.")
        if stored.status in ("queued", "running"):
            stored = self._reconcile_stored_job(stored)

        if after_id < 1:
            event_name = stored.status if stored.status in ("completed", "cancelled", "failed") else "progress"
            ev = JobEvent(
                id=1,
                event=event_name,
                data={
                    "job_id": job_id,
                    "ts_ms": stored.updated_at_ms,
                    "status": stored.status,
                    "summary": stored.summary,
                },
                sticky=True,
            )
            yield format_sse_event(ev)

    def export_job(
        self,
        job_id: str,
        *,
        fmt: BacktestExportFormat,
    ) -> BacktestExportPayload:
        """Render a completed backtest job as CSV, Markdown, or JSON attachment."""
        detail = self.get_job_detail(job_id)
        if detail["status"] != "completed" or not detail.get("report"):
            raise WebAPIError(
                409,
                "job_not_completed",
                f"Backtest job {job_id!r} is not completed (status={detail['status']}).",
                detail={"status": detail["status"]},
            )

        report_dict = detail["report"]
        safe_sym = _safe_filename_token(str(report_dict.get("symbol") or "backtest"))
        safe_tf = _safe_filename_token(str(report_dict.get("timeframe") or "1d"))
        base_name = f"backtest_{safe_sym}_{safe_tf}_{job_id[:8]}"

        if fmt == "json":
            export_obj = sanitize_json_value(
                {
                    "job_id": job_id,
                    "params": detail["params"],
                    "report": report_dict,
                    "signals": detail["signals"],
                    "trades": detail["trades"],
                    "equity_curve": detail["equity_curve"],
                    "by_cycle": detail["by_cycle"],
                }
            )
            content = json.dumps(
                export_obj, ensure_ascii=False, indent=2, allow_nan=False
            ).encode("utf-8")
            return BacktestExportPayload(
                content=content,
                media_type="application/json; charset=utf-8",
                filename=f"{base_name}.json",
            )

        canonical_report = _reconstruct_report_from_artifact(detail)
        with tempfile.TemporaryDirectory(prefix="pa_bt_export_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            if fmt == "csv":
                out_path = export_trades_csv(canonical_report, tmp_root / f"{base_name}.csv")
                return BacktestExportPayload(
                    content=out_path.read_bytes(),
                    media_type="text/csv; charset=utf-8",
                    filename=f"{base_name}.csv",
                )
            out_path = export_backtest_markdown(canonical_report, tmp_root / f"{base_name}.md")
            return BacktestExportPayload(
                content=out_path.read_bytes(),
                media_type="text/markdown; charset=utf-8",
                filename=f"{base_name}.md",
            )

    def _lookup_display_name(self, source: WebSourceKind, symbol: str) -> str:
        if source not in ASHARE_FAMILY_SOURCES or self._market_service is None:
            return ""
        try:
            resp = self._market_service.search_symbols(source, query=symbol, limit=5)
            for item in resp.items:
                if item.symbol == symbol and item.name:
                    return item.name
        except Exception:
            logger.debug("Ignoring symbol name lookup failure for %s", symbol, exc_info=True)
        return ""

    def _fetch_closed_series(self, params: BacktestRunParams) -> HistoricalSeries:
        ds = self._source_factory(params.source)
        fetch_n = params.bars + 2
        lock = self._lock_for_source(params.source)
        with lock:
            try:
                if params.exchange and hasattr(ds, "set_exchange"):
                    ds.set_exchange(params.exchange)
                ds.connect()
                ds.subscribe(params.symbol, params.timeframe)
                raw_bars = ds.latest_snapshot(fetch_n)
            except (DataSourceTransientError, DataSourceError) as exc:
                raise RuntimeError(f"Failed to fetch historical bars: {exc}") from exc
            finally:
                with contextlib.suppress(Exception):
                    ds.disconnect()

        # Drop forming head bar if present before constructing closed HistoricalSeries
        closed_input = list(raw_bars)
        if closed_input and has_forming_bar_at_head(
            closed_input, params.timeframe or None, symbol=params.symbol or None
        ):
            closed_input = closed_input[1:]

        series = HistoricalSeries.from_bars(
            params.symbol,
            params.timeframe,
            closed_input,
            drop_unclosed=True,
        )
        if len(series) > params.bars:
            series = HistoricalSeries(
                symbol=series.symbol,
                timeframe=series.timeframe,
                bars_asc=series.bars_asc[-params.bars :],
            )
        if len(series) <= params.window_bars + 1:
            raise ValueError(
                f"Insufficient closed historical bars for {params.symbol} ({params.timeframe}): "
                f"got {len(series)}, need > {params.window_bars + 1}."
            )
        return series

    def _build_engine(
        self,
        params: BacktestRunParams,
        *,
        display_name: str,
        secrets_out: list[str],
    ) -> tuple[BacktestDecisionEngine, tempfile.TemporaryDirectory[str] | None]:
        mode_tag = "long" if params.long_only else "both"

        if self._engine_factory is not None:
            custom = self._engine_factory(params, display_name)
            ns_name = (
                custom.name
                if custom.name.endswith(f"_{mode_tag}")
                else f"{custom.name}_{mode_tag}"
            )
            return _NamespacedEngine(custom, ns_name), None

        if params.engine == "prefilter":
            pf_engine = PrefilterRuleEngine(
                prefilter_config=PrefilterConfig(long_only=params.long_only),
                min_score=params.prefilter_min_score,
                stock_name=display_name,
            )
            return _NamespacedEngine(pf_engine, f"{pf_engine.name}_{mode_tag}"), None

        settings = load_settings(self._settings_path).model_copy(deep=True)
        settings.general.decision_stance = params.decision_stance
        secrets_out.extend(collect_settings_secrets(settings))
        client = (
            self._llm_client_factory(settings.provider)
            if self._llm_client_factory is not None
            else LLMClient(settings.provider)
        )

        if params.engine == "fast":
            fast_cfg = make_fast_config_for_backtest(
                long_only=params.long_only,
                stance=params.decision_stance,
                pricing=params.pricing_preset,
            )
            fast_engine = FastScannerEngine(
                SingleStageScanner(client, fast_cfg),
                prefilter_config=PrefilterConfig(long_only=params.long_only),
                stock_name=display_name,
            )
            return _NamespacedEngine(fast_engine, f"{fast_engine.name}_{mode_tag}"), None

        # Deep two-stage AI backtest: strict look-ahead isolation with empty temp ExperienceReader
        # and isolated temp PendingWriter (cleaned up in worker's finally block).
        settings.prompt.experience_max_entries = 0
        tmp_dir_ctx = tempfile.TemporaryDirectory(prefix="pa_web_bt_")
        tmp_root = Path(tmp_dir_ctx.name)
        empty_exp_dir = tmp_root / "exp_empty"
        empty_exp_dir.mkdir(parents=True, exist_ok=True)
        temp_pending_dir = tmp_root / "pending"
        temp_pending_dir.mkdir(parents=True, exist_ok=True)

        exp_reader = ExperienceReader(empty_exp_dir)
        assembler = PromptAssembler(
            PROMPT_DIR,
            experience_reader=exp_reader,
            prompt_settings=settings.prompt,
        )
        adjudicator = StageAdjudicator(
            settings.validation,
            format_assistant_turn=lambda c, r: format_assistant_turn(settings.provider, c, r),
        )
        pending_writer = PendingWriter(
            pending_dir=temp_pending_dir,
            event_bus=None,
            api_key=settings.provider.api_key,
        )
        orchestrator = TwoStageOrchestrator(
            client=client,
            assembler=assembler,
            router=route_strategy_files,
            adjudicator=adjudicator,
            pending_writer=pending_writer,
            exp_reader=exp_reader,
            settings=settings,
        )

        def _submit(frame: KlineFrame, ct: CancelToken) -> AnalysisRecord:
            return orchestrator.submit(
                frame,
                ct,
                on_event=lambda _ev: None,
                previous_record=None,
            )

        tag = f"two_stage_v2_{params.decision_stance}_{mode_tag}"
        deep_engine = TwoStageBacktestEngine(
            _submit,
            pricing_preset=params.pricing_preset,
            tag=tag,
        )
        return deep_engine, tmp_dir_ctx

    def _cache_path_for(self, params: BacktestRunParams) -> Path:
        mode_tag = "long" if params.long_only else "both"
        safe_src = _safe_filename_token(params.source)
        safe_sym = _safe_filename_token(params.symbol)
        safe_tf = _safe_filename_token(params.timeframe)
        return self._logs_dir / f"{safe_src}_{safe_sym}_{safe_tf}_{mode_tag}.cache.jsonl"

    def _artifact_path_for(self, job_id: str) -> Path:
        return self._logs_dir / f"{_safe_filename_token(job_id)}.result.json"

    def _save_artifact(self, job_id: str, payload: dict[str, Any]) -> Path:
        path = self._artifact_path_for(job_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        clean = sanitize_json_value(payload)
        path.write_text(
            json.dumps(clean, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
            encoding="utf-8",
        )
        return path

    def _load_artifact(self, path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning("Failed to load backtest artifact %s", path, exc_info=True)
            return None
        return raw if isinstance(raw, dict) else None

    def _run_backtest_worker(
        self,
        ctx: JobContext,
        params: BacktestRunParams,
    ) -> dict[str, Any]:
        params_dict = params.to_dict()
        secrets_to_mask: list[str] = []
        if self._settings_path.is_file():
            with contextlib.suppress(Exception):
                secrets_to_mask.extend(collect_settings_secrets(load_settings(self._settings_path)))
        tmp_dir_ctx: tempfile.TemporaryDirectory[str] | None = None

        progress_state: dict[str, Any] = {
            "stage": "fetch",
            "done": 0,
            "total": 0,
            "current_symbol": params.symbol,
            "current_bar_ts_ms": None,
            "cost_cny": 0.0,
            "actionable_count": 0,
            "filled_count": 0,
            "cache_hits": 0,
        }

        def _sync_progress(stage: BacktestStage, **updates: Any) -> None:
            progress_state["stage"] = stage
            progress_state.update(updates)
            ctx.update_metadata(progress=dict(progress_state))

        self._store.upsert_job(
            job_id=ctx.job_id,
            kind="backtest",
            status="running",
            params=params_dict,
            summary={
                "symbol": params.symbol,
                "timeframe": params.timeframe,
                "engine": params.engine,
                "long_only": params.long_only,
                "market_rule": params.market_rule,
                "step_bars": params.step_bars,
            },
        )
        _sync_progress("fetch")
        ctx.emit("progress", dict(progress_state))

        try:
            if ctx.is_cancelled():
                raise JobCancelledError("Backtest cancelled before data fetch.")

            display_name = self._lookup_display_name(params.source, params.symbol)
            series = self._fetch_closed_series(params)
            if ctx.is_cancelled():
                raise JobCancelledError("Backtest cancelled after data fetch.")

            ts_to_idx: dict[int, int] = {
                int(bar.ts_open): i for i, bar in enumerate(series.bars_asc)
            }
            display_bars = _build_display_bars(
                series,
                source=params.source,
                display_name=display_name,
            )

            engine, tmp_dir_ctx = self._build_engine(
                params,
                display_name=display_name,
                secrets_out=secrets_to_mask,
            )

            cache: DecisionCacheStore | None = None
            if params.use_cache:
                cache_path = self._cache_path_for(params)
                cache = _ThreadSafeDecisionCacheStore(cache_path, self._lock_for_cache(cache_path))

            bt_config = BacktestConfig(
                window_bars=params.window_bars,
                warmup_bars=params.warmup_bars,
                step_bars=params.step_bars,
                market_rule=params.market_rule,
                long_only=params.long_only,
                order_expiry_bars=params.order_expiry_bars,
                max_hold_bars=params.max_hold_bars,
                initial_equity=params.initial_equity,
                risk_per_trade_pct=params.risk_per_trade_pct,
                allow_overlapping_positions=params.allow_overlapping_positions,
                stock_name=display_name,
                pricing_preset=params.pricing_preset,
                max_budget_cny=params.max_budget_cny,
            )

            signals: list[dict[str, Any]] = []
            trades_payload: list[dict[str, Any]] = []
            running_cost = 0.0
            running_actionable = 0
            running_filled = 0
            running_cache_hits = 0

            def _on_progress(step_no: int, total_steps: int, bar_idx: int) -> None:
                bar_ts_ms = int(series.bars_asc[bar_idx].ts_open)
                _sync_progress(
                    "simulate",
                    done=step_no,
                    total=total_steps,
                    current_bar_ts_ms=bar_ts_ms,
                    cost_cny=round(running_cost, 6),
                    actionable_count=running_actionable,
                    filled_count=running_filled,
                    cache_hits=running_cache_hits,
                )
                ctx.emit("progress", dict(progress_state))

            def _on_intent(
                bar_idx: int,
                intent: OrderIntent,
                outcome: SimulationOutcome | None,
            ) -> None:
                nonlocal running_cost, running_actionable, running_filled, running_cache_hits
                if intent.from_cache:
                    running_cache_hits += 1
                else:
                    running_cost += max(0.0, intent.cost_cny)

                if outcome is None or not intent.is_actionable:
                    _sync_progress(
                        "simulate",
                        cost_cny=round(running_cost, 6),
                        cache_hits=running_cache_hits,
                    )
                    return

                running_actionable += 1
                trade_id: str | None = None
                if outcome.filled and outcome.trade is not None:
                    running_filled += 1
                    trade_id = f"tr-{running_filled}"
                    trades_payload.append(
                        _trade_to_payload(
                            outcome.trade,
                            trade_id=trade_id,
                            ts_to_idx=ts_to_idx,
                            intent=intent,
                        )
                    )

                signal_id = f"sig-{running_actionable}-{intent.decision_bar_ts_ms}"
                sig_payload = _signal_to_payload(
                    signal_id=signal_id,
                    bar_index=bar_idx,
                    intent=intent,
                    outcome=outcome,
                    engine_kind=params.engine,
                    trade_id=trade_id,
                )
                signals.append(sig_payload)
                _sync_progress(
                    "simulate",
                    cost_cny=round(running_cost, 6),
                    actionable_count=running_actionable,
                    filled_count=running_filled,
                    cache_hits=running_cache_hits,
                )
                ctx.emit(
                    "item_completed",
                    {
                        "signal": sig_payload,
                        "done": progress_state["done"],
                        "total": progress_state["total"],
                        "cost_cny": progress_state["cost_cny"],
                        "actionable_count": running_actionable,
                        "filled_count": running_filled,
                        "cache_hits": running_cache_hits,
                    },
                )

            runner = BacktestRunner(cache=cache)
            report = runner.run(
                series,
                engine,
                bt_config,
                cancel_token=ctx.cancel_token,
                on_progress=_on_progress,
                on_intent=_on_intent,
            )

            if ctx.is_cancelled():
                raise JobCancelledError("Backtest cancelled by user.")

            report_summary = {
                "symbol": report.symbol,
                "display_name": display_name,
                "source": params.source,
                "exchange": params.exchange,
                "timeframe": report.timeframe,
                "engine": params.engine,
                "engine_name": report.engine_name,
                "market_rule": report.market_rule,
                "long_only": report.long_only,
                "step_bars": report.step_bars,
                "window_bars": params.window_bars,
                "start_ts_ms": report.start_ts_ms,
                "end_ts_ms": report.end_ts_ms,
                "total_evaluations": report.total_evaluations,
                "actionable_intents": report.actionable_intents,
                "filled_trades": report.filled_trades,
                "expired_orders": report.expired_orders,
                "win_count": report.win_count,
                "loss_count": report.loss_count,
                "win_rate": round(report.win_rate, 6),
                "profit_factor": (
                    round(report.profit_factor, 4)
                    if report.profit_factor is not None
                    else None
                ),
                "avg_r": round(report.avg_r, 4),
                "expectancy_r": round(report.expectancy_r, 4),
                "initial_equity": round(report.initial_equity, 2),
                "final_equity": round(report.final_equity, 2),
                "total_return_pct": round(report.total_return_pct, 4),
                "max_drawdown_pct": round(report.max_drawdown_pct, 4),
                "total_ai_cost_cny": round(report.total_ai_cost_cny, 6),
                "budget_stopped": report.budget_stopped,
            }

            equity_curve = [
                {
                    "ts_ms": pt.ts_ms,
                    "time": pt.ts_ms // 1000,
                    "equity": round(pt.equity, 2),
                    "drawdown_pct": round(pt.drawdown_pct, 4),
                }
                for pt in report.equity_curve
            ]
            by_cycle = [attr.to_dict() for attr in report.cycle_attribution]

            _sync_progress(
                "completed",
                done=progress_state["total"] or report.total_evaluations,
                total=progress_state["total"] or report.total_evaluations,
                cost_cny=round(report.total_ai_cost_cny, 6),
                actionable_count=report.actionable_intents,
                filled_count=report.filled_trades,
                cache_hits=running_cache_hits,
            )

            artifact_payload: dict[str, Any] = {
                "progress": dict(progress_state),
                "report": report_summary,
                "bars": display_bars,
                "signals": signals,
                "trades": trades_payload,
                "equity_curve": equity_curve,
                "by_cycle": by_cycle,
            }
            artifact_path = self._save_artifact(ctx.job_id, artifact_payload)

            self._store.upsert_job(
                job_id=ctx.job_id,
                kind="backtest",
                status="completed",
                params=sanitize_json_value(params_dict),
                summary=sanitize_json_value(
                    {
                        **report_summary,
                        "cache_hits": running_cache_hits,
                    }
                ),
                artifact_path=str(artifact_path),
            )
            ctx.emit(
                "completed",
                {
                    "status": "completed",
                    "summary": report_summary,
                },
                sticky=True,
            )
            return artifact_payload
        except BaseException as exc:
            is_cancel = (
                isinstance(exc, JobCancelledError)
                or type(exc).__name__ == "CancelledError"
                or ctx.is_cancelled()
            )
            if is_cancel:
                _sync_progress("cancelled")
                self._store.upsert_job(
                    job_id=ctx.job_id,
                    kind="backtest",
                    status="cancelled",
                    params=params_dict,
                    summary={
                        "symbol": params.symbol,
                        "timeframe": params.timeframe,
                        "engine": params.engine,
                        "long_only": params.long_only,
                        "done": progress_state["done"],
                        "total": progress_state["total"],
                    },
                )
                ctx.emit(
                    "cancelled",
                    {
                        "status": "cancelled",
                        "done": progress_state["done"],
                        "total": progress_state["total"],
                    },
                    sticky=True,
                )
                raise JobCancelledError("Backtest job cancelled.") from exc

            safe_msg = sanitize_error_text(str(exc), secrets=tuple(secrets_to_mask))
            err_obj = {"code": "backtest_failed", "message": safe_msg}
            _sync_progress("failed")
            self._store.upsert_job(
                job_id=ctx.job_id,
                kind="backtest",
                status="failed",
                params=params_dict,
                summary={
                    "symbol": params.symbol,
                    "timeframe": params.timeframe,
                    "engine": params.engine,
                    "error": err_obj,
                },
            )
            ctx.emit(
                "failed",
                {
                    "status": "failed",
                    "error": err_obj,
                },
                sticky=True,
            )
            raise RuntimeError(safe_msg) from exc
        finally:
            if tmp_dir_ctx is not None:
                with contextlib.suppress(Exception):
                    tmp_dir_ctx.cleanup()
