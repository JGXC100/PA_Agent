"""Single-symbol streaming analysis service for PA Agent Web (strictly Qt-free).

Coordinates:
- Closed-bar ``KlineFrame`` loading via :class:`~pa_agent.web.market.MarketService`
- Live two-stage analysis via :class:`~pa_agent.orchestrator.TwoStageOrchestrator`
  with desktop-compatible ``records/pending/{Record ID}.json`` persistence
- Live single-stage fast scan via :class:`~pa_agent.scanner.SingleStageScanner`
- Unified SSE event streaming, mid-stream cooperative cancellation, and
  one-click Feishu / PushPlus notifications for actionable trade plans.
"""
from __future__ import annotations

import inspect
import logging
import math
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from pa_agent.ai.adjudicator import StageAdjudicator
from pa_agent.ai.decision_stance import DecisionStance, normalize_stance
from pa_agent.ai.prompt_assembler import (
    PromptAssembler,
    stage1_prompt_txt_files,
    stage2_prompt_txt_files,
)
from pa_agent.ai.provider import AIReply, AIUsage, LLMClient, format_assistant_turn
from pa_agent.ai.router import route_strategy_files
from pa_agent.config.paths import (
    EXPERIENCE_DIR,
    PROMPT_DIR,
    RECORDS_PENDING_DIR,
    SETTINGS_JSON_PATH,
)
from pa_agent.config.settings import (
    AIProviderSettings,
    Settings,
    collect_settings_secrets,
    load_settings,
    provider_api_key_configured,
)
from pa_agent.data.base import IndicatorBundle, KlineBar, KlineFrame
from pa_agent.gui.analysis_presenter import project_analysis_result
from pa_agent.kronos import (
    KronosCancelledError,
    KronosDependencyError,
    KronosError,
    KronosForecastResult,
    KronosService,
    format_kronos_prompt_summary,
)
from pa_agent.notify import feishu_notifier, pushplus_notifier
from pa_agent.orchestrator import TwoStageOrchestrator
from pa_agent.records.analysis_history import (
    compute_incremental_bar_delta,
    find_latest_successful_record,
)
from pa_agent.records.experience_reader import ExperienceReader
from pa_agent.records.pending_writer import PendingWriter
from pa_agent.records.schema import AnalysisRecord
from pa_agent.records.trade_logger import TradeRecordResult, save_trade_record
from pa_agent.scanner import FastScanConfig, FastScanResult, SingleStageScanner
from pa_agent.util.threading import CancelToken, OrchestratorEvent
from pa_agent.web.errors import WebAPIError, sanitize_error_text
from pa_agent.web.jobs import JobCancelledError, JobContext, JobManager, JobSnapshot
from pa_agent.web.kronos_service import KronosWebService
from pa_agent.web.market import ASHARE_FAMILY_SOURCES, MarketService, validate_web_source
from pa_agent.web.presenters import (
    LONG_ONLY_SUPPRESSION_NOTE,
    AnalysisMode,
    is_short_order_decision,
    project_analysis_record,
    project_fast_scan_result,
)
from pa_agent.web.schemas import JobStatus, MarketKlinesResponse, WebSourceKind
from pa_agent.web.store import WebStore, parse_record_file_for_index

logger = logging.getLogger(__name__)

AnalysisStageStatus = Literal[
    "queued",
    "preflight",
    "stage1_started",
    "stage1_retry",
    "stage1_done",
    "stage2_started",
    "stage2_retry",
    "stage2_done",
    "fast_started",
    "fast_done",
    "completed",
    "cancelled",
    "failed",
]

NotifyChannel = Literal["feishu", "pushplus"]

_MAX_STORED_ARTIFACTS = 200


class AnalysisRunRequest(BaseModel):
    """Request payload for ``POST /api/analysis/runs``."""

    source: str = Field(default="ashare")
    symbol: str = Field(..., min_length=1)
    timeframe: str = Field(default="1d", min_length=1)
    bars: int = Field(default=120, ge=10, le=500)
    exchange: str = Field(default="")
    mode: AnalysisMode = Field(default="two_stage")
    decision_stance: DecisionStance | None = Field(default=None)
    long_only: bool | None = Field(default=None)
    use_incremental: bool = Field(default=True)
    include_kronos: bool | None = Field(default=None)
    kronos_pred_len: int | None = Field(default=None, ge=1, le=120)
    kronos_sample_count: int | None = Field(default=None, ge=1, le=30)


class AnalysisRunCreatedResponse(BaseModel):
    """Response payload for ``POST /api/analysis/runs``."""

    job_id: str
    status: JobStatus
    mode: AnalysisMode
    source: WebSourceKind
    symbol: str
    exchange: str
    timeframe: str
    bars: int
    decision_stance: DecisionStance
    long_only: bool
    use_incremental: bool
    include_kronos: bool = False


class AnalysisRunStatusResponse(BaseModel):
    """Snapshot response payload for ``GET /api/analysis/runs/{job_id}``."""

    job_id: str
    status: JobStatus
    mode: AnalysisMode
    source: WebSourceKind
    symbol: str
    display_name: str = ""
    exchange: str = ""
    timeframe: str
    bars: int
    decision_stance: DecisionStance
    long_only: bool
    use_incremental: bool
    include_kronos: bool = False
    kronos_cached: bool = False
    kronos_notice: dict[str, Any] | None = None
    kronos_forecast: dict[str, Any] | None = None
    kronos_alignment: dict[str, Any] | None = None
    current_stage: AnalysisStageStatus
    created_at_ms: int
    started_at_ms: int | None = None
    finished_at_ms: int | None = None
    last_event_id: int = 0
    record_id: str | None = None
    stage1_files: list[str] = Field(default_factory=list)
    stage2_files: list[str] = Field(default_factory=list)
    usage: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None


class AnalysisCancelResponse(BaseModel):
    """Response payload for ``POST /api/analysis/runs/{job_id}/cancel``."""

    job_id: str
    cancelled: bool
    status: JobStatus


class AnalysisNotifyRequest(BaseModel):
    """Optional request payload for ``POST /api/analysis/runs/{job_id}/notify``."""

    channels: list[NotifyChannel] | None = Field(default=None)
    save_trade_record: bool = Field(default=False)


class ChannelPushResult(BaseModel):
    """Per-channel push delivery status."""

    attempted: bool
    sent: bool
    detail: str


class AnalysisNotifyResponse(BaseModel):
    """Response payload for ``POST /api/analysis/runs/{job_id}/notify``."""

    job_id: str
    record_id: str | None = None
    pushed: bool
    channels: dict[NotifyChannel, ChannelPushResult]
    message: str


@dataclass(frozen=True)
class _CompletedRunArtifact:
    job_id: str
    mode: AnalysisMode
    symbol: str
    timeframe: str
    decision_stance: DecisionStance
    model_name: str
    record_id: str | None
    frame: KlineFrame
    decision_inner: dict[str, Any]
    stage2_full: dict[str, Any]
    stage1_diagnosis: dict[str, Any] | None
    projected: dict[str, Any]


def normalize_long_only_record(record: AnalysisRecord) -> tuple[AnalysisRecord, bool]:
    """Suppress an actionable short decision on *record* to ``不下单`` when ``long_only=True``.

    Returns ``(normalized_record, was_suppressed)`` without mutating the input record.
    """
    if record.exception is not None or not isinstance(record.stage2_decision, dict):
        return record, False

    raw_dec = record.stage2_decision.get("decision")
    if not isinstance(raw_dec, dict):
        return record, False

    raw_order_type = str(raw_dec.get("order_type") or "").strip()
    raw_order_dir = str(raw_dec.get("order_direction") or "").strip()
    if not is_short_order_decision(raw_order_type, raw_order_dir):
        return record, False

    normalized = record.model_copy(deep=True)
    s2 = normalized.stage2_decision
    assert isinstance(s2, dict)
    dec = s2.get("decision")
    assert isinstance(dec, dict)

    dec["order_type"] = "不下单"
    dec["no_order_reason"] = LONG_ONLY_SUPPRESSION_NOTE
    dec["long_only_suppressed"] = True
    dec["long_only_note"] = LONG_ONLY_SUPPRESSION_NOTE
    dec["suppressed_order_type"] = raw_order_type
    dec["suppressed_order_direction"] = raw_order_dir or "做空"

    existing_reasoning = str(dec.get("reasoning") or "").strip()
    if LONG_ONLY_SUPPRESSION_NOTE not in existing_reasoning:
        dec["reasoning"] = (
            f"{LONG_ONLY_SUPPRESSION_NOTE}\n\n{existing_reasoning}"
            if existing_reasoning
            else LONG_ONLY_SUPPRESSION_NOTE
        )

    s2["long_only_suppressed"] = True
    s2["long_only_note"] = LONG_ONLY_SUPPRESSION_NOTE
    adjustments = s2.get("decision_adjustments")
    adjustment_entry = {
        "rule": "long_only",
        "from_order_type": raw_order_type,
        "to_order_type": "不下单",
        "reason": LONG_ONLY_SUPPRESSION_NOTE,
    }
    if isinstance(adjustments, list):
        adjustments.append(adjustment_entry)
    else:
        s2["decision_adjustments"] = [adjustment_entry]

    return normalized, True


def frame_from_market_klines(resp: MarketKlinesResponse) -> KlineFrame:
    """Reconstruct a newest-first :class:`KlineFrame` from a closed-bar market snapshot."""
    newest_first = list(reversed(resp.bars))
    bars: list[KlineBar] = []
    ema20: list[float] = []
    atr14: list[float] = []
    for idx, row in enumerate(newest_first, start=1):
        bars.append(
            KlineBar(
                seq=idx,
                ts_open=float(row.ts_open_ms),
                open=float(row.open),
                high=float(row.high),
                low=float(row.low),
                close=float(row.close),
                volume=float(row.volume),
                amount=float(row.amount),
                pct_chg=row.pct_chg,
                closed=True,
            )
        )
        ema20.append(float("nan") if row.ema20 is None else float(row.ema20))
        atr14.append(float("nan") if row.atr14 is None else float(row.atr14))

    return KlineFrame(
        symbol=resp.symbol,
        timeframe=resp.timeframe,
        bars=tuple(bars),
        indicators=IndicatorBundle(ema20=tuple(ema20), atr14=tuple(atr14)),
        snapshot_ts_local_ms=resp.snapshot_ts_local_ms,
    )


class _UsageObserverClient:
    """Thin public proxy around ``LLMClient`` to emit live per-stage usage updates."""

    def __init__(
        self,
        inner: Any,
        *,
        on_usage: Callable[[AIUsage], None],
    ) -> None:
        self._inner = inner
        self._on_usage = on_usage

    @property
    def profile(self) -> Any:
        return getattr(self._inner, "profile", None)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        cancel_token: CancelToken | None = None,
        timeout_s: float = 600.0,
    ) -> AIReply:
        reply: AIReply = self._inner.chat(
            messages,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            cancel_token=cancel_token,
            timeout_s=timeout_s,
        )
        self._on_usage(reply.usage)
        return reply

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        on_reasoning_token: Callable[[str], None] | None = None,
        on_content_token: Callable[[str], None] | None = None,
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        cancel_token: CancelToken | None = None,
        timeout_s: float = 600.0,
    ) -> AIReply:
        reply: AIReply = self._inner.stream_chat(
            messages,
            on_reasoning_token=on_reasoning_token,
            on_content_token=on_content_token,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            cancel_token=cancel_token,
            timeout_s=timeout_s,
        )
        self._on_usage(reply.usage)
        return reply


class _StreamingFastScanClient:
    """Adapter implementing ``ChatClientProtocol`` via ``stream_chat`` for live fast-scan SSE."""

    def __init__(
        self,
        inner: Any,
        *,
        on_reasoning: Callable[[str], None],
        on_content: Callable[[str], None],
    ) -> None:
        self._inner = inner
        self._on_reasoning = on_reasoning
        self._on_content = on_content

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        cancel_token: CancelToken | None = None,
        timeout_s: float = 600.0,
    ) -> AIReply:
        if hasattr(self._inner, "stream_chat"):
            return self._inner.stream_chat(
                messages,
                on_reasoning_token=self._on_reasoning,
                on_content_token=self._on_content,
                thinking=thinking,
                reasoning_effort=reasoning_effort,
                cancel_token=cancel_token,
                timeout_s=timeout_s,
            )
        reply: AIReply = self._inner.chat(
            messages,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            cancel_token=cancel_token,
            timeout_s=timeout_s,
        )
        if reply.reasoning_content:
            self._on_reasoning(reply.reasoning_content)
        if reply.content:
            self._on_content(reply.content)
        return reply


def _fast_scan_notify_payloads(
    fast_result: FastScanResult,
    projected: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Feishu/PushPlus-compatible ``(decision_inner, stage2_full)`` from a fast scan."""
    dec = projected.get("decision") or {}
    decision_inner: dict[str, Any] = {
        "order_type": dec.get("order_type") or "限价单",
        "order_direction": dec.get("order_direction"),
        "entry_price": dec.get("entry_price"),
        "stop_loss_price": dec.get("stop_loss_price"),
        "take_profit_price": dec.get("take_profit_price"),
        "take_profit_price_2": None,
        "trade_confidence": fast_result.score,
        "estimated_win_rate": None,
        "reasoning": fast_result.summary,
        "watch_points": list(fast_result.key_signals),
    }
    stage2_full: dict[str, Any] = {
        "decision": decision_inner,
        "diagnosis_summary": {
            "cycle_position": fast_result.cycle_position,
            "direction": fast_result.direction,
            "key_signals": list(fast_result.key_signals),
        },
        "next_cycle_prediction": {},
    }
    return decision_inner, stage2_full


def _accepts_kwarg(fn: Callable[..., Any], kwarg_name: str) -> bool:
    """Return True if *fn* accepts keyword argument *kwarg_name* or ``**kwargs``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if name == kwarg_name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


class AnalysisService:
    """Coordinates single-symbol streaming analysis runs, cancellation, and notifications."""

    def __init__(
        self,
        *,
        job_manager: JobManager,
        market_service: MarketService,
        store: WebStore | None = None,
        pending_dir: Path | None = None,
        prompt_dir: Path | None = None,
        experience_dir: Path | None = None,
        settings_loader: Callable[[], Settings] | None = None,
        llm_client_factory: Callable[[AIProviderSettings], Any] | None = None,
        orchestrator_factory: Callable[..., Any] | None = None,
        fast_scanner_factory: Callable[..., Any] | None = None,
        kronos_service: KronosWebService | KronosService | None = None,
        feishu_sender: Callable[..., bool] | None = None,
        pushplus_sender: Callable[..., bool] | None = None,
        pushplus_active_check: Callable[[Settings], bool] | None = None,
        trade_record_saver: Callable[..., TradeRecordResult] | None = None,
    ) -> None:
        self._job_manager = job_manager
        self._market_service = market_service
        self._store = store
        self._pending_dir = pending_dir or RECORDS_PENDING_DIR
        self._prompt_dir = prompt_dir or PROMPT_DIR
        self._experience_dir = experience_dir or EXPERIENCE_DIR
        self._settings_loader = settings_loader or (lambda: load_settings(SETTINGS_JSON_PATH))
        self._llm_client_factory = llm_client_factory
        self._orchestrator_factory = orchestrator_factory
        self._fast_scanner_factory = fast_scanner_factory
        self._kronos_service = kronos_service
        self._feishu_sender = feishu_sender or feishu_notifier.send_order_signal
        self._pushplus_sender = pushplus_sender or pushplus_notifier.send_order_signal
        self._pushplus_active_check = pushplus_active_check or pushplus_notifier.pushplus_is_active
        self._trade_record_saver = trade_record_saver or save_trade_record
        self._artifacts: OrderedDict[str, _CompletedRunArtifact] = OrderedDict()
        self._artifacts_lock = threading.Lock()

    def _resolve_kronos_web_service(self) -> KronosWebService:
        if isinstance(self._kronos_service, KronosWebService):
            return self._kronos_service
        core = self._kronos_service if isinstance(self._kronos_service, KronosService) else None
        wrapped = KronosWebService(
            kronos_service=core,
            market_service=self._market_service,
            job_manager=self._job_manager,
        )
        self._kronos_service = wrapped
        return wrapped

    def _store_artifact(self, artifact: _CompletedRunArtifact) -> None:
        with self._artifacts_lock:
            self._artifacts[artifact.job_id] = artifact
            self._artifacts.move_to_end(artifact.job_id)
            while len(self._artifacts) > _MAX_STORED_ARTIFACTS:
                self._artifacts.popitem(last=False)

    def _get_artifact(self, job_id: str) -> _CompletedRunArtifact | None:
        with self._artifacts_lock:
            return self._artifacts.get(job_id)

    def submit_run(self, req: AnalysisRunRequest) -> AnalysisRunCreatedResponse:
        """Validate request parameters and submit an asynchronous analysis job."""
        source = validate_web_source(req.source)
        symbol = req.symbol.strip()
        if not symbol:
            raise WebAPIError(400, "invalid_symbol", "Symbol must not be empty.")
        timeframe = req.timeframe.strip()
        if not timeframe:
            raise WebAPIError(400, "invalid_timeframe", "Timeframe must not be empty.")

        settings = self._settings_loader()
        uses_default_llm = (
            self._llm_client_factory is None
            and (
                (req.mode == "two_stage" and self._orchestrator_factory is None)
                or (req.mode == "fast" and self._fast_scanner_factory is None)
            )
        )
        if uses_default_llm and not provider_api_key_configured(settings):
            raise WebAPIError(
                400,
                "api_key_missing",
                "尚未配置 AI API Key, 请先前往「系统设置」填写后重试。",
            )

        stance: DecisionStance = normalize_stance(
            req.decision_stance or settings.general.decision_stance
        )
        resolved_long_only = (
            req.long_only
            if req.long_only is not None
            else (source in ASHARE_FAMILY_SOURCES)
        )
        resolved_exchange = req.exchange.strip().upper()
        bars = int(req.bars)
        resolved_include_kronos = (
            bool(req.include_kronos)
            if req.include_kronos is not None
            else bool(settings.kronos.inject_into_analysis)
        )
        kronos_pred_len = req.kronos_pred_len
        kronos_sample_count = req.kronos_sample_count

        metadata: dict[str, Any] = {
            "mode": req.mode,
            "source": source,
            "symbol": symbol,
            "display_name": "",
            "exchange": resolved_exchange,
            "timeframe": timeframe,
            "bars": bars,
            "decision_stance": stance,
            "long_only": resolved_long_only,
            "use_incremental": bool(req.use_incremental),
            "include_kronos": resolved_include_kronos,
            "kronos_cached": False,
            "kronos_notice": None,
            "kronos_forecast": None,
            "current_stage": "queued",
            "record_id": None,
            "stage1_files": [],
            "stage2_files": [],
            "usage": None,
            "partial_result": None,
            "error_detail": None,
        }

        def _worker(ctx: JobContext) -> dict[str, Any]:
            return self._execute_run(
                ctx,
                source=source,
                symbol=symbol,
                exchange=resolved_exchange,
                timeframe=timeframe,
                bars=bars,
                mode=req.mode,
                decision_stance=stance,
                long_only=resolved_long_only,
                use_incremental=bool(req.use_incremental),
                include_kronos=resolved_include_kronos,
                kronos_pred_len=kronos_pred_len,
                kronos_sample_count=kronos_sample_count,
            )

        snapshot = self._job_manager.submit("analysis", _worker, metadata=metadata)
        return AnalysisRunCreatedResponse(
            job_id=snapshot.job_id,
            status=snapshot.status,
            mode=req.mode,
            source=source,
            symbol=symbol,
            exchange=resolved_exchange,
            timeframe=timeframe,
            bars=bars,
            decision_stance=stance,
            long_only=resolved_long_only,
            use_incremental=bool(req.use_incremental),
            include_kronos=resolved_include_kronos,
        )

    def get_run(self, job_id: str) -> AnalysisRunStatusResponse:
        """Return the current status and terminal result snapshot for *job_id*."""
        snap = self._require_analysis_job(job_id)
        meta = snap.metadata
        result_payload = snap.result if isinstance(snap.result, dict) else meta.get("partial_result")
        error_payload = meta.get("error_detail") or snap.error
        kronos_forecast = (
            result_payload.get("kronos_forecast")
            if isinstance(result_payload, dict) and result_payload.get("kronos_forecast") is not None
            else meta.get("kronos_forecast")
        )
        kronos_alignment = (
            result_payload.get("kronos_alignment")
            if isinstance(result_payload, dict)
            else None
        )
        kronos_notice = meta.get("kronos_notice")
        return AnalysisRunStatusResponse(
            job_id=snap.job_id,
            status=snap.status,
            mode=meta.get("mode", "two_stage"),
            source=meta.get("source", "ashare"),
            symbol=str(meta.get("symbol", "")),
            display_name=str(meta.get("display_name", "")),
            exchange=str(meta.get("exchange", "")),
            timeframe=str(meta.get("timeframe", "1d")),
            bars=int(meta.get("bars", 120)),
            decision_stance=normalize_stance(meta.get("decision_stance")),
            long_only=bool(meta.get("long_only", True)),
            use_incremental=bool(meta.get("use_incremental", True)),
            include_kronos=bool(meta.get("include_kronos", False)),
            kronos_cached=bool(meta.get("kronos_cached", False)),
            kronos_notice=kronos_notice if isinstance(kronos_notice, dict) else None,
            kronos_forecast=kronos_forecast if isinstance(kronos_forecast, dict) else None,
            kronos_alignment=kronos_alignment if isinstance(kronos_alignment, dict) else None,
            current_stage=meta.get("current_stage", snap.status),
            created_at_ms=snap.created_at_ms,
            started_at_ms=snap.started_at_ms,
            finished_at_ms=snap.finished_at_ms,
            last_event_id=snap.last_event_id,
            record_id=meta.get("record_id"),
            stage1_files=list(meta.get("stage1_files") or []),
            stage2_files=list(meta.get("stage2_files") or []),
            usage=meta.get("usage"),
            result=result_payload if isinstance(result_payload, dict) else None,
            error=error_payload if isinstance(error_payload, dict) else None,
        )

    def cancel_run(self, job_id: str) -> AnalysisCancelResponse:
        """Trigger cooperative ``CancelToken.set()`` for *job_id*."""
        self._require_analysis_job(job_id)
        cancelled = self._job_manager.cancel(job_id)
        updated = self._require_analysis_job(job_id)
        return AnalysisCancelResponse(
            job_id=job_id,
            cancelled=cancelled,
            status=updated.status,
        )

    def notify_run(
        self,
        job_id: str,
        req: AnalysisNotifyRequest | None = None,
    ) -> AnalysisNotifyResponse:
        """Push an actionable trade plan from a completed run to Feishu and/or PushPlus."""
        snap = self._require_analysis_job(job_id)
        if snap.status != "completed":
            raise WebAPIError(
                409,
                "analysis_not_completed",
                f"Analysis job {job_id} is not completed (status={snap.status}).",
            )

        artifact = self._get_artifact(job_id)
        if artifact is None:
            raise WebAPIError(
                404,
                "analysis_artifact_unavailable",
                f"Analysis result artifact for job {job_id} is no longer in memory.",
            )

        decision_view = artifact.projected.get("decision") or {}
        if not decision_view.get("actionable"):
            raise WebAPIError(
                400,
                "not_actionable",
                "当前分析结果为观望或已受约束屏蔽, 无可推送的下单计划。",
            )

        settings = self._settings_loader()
        requested_channels: list[NotifyChannel] = list(
            req.channels if (req and req.channels) else ("feishu", "pushplus")
        )

        chart_image_path: Path | None = None
        if req and req.save_trade_record:
            try:
                saved = self._trade_record_saver(
                    decision_inner=artifact.decision_inner,
                    stage2_full=artifact.stage2_full,
                    stage1_diagnosis=artifact.stage1_diagnosis,
                    frame=artifact.frame,
                    meta_symbol=artifact.symbol,
                    meta_timeframe=artifact.timeframe,
                    decision_stance=artifact.decision_stance,
                    model_name=artifact.model_name,
                    structure_flip_cooldown_bars=settings.general.structure_flip_cooldown_bars,
                )
                chart_image_path = saved.chart_image_path
            except Exception as exc:
                logger.warning("Optional trade record save failed during web notify: %s", exc)

        channel_results: dict[NotifyChannel, ChannelPushResult] = {}

        if "feishu" in requested_channels:
            feishu_cfg = settings.feishu
            if not feishu_cfg.enabled:
                channel_results["feishu"] = ChannelPushResult(
                    attempted=False,
                    sent=False,
                    detail="飞书通知未启用",
                )
            elif not (feishu_cfg.webhook_url or "").strip():
                channel_results["feishu"] = ChannelPushResult(
                    attempted=False,
                    sent=False,
                    detail="未配置飞书 Webhook URL",
                )
            else:
                try:
                    ok = bool(
                        self._feishu_sender(
                            decision_inner=artifact.decision_inner,
                            stage2_full=artifact.stage2_full,
                            symbol=artifact.symbol,
                            timeframe=artifact.timeframe,
                            chart_image_path=chart_image_path,
                            settings=settings,
                        )
                    )
                    channel_results["feishu"] = ChannelPushResult(
                        attempted=True,
                        sent=ok,
                        detail="推送成功" if ok else "飞书接口返回失败, 请检查配置与日志",
                    )
                except Exception as exc:
                    msg = sanitize_error_text(
                        str(exc), secrets=collect_settings_secrets(settings)
                    )
                    channel_results["feishu"] = ChannelPushResult(
                        attempted=True,
                        sent=False,
                        detail=f"飞书推送异常: {msg}",
                    )

        if "pushplus" in requested_channels:
            if not self._pushplus_active_check(settings):
                channel_results["pushplus"] = ChannelPushResult(
                    attempted=False,
                    sent=False,
                    detail="PushPlus 未启用或未配置 Token",
                )
            else:
                try:
                    ok = bool(
                        self._pushplus_sender(
                            decision_inner=artifact.decision_inner,
                            stage2_full=artifact.stage2_full,
                            symbol=artifact.symbol,
                            timeframe=artifact.timeframe,
                            settings=settings,
                        )
                    )
                    channel_results["pushplus"] = ChannelPushResult(
                        attempted=True,
                        sent=ok,
                        detail="推送成功" if ok else "PushPlus 接口返回失败, 请检查 Token",
                    )
                except Exception as exc:
                    msg = sanitize_error_text(
                        str(exc), secrets=collect_settings_secrets(settings)
                    )
                    channel_results["pushplus"] = ChannelPushResult(
                        attempted=True,
                        sent=False,
                        detail=f"PushPlus 推送异常: {msg}",
                    )

        any_sent = any(res.sent for res in channel_results.values())
        any_attempted = any(res.attempted for res in channel_results.values())
        if any_sent:
            sent_names = [ch for ch, res in channel_results.items() if res.sent]
            summary = f"已推送至: {', '.join(sent_names)}"
        elif not any_attempted:
            summary = "未检测到已启用并完成配置的飞书或 PushPlus 推送通道"
        else:
            summary = "推送失败, 请检查通知配置或网络连接"

        return AnalysisNotifyResponse(
            job_id=job_id,
            record_id=artifact.record_id,
            pushed=any_sent,
            channels=channel_results,
            message=summary,
        )

    def require_stream_job(self, job_id: str) -> JobSnapshot:
        """Ensure *job_id* exists and belongs to the single-symbol analysis kind."""
        return self._require_analysis_job(job_id)

    def _require_analysis_job(self, job_id: str) -> JobSnapshot:
        snap = self._job_manager.get_job(job_id)
        if snap is None or snap.kind != "analysis":
            raise WebAPIError(404, "job_not_found", f"Analysis job {job_id!r} not found.")
        return snap

    def _emit_stage(
        self,
        ctx: JobContext,
        stage: AnalysisStageStatus,
        *,
        mode: AnalysisMode,
        message: str = "",
    ) -> None:
        ctx.update_metadata(current_stage=stage)
        ctx.emit(
            "stage_status",
            {
                "stage": stage,
                "mode": mode,
                "message": message,
            },
            sticky=True,
        )

    def _run_kronos_preflight(
        self,
        ctx: JobContext,
        *,
        kline_resp: MarketKlinesResponse,
        frame: KlineFrame,
        run_settings: Settings,
        mode: AnalysisMode,
        kronos_pred_len: int | None,
        kronos_sample_count: int | None,
        secrets: tuple[str, ...],
    ) -> tuple[KronosForecastResult | None, str | None]:
        """Reuse cached Kronos forecast or execute preflight inference with graceful fallback."""
        if not frame.bars:
            return None, None
        k1_ts_open_ms = int(frame.bars[0].ts_open)
        kronos_web = self._resolve_kronos_web_service()

        def _on_kronos_stage(
            _stage: str,
            message: str,
            _extra: dict[str, Any],
        ) -> None:
            self._emit_stage(
                ctx,
                "preflight",
                mode=mode,
                message=message or "正在运行 Kronos K 线预测…",
            )

        try:
            kronos_result, is_cached = kronos_web.run_or_reuse_forecast(
                source=kline_resp.source,
                symbol=kline_resp.symbol,
                timeframe=kline_resp.timeframe,
                exchange=kline_resp.exchange,
                k1_ts_open_ms=k1_ts_open_ms,
                settings=run_settings.kronos,
                pred_len=kronos_pred_len,
                sample_count=kronos_sample_count,
                force_refresh=False,
                reuse_analysis_cache=True,
                cancel_token=ctx.cancel_token,
                on_stage=_on_kronos_stage,
            )
        except (JobCancelledError, KronosCancelledError) as exc:
            self._emit_stage(ctx, "cancelled", mode=mode, message="用户已取消分析")
            raise JobCancelledError("Cancelled during Kronos preflight") from exc
        except BaseException as exc:
            if ctx.is_cancelled() or type(exc).__name__ == "CancelledError":
                self._emit_stage(ctx, "cancelled", mode=mode, message="用户已取消分析")
                raise JobCancelledError("Cancelled during Kronos preflight") from exc
            if not isinstance(exc, Exception):
                raise

            err_code = (
                exc.code
                if isinstance(exc, (KronosError, WebAPIError))
                else "kronos_preflight_failed"
            )

            raw_reason = str(exc) or type(exc).__name__
            clean_reason = sanitize_error_text(raw_reason, secrets=secrets)
            notice_obj: dict[str, Any] = {
                "level": "warning",
                "code": err_code,
                "message": f"Kronos 参考预测不可用, 已自动回退纯价格行为分析: {clean_reason}",
            }
            if isinstance(exc, KronosDependencyError):
                notice_obj["install_hint"] = exc.install_hint
                notice_obj["missing_packages"] = list(exc.missing_packages)

            logger.warning("Kronos preflight degraded to pure PA [%s]: %s", err_code, clean_reason)
            ctx.update_metadata(kronos_notice=notice_obj)
            ctx.emit("kronos_notice", notice_obj, sticky=True)
            self._emit_stage(ctx, "preflight", mode=mode, message=notice_obj["message"])
            return None, None

        if ctx.is_cancelled():
            self._emit_stage(ctx, "cancelled", mode=mode, message="用户已取消分析")
            raise JobCancelledError("Cancelled after Kronos preflight")

        summary_text = format_kronos_prompt_summary(kronos_result)
        forecast_dict = kronos_result.model_dump(mode="json")
        status_msg = (
            "命中 Kronos 缓存, 已复用预测参考 (即将进入 AI 分析)"
            if is_cached
            else "Kronos 预测完成, 已生成阶段二参考摘要"
        )
        ctx.update_metadata(kronos_forecast=forecast_dict, kronos_cached=is_cached)
        self._emit_stage(ctx, "preflight", mode=mode, message=status_msg)
        ctx.emit(
            "kronos_forecast",
            {
                "cached": is_cached,
                "forecast": forecast_dict,
                "message": status_msg,
            },
            sticky=True,
        )
        return kronos_result, summary_text

    def _execute_run(
        self,
        ctx: JobContext,
        *,
        source: WebSourceKind,
        symbol: str,
        exchange: str,
        timeframe: str,
        bars: int,
        mode: AnalysisMode,
        decision_stance: DecisionStance,
        long_only: bool,
        use_incremental: bool,
        include_kronos: bool = False,
        kronos_pred_len: int | None = None,
        kronos_sample_count: int | None = None,
    ) -> dict[str, Any]:
        settings = self._settings_loader()
        run_settings = settings.model_copy(deep=True)
        run_settings.general.decision_stance = decision_stance
        secrets = collect_settings_secrets(run_settings)

        if ctx.is_cancelled():
            self._emit_stage(ctx, "cancelled", mode=mode, message="任务已取消")
            raise JobCancelledError("Cancelled before preflight")

        self._emit_stage(
            ctx,
            "preflight",
            mode=mode,
            message=f"正在拉取 {symbol} ({timeframe}) 已收盘 K 线快照…",
        )
        try:
            kline_resp = self._market_service.fetch_klines(
                source=source,
                symbol=symbol,
                timeframe=timeframe,
                bars=bars,
                exchange=exchange,
            )
        except Exception as exc:
            clean_msg = sanitize_error_text(str(exc), secrets=secrets)
            code = exc.code if isinstance(exc, WebAPIError) else "market_fetch_failed"
            err_obj = {"code": code, "message": clean_msg, "stage": "preflight", "detail": None}
            ctx.update_metadata(error_detail=err_obj)
            ctx.emit("error", err_obj, sticky=True)
            self._emit_stage(ctx, "failed", mode=mode, message=clean_msg)
            raise RuntimeError(clean_msg) from exc

        ctx.update_metadata(
            symbol=kline_resp.symbol,
            display_name=kline_resp.display_name,
            exchange=kline_resp.exchange,
            bars=kline_resp.bar_count,
        )
        frame = frame_from_market_klines(kline_resp)

        if ctx.is_cancelled():
            self._emit_stage(ctx, "cancelled", mode=mode, message="任务已取消")
            raise JobCancelledError("Cancelled after preflight")

        kronos_forecast: KronosForecastResult | None = None
        kronos_summary_text: str | None = None
        if include_kronos:
            kronos_forecast, kronos_summary_text = self._run_kronos_preflight(
                ctx,
                kline_resp=kline_resp,
                frame=frame,
                run_settings=run_settings,
                mode=mode,
                kronos_pred_len=kronos_pred_len,
                kronos_sample_count=kronos_sample_count,
                secrets=secrets,
            )

        if mode == "fast":
            return self._execute_fast_scan(
                ctx,
                frame=frame,
                run_settings=run_settings,
                decision_stance=decision_stance,
                long_only=long_only,
                secrets=secrets,
                kronos_forecast=kronos_forecast,
                kronos_summary_text=kronos_summary_text,
            )
        return self._execute_two_stage(
            ctx,
            frame=frame,
            run_settings=run_settings,
            decision_stance=decision_stance,
            long_only=long_only,
            use_incremental=use_incremental,
            secrets=secrets,
            kronos_forecast=kronos_forecast,
            kronos_summary_text=kronos_summary_text,
        )

    def _build_llm_client(self, provider_settings: AIProviderSettings) -> Any:
        if self._llm_client_factory is not None:
            return self._llm_client_factory(provider_settings)
        return LLMClient(provider_settings)

    def _sync_records_index(self) -> None:
        if self._store is None:
            return
        try:
            self._store.sync_records_dir(self._pending_dir)
        except Exception as exc:
            logger.warning("Failed to refresh SQLite records index after analysis save: %s", exc)

    def _execute_two_stage(
        self,
        ctx: JobContext,
        *,
        frame: KlineFrame,
        run_settings: Settings,
        decision_stance: DecisionStance,
        long_only: bool,
        use_incremental: bool,
        secrets: tuple[str, ...],
        kronos_forecast: KronosForecastResult | None = None,
        kronos_summary_text: str | None = None,
    ) -> dict[str, Any]:
        stage_state: dict[str, Any] = {
            "cancelled": False,
            "failed_stage": None,
            "current_stage_key": "stage1",
            "prompt_tokens": 0,
            "cached_prompt_tokens": 0,
            "completion_tokens": 0,
            "stage1_cache_hit_pct": None,
            "stage2_cache_hit_pct": None,
        }

        def _on_live_usage(usage: AIUsage) -> None:
            stage_state["prompt_tokens"] += int(usage.prompt_tokens or 0)
            stage_state["cached_prompt_tokens"] += int(usage.cached_prompt_tokens or 0)
            stage_state["completion_tokens"] += int(usage.completion_tokens or 0)
            p = int(usage.prompt_tokens or 0)
            c = int(usage.cached_prompt_tokens or 0)
            hit_pct = round((c / p) * 100.0, 1) if p > 0 else 0.0
            cur_key = stage_state["current_stage_key"]
            if cur_key == "stage1":
                stage_state["stage1_cache_hit_pct"] = hit_pct
            elif cur_key == "stage2":
                stage_state["stage2_cache_hit_pct"] = hit_pct
            tot_p = stage_state["prompt_tokens"]
            tot_c = stage_state["cached_prompt_tokens"]
            tot_comp = stage_state["completion_tokens"]
            tot_hit = round((tot_c / tot_p) * 100.0, 1) if tot_p > 0 else 0.0
            usage_payload = {
                "stage": cur_key,
                "prompt_tokens": tot_p,
                "cached_prompt_tokens": tot_c,
                "completion_tokens": tot_comp,
                "total_tokens": tot_p + tot_comp,
                "cache_hit_rate_pct": tot_hit,
                "stage1_cache_hit_pct": stage_state["stage1_cache_hit_pct"],
                "stage2_cache_hit_pct": stage_state["stage2_cache_hit_pct"],
                "cost_cny": None,
            }
            ctx.update_metadata(usage=usage_payload)
            ctx.emit("usage", usage_payload, sticky=True)

        pending_writer = PendingWriter(
            pending_dir=self._pending_dir,
            event_bus=None,
            api_key=run_settings.provider.api_key,
        )

        if self._orchestrator_factory is not None:
            orchestrator = self._orchestrator_factory(
                run_settings=run_settings,
                pending_writer=pending_writer,
                frame=frame,
            )
        else:
            raw_client = self._build_llm_client(run_settings.provider)
            observed_client = _UsageObserverClient(raw_client, on_usage=_on_live_usage)
            exp_reader = ExperienceReader(self._experience_dir)
            assembler = PromptAssembler(
                self._prompt_dir,
                experience_reader=exp_reader,
                prompt_settings=run_settings.prompt,
            )
            adjudicator = StageAdjudicator(
                run_settings.validation,
                format_assistant_turn=lambda c, r: format_assistant_turn(
                    run_settings.provider, c, r
                ),
            )
            orchestrator = TwoStageOrchestrator(
                client=observed_client,  # type: ignore[arg-type]
                assembler=assembler,
                router=route_strategy_files,
                adjudicator=adjudicator,
                pending_writer=pending_writer,
                exp_reader=exp_reader,
                settings=run_settings,
            )

        previous_record: AnalysisRecord | None = None
        incremental_new_bar_count: int | None = None
        if use_incremental:
            prev = find_latest_successful_record(
                symbol=frame.symbol,
                timeframe=frame.timeframe,
                directory=self._pending_dir,
            )
            if prev is not None:
                previous_record = prev
                delta = compute_incremental_bar_delta(frame, prev)
                max_new = int(run_settings.general.incremental_max_new_bars or 10)
                if delta is not None and 0 < delta.new_count <= max_new:
                    incremental_new_bar_count = delta.new_count

        stage1_files = list(stage1_prompt_txt_files())

        def _on_event(ev: OrchestratorEvent) -> None:
            if ev == OrchestratorEvent.Stage1Started:
                stage_state["current_stage_key"] = "stage1"
                ctx.update_metadata(stage1_files=stage1_files)
                self._emit_stage(ctx, "stage1_started", mode="two_stage", message="阶段一: 市场诊断中…")
                ctx.emit(
                    "stage_files",
                    {"stage": "stage1", "files": stage1_files, "strategy_files": []},
                    sticky=True,
                )
            elif ev == OrchestratorEvent.Stage1Retry:
                self._emit_stage(ctx, "stage1_retry", mode="two_stage", message="阶段一自动纠偏重试中…")
            elif ev == OrchestratorEvent.Stage1Done:
                self._emit_stage(ctx, "stage1_done", mode="two_stage", message="阶段一市场诊断完成")
            elif ev == OrchestratorEvent.Stage1Failed:
                stage_state["failed_stage"] = "stage1"
            elif ev == OrchestratorEvent.Stage2Started:
                stage_state["current_stage_key"] = "stage2"
                self._emit_stage(ctx, "stage2_started", mode="two_stage", message="阶段二: 交易决策中…")
            elif ev == OrchestratorEvent.Stage2Retry:
                self._emit_stage(ctx, "stage2_retry", mode="two_stage", message="阶段二自动纠偏重试中…")
            elif ev == OrchestratorEvent.Stage2Done:
                self._emit_stage(ctx, "stage2_done", mode="two_stage", message="阶段二交易决策完成")
            elif ev == OrchestratorEvent.Stage2Failed:
                stage_state["failed_stage"] = "stage2"
            elif ev == OrchestratorEvent.InsufficientData:
                stage_state["failed_stage"] = "preflight"
            elif ev == OrchestratorEvent.Cancelled:
                stage_state["cancelled"] = True

        def _on_stage2_files(strategy_files: list[str]) -> None:
            files = list(stage2_prompt_txt_files(strategy_files))
            ctx.update_metadata(stage2_files=files)
            ctx.emit(
                "stage_files",
                {
                    "stage": "stage2",
                    "files": files,
                    "strategy_files": list(strategy_files),
                },
                sticky=True,
            )

        def _emit_delta(event_name: str, chunk: str) -> None:
            if chunk:
                ctx.emit(event_name, {"delta": chunk}, sticky=False)

        kronos_forecast_dict = (
            kronos_forecast.model_dump(mode="json") if kronos_forecast is not None else None
        )

        try:
            submit_kwargs: dict[str, Any] = {
                "on_stage1_reasoning": lambda tok: _emit_delta("stage1_reasoning", tok),
                "on_stage1_content": lambda tok: _emit_delta("stage1_content", tok),
                "on_stage2_reasoning": lambda tok: _emit_delta("stage2_reasoning", tok),
                "on_stage2_content": lambda tok: _emit_delta("stage2_content", tok),
                "on_stage2_files": _on_stage2_files,
                "previous_record": previous_record,
                "incremental_new_bar_count": incremental_new_bar_count,
            }
            if kronos_summary_text is not None and _accepts_kwarg(
                orchestrator.submit, "kronos_summary_text"
            ):
                submit_kwargs["kronos_summary_text"] = kronos_summary_text
            if kronos_forecast_dict is not None and _accepts_kwarg(
                orchestrator.submit, "kronos_forecast"
            ):
                submit_kwargs["kronos_forecast"] = kronos_forecast_dict

            record: AnalysisRecord = orchestrator.submit(
                frame,
                ctx.cancel_token,
                _on_event,
                **submit_kwargs,
            )
        except BaseException as exc:
            if ctx.is_cancelled() or type(exc).__name__ == "CancelledError":
                self._sync_records_index()
                self._emit_stage(ctx, "cancelled", mode="two_stage", message="用户已取消分析")
                raise JobCancelledError("Analysis cancelled") from exc
            if isinstance(exc, Exception) and hasattr(orchestrator, "persist_program_error"):
                if kronos_forecast_dict is not None and _accepts_kwarg(
                    orchestrator.persist_program_error, "kronos_forecast"
                ):
                    orchestrator.persist_program_error(
                        frame, exc, kronos_forecast=kronos_forecast_dict
                    )
                else:
                    orchestrator.persist_program_error(frame, exc)
            self._sync_records_index()
            clean_msg = sanitize_error_text(str(exc), secrets=secrets)
            err_obj = {
                "code": "analysis_runtime_error",
                "message": clean_msg,
                "stage": stage_state["current_stage_key"],
                "detail": None,
            }
            ctx.update_metadata(error_detail=err_obj)
            ctx.emit("error", err_obj, sticky=True)
            self._emit_stage(ctx, "failed", mode="two_stage", message=clean_msg)
            raise RuntimeError(clean_msg) from exc

        if long_only and not (stage_state["cancelled"] or ctx.is_cancelled()):
            record, was_suppressed = normalize_long_only_record(record)
            if was_suppressed:
                saved_path = pending_writer.save_full(record)
                if self._store is not None and saved_path.is_file():
                    try:
                        self._store.upsert_record_meta(parse_record_file_for_index(saved_path))
                    except Exception as exc:
                        logger.warning(
                            "Failed to upsert normalized long_only record meta: %s", exc
                        )

        ctx.update_metadata(record_id=record.record_id)
        self._sync_records_index()

        if stage_state["cancelled"] or ctx.is_cancelled():
            self._emit_stage(ctx, "cancelled", mode="two_stage", message="用户已取消分析")
            raise JobCancelledError("Analysis cancelled")

        raw_proj = project_analysis_result(
            record,
            settings=run_settings,
            frame=frame,
            previous_record=previous_record,
        )
        projected = project_analysis_record(
            record,
            settings=run_settings,
            frame=frame,
            previous_record=previous_record,
            long_only=long_only,
            secrets=secrets,
            projection=raw_proj,
            kronos_forecast=kronos_forecast,
        )
        ctx.update_metadata(
            usage=projected["usage"],
            stage1_files=projected["prompt_files"]["stage1_files"],
            stage2_files=projected["prompt_files"]["stage2_files"],
        )

        if record.exception is not None:
            exc_view = projected.get("exception") or {}
            err_msg = str(
                exc_view.get("detail")
                or exc_view.get("headline")
                or record.exception.get("message")
                or "分析执行失败"
            )
            err_msg = sanitize_error_text(err_msg, secrets=secrets)
            err_code = str(record.exception.get("type") or "analysis_failed")
            err_stage = str(record.exception.get("stage") or stage_state["failed_stage"] or "unknown")
            err_obj = {
                "code": err_code,
                "message": err_msg,
                "stage": err_stage,
                "detail": exc_view or None,
            }
            ctx.update_metadata(partial_result=projected, error_detail=err_obj)
            ctx.emit("usage", {"stage": "total", **projected["usage"]}, sticky=True)
            ctx.emit("error", err_obj, sticky=True)
            self._emit_stage(ctx, "failed", mode="two_stage", message=err_msg)
            raise RuntimeError(err_msg)

        # Store raw projection pieces for one-click Feishu/PushPlus notification
        if raw_proj.decision_inner is not None and raw_proj.stage2_full is not None:
            self._store_artifact(
                _CompletedRunArtifact(
                    job_id=ctx.job_id,
                    mode="two_stage",
                    symbol=frame.symbol,
                    timeframe=frame.timeframe,
                    decision_stance=decision_stance,
                    model_name=run_settings.provider.model,
                    record_id=record.record_id,
                    frame=frame,
                    decision_inner=dict(raw_proj.decision_inner),
                    stage2_full=dict(raw_proj.stage2_full),
                    stage1_diagnosis=dict(raw_proj.stage1_diagnosis),
                    projected=projected,
                )
            )

        ctx.emit("usage", {"stage": "total", **projected["usage"]}, sticky=True)
        ctx.emit(
            "result",
            {
                "mode": "two_stage",
                "record_id": record.record_id,
                "result": projected,
            },
            sticky=True,
        )
        self._emit_stage(ctx, "completed", mode="two_stage", message="两阶段精析完成")
        return projected

    def _execute_fast_scan(
        self,
        ctx: JobContext,
        *,
        frame: KlineFrame,
        run_settings: Settings,
        decision_stance: DecisionStance,
        long_only: bool,
        secrets: tuple[str, ...],
        kronos_forecast: KronosForecastResult | None = None,
        kronos_summary_text: str | None = None,
    ) -> dict[str, Any]:
        fast_cfg = FastScanConfig(
            long_only=long_only,
            decision_stance=decision_stance,
            max_bars=min(60, max(20, len(frame.bars))),
            thinking=run_settings.provider.thinking,
            reasoning_effort=run_settings.provider.reasoning_effort,
        )

        reasoning_chunks: list[str] = []
        content_chunks: list[str] = []

        def _on_reasoning(tok: str) -> None:
            if tok:
                reasoning_chunks.append(tok)
                ctx.emit("stage1_reasoning", {"delta": tok}, sticky=False)

        def _on_content(tok: str) -> None:
            if tok:
                content_chunks.append(tok)
                ctx.emit("stage1_content", {"delta": tok}, sticky=False)

        self._emit_stage(ctx, "fast_started", mode="fast", message="单阶段极速筛查中…")
        ctx.update_metadata(stage1_files=["FAST_SCAN_SYSTEM_PROMPT"])
        ctx.emit(
            "stage_files",
            {"stage": "stage1", "files": ["FAST_SCAN_SYSTEM_PROMPT"], "strategy_files": []},
            sticky=True,
        )

        if self._fast_scanner_factory is not None:
            scanner = self._fast_scanner_factory(
                fast_config=fast_cfg,
                run_settings=run_settings,
                on_reasoning=_on_reasoning,
                on_content=_on_content,
            )
        else:
            raw_client = self._build_llm_client(run_settings.provider)
            stream_client = _StreamingFastScanClient(
                raw_client,
                on_reasoning=_on_reasoning,
                on_content=_on_content,
            )
            scanner = SingleStageScanner(stream_client, fast_cfg)

        scan_kwargs: dict[str, Any] = {"cancel_token": ctx.cancel_token}
        if kronos_summary_text is not None and _accepts_kwarg(
            scanner.scan_one, "kronos_summary_text"
        ):
            scan_kwargs["kronos_summary_text"] = kronos_summary_text

        fast_result: FastScanResult = scanner.scan_one(
            frame,
            **scan_kwargs,
        )

        if ctx.is_cancelled() or fast_result.error.startswith("CancelledError"):
            self._emit_stage(ctx, "cancelled", mode="fast", message="用户已取消快扫")
            raise JobCancelledError("Fast scan cancelled")

        projected = project_fast_scan_result(
            fast_result,
            frame=frame,
            decision_stance=decision_stance,
            long_only=long_only,
            reasoning="".join(reasoning_chunks),
            raw_content="".join(content_chunks),
            secrets=secrets,
            kronos_forecast=kronos_forecast,
        )
        ctx.update_metadata(usage=projected["usage"])

        if fast_result.error:
            clean_err = sanitize_error_text(fast_result.error, secrets=secrets)
            err_obj = {
                "code": "fast_scan_failed",
                "message": clean_err,
                "stage": "fast",
                "detail": projected.get("exception"),
            }
            ctx.update_metadata(partial_result=projected, error_detail=err_obj)
            ctx.emit("error", err_obj, sticky=True)
            self._emit_stage(ctx, "failed", mode="fast", message=clean_err)
            raise RuntimeError(clean_err)

        self._emit_stage(ctx, "fast_done", mode="fast", message="单阶段极速筛查完成")

        if not math.isnan(fast_result.cost_cny):
            ctx.emit("usage", {"stage": "fast", **projected["usage"]}, sticky=True)

        dec_inner, s2_full = _fast_scan_notify_payloads(fast_result, projected)
        self._store_artifact(
            _CompletedRunArtifact(
                job_id=ctx.job_id,
                mode="fast",
                symbol=frame.symbol,
                timeframe=frame.timeframe,
                decision_stance=decision_stance,
                model_name=run_settings.provider.model,
                record_id=None,
                frame=frame,
                decision_inner=dec_inner,
                stage2_full=s2_full,
                stage1_diagnosis=None,
                projected=projected,
            )
        )

        ctx.emit(
            "result",
            {
                "mode": "fast",
                "record_id": None,
                "result": projected,
            },
            sticky=True,
        )
        self._emit_stage(ctx, "completed", mode="fast", message="单阶段极速筛查完成")
        return projected
