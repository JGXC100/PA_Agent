"""Historical records index, snapshot replay, and follow-up service (strictly Qt-free).

Provides:
- Fast incremental SQLite-backed listing, filtering, pagination, and deletion of
  both Web-created and legacy PyQt6 desktop ``records/pending/{Record ID}.json`` files.
- Qt-free historical K-line snapshot reconstruction (ascending Unix seconds + EMA20 +
  ATR14 + A-share limit labels) without touching ``pa_agent.demo.record_loader``.
- Unified analysis projection via :func:`pa_agent.web.presenters.project_analysis_record`.
- Persisted ``{Record ID}.followups.jsonl`` reading and streaming ``FreeChatSession`` turns.
"""
from __future__ import annotations

import json
import logging
import math
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel, Field, ValidationError

from pa_agent.ai.cycle_enums import format_cycle_with_direction, format_trend_label
from pa_agent.ai.market_features import build_program_features_dict
from pa_agent.ai.prompt_assembler import PromptAssembler
from pa_agent.ai.provider import AIReply, AIUsage, CancelledError, LLMClient
from pa_agent.ai.provider_errors import classify_call_error
from pa_agent.config.paths import PROMPT_DIR, RECORDS_PENDING_DIR, SETTINGS_JSON_PATH
from pa_agent.config.settings import (
    AIProviderSettings,
    Settings,
    load_settings,
    provider_api_key_configured,
)
from pa_agent.data.ashare_limits import limit_labels_for_frame
from pa_agent.data.base import KlineBar, KlineFrame
from pa_agent.data.datetime_ts import ts_open_to_ms
from pa_agent.data.snapshot import compute_indicators
from pa_agent.orchestrator import FreeChatSession
from pa_agent.records.analysis_history import invalidate_latest_record_cache
from pa_agent.records.pending_writer import PendingWriter
from pa_agent.records.schema import AnalysisRecord, FollowupTurn
from pa_agent.util.timefmt import now_local_ms
from pa_agent.web.errors import WebAPIError, sanitize_error_text
from pa_agent.web.jobs import JobCancelledError, JobContext, JobManager, JobSnapshot
from pa_agent.web.market import VALID_LIMIT_LABELS
from pa_agent.web.presenters import project_analysis_record
from pa_agent.web.schemas import JobStatus, LimitLabel, MarketKlineBar, WebSourceKind
from pa_agent.web.store import RecordSyncStats, StoredAnalysisRecordMeta, WebStore

logger = logging.getLogger(__name__)

_ASHARE_SYMBOL_RE = re.compile(r"^(?:(?:sh|sz|bj)\d{6}|\d{6}(?:\.(?:sh|sz|bj))?)$", re.IGNORECASE)


def is_ashare_symbol(symbol: str) -> bool:
    """Return True when *symbol* matches an A-share equity or index code."""
    return bool(_ASHARE_SYMBOL_RE.match((symbol or "").strip()))


def validate_record_id(record_id: str) -> str:
    """Validate *record_id* against path traversal and empty/unsafe characters."""
    cleaned = (record_id or "").strip()
    if (
        not cleaned
        or cleaned.startswith(".")
        or ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or "\x00" in cleaned
        or Path(cleaned).name != cleaned
    ):
        raise WebAPIError(
            400,
            "invalid_record_id",
            f"Invalid record_id: {record_id!r}.",
        )
    return cleaned


def _clean_float(val: Any) -> float | None:
    if val is None or val == "" or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    return value


def load_record_with_partial_reason(path: Path) -> tuple[AnalysisRecord, str | None]:
    """Load an ``AnalysisRecord`` from disk, cleanly stripping ``_partial_reason``."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Record file {path.name} does not contain a JSON object.")
    raw_reason = raw.pop("_partial_reason", None)
    partial_reason = str(raw_reason).strip() if raw_reason is not None and str(raw_reason).strip() else None
    record = AnalysisRecord.model_validate(raw)
    return record, partial_reason


def read_followup_turns(path: Path) -> list[FollowupTurn]:
    """Read desktop-compatible ``FollowupTurn`` lines from a ``.followups.jsonl`` sidecar."""
    if not path.is_file():
        return []
    turns: list[FollowupTurn] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.warning("Failed to read follow-up sidecar %s: %s", path.name, exc)
        return []

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            turns.append(FollowupTurn.model_validate(obj))
        except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
            logger.warning(
                "Skipping malformed follow-up turn %s:%d: %s",
                path.name,
                lineno,
                exc,
            )
    return turns


def count_followup_turns(path: Path) -> int:
    """Fast line-based count of persisted follow-up turns for list display."""
    if not path.is_file():
        return 0
    try:
        with path.open("r", encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip())
    except OSError:
        return 0


def build_replay_klines_from_record(
    record: AnalysisRecord,
) -> tuple[KlineFrame | None, list[MarketKlineBar], dict[str, Any]]:
    """Build a Qt-free historical ``KlineFrame`` and ascending ``MarketKlineBar`` list.

    Normalizes both modern millisecond timestamps and legacy desktop second timestamps
    via :func:`pa_agent.data.datetime_ts.ts_open_to_ms`, recomputes EMA20/ATR14, and
    attaches A-share limit-up/limit-down labels when applicable.
    """
    raw_rows = record.kline_data or []
    if not raw_rows:
        return None, [], {}

    parsed_rows: list[tuple[float, dict[str, Any]]] = []
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        ts_raw = row.get("ts_open")
        o = _clean_float(row.get("open"))
        h = _clean_float(row.get("high"))
        lo = _clean_float(row.get("low"))
        c = _clean_float(row.get("close"))
        if ts_raw is None or o is None or h is None or lo is None or c is None:
            continue
        try:
            ts_ms = ts_open_to_ms(float(ts_raw))
        except (TypeError, ValueError):
            continue
        parsed_rows.append((ts_ms, row))

    if not parsed_rows:
        return None, [], {}

    # Normalize to newest-first order (handling any legacy ascending snapshots safely)
    if len(parsed_rows) >= 2 and parsed_rows[0][0] < parsed_rows[-1][0]:
        parsed_rows.reverse()

    bars_newest_first: list[KlineBar] = []
    raw_meta_by_ts: dict[int, tuple[float, float | None]] = {}
    for idx, (ts_ms, row) in enumerate(parsed_rows, start=1):
        ts_ms_int = round(ts_ms)
        seq_raw = row.get("seq")
        seq = int(seq_raw) if isinstance(seq_raw, int) and seq_raw > 0 else idx
        vol = _clean_float(row.get("volume")) or 0.0
        amount = _clean_float(row.get("amount")) or 0.0
        pct_chg = _clean_float(row.get("pct_chg"))
        bars_newest_first.append(
            KlineBar(
                seq=seq,
                ts_open=float(ts_ms_int),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=vol,
                amount=amount,
                pct_chg=pct_chg,
                closed=bool(row.get("closed", True)),
            )
        )
        raw_meta_by_ts[ts_ms_int] = (amount, pct_chg)

    indicators = compute_indicators(bars_newest_first)
    symbol = str(record.meta.symbol or "").strip()
    timeframe = str(record.meta.timeframe or "").strip()
    frame = KlineFrame(
        symbol=symbol,
        timeframe=timeframe,
        bars=tuple(bars_newest_first),
        indicators=indicators,
        snapshot_ts_local_ms=int(record.meta.timestamp_local_ms),
    )

    if is_ashare_symbol(symbol):
        limit_labels = limit_labels_for_frame(frame.bars, symbol)
    else:
        limit_labels = [""] * len(frame.bars)

    asc_bars: list[MarketKlineBar] = []
    seen_times: set[int] = set()
    prev_close: float | None = None
    n_bars = len(frame.bars)

    for idx in range(n_bars - 1, -1, -1):
        bar = frame.bars[idx]
        ts_ms_int = int(bar.ts_open)
        ts_sec = ts_ms_int // 1000
        if ts_sec in seen_times:
            continue
        seen_times.add(ts_sec)

        amount, raw_pct = raw_meta_by_ts.get(ts_ms_int, (0.0, None))
        pct_chg = raw_pct
        if pct_chg is None and prev_close is not None and prev_close > 0:
            pct_chg = round((bar.close - prev_close) / prev_close * 100.0, 4)
        prev_close = bar.close

        raw_label = limit_labels[idx] if idx < len(limit_labels) else ""
        safe_label: LimitLabel = (
            cast(LimitLabel, raw_label) if raw_label in VALID_LIMIT_LABELS else ""
        )

        asc_bars.append(
            MarketKlineBar(
                seq=bar.seq,
                time=ts_sec,
                ts_open_ms=ts_ms_int,
                open=bar.open,
                high=bar.high,
                low=bar.low,
                close=bar.close,
                volume=bar.volume,
                amount=amount,
                pct_chg=pct_chg,
                ema20=_clean_float(frame.indicators.ema20[idx]),
                atr14=_clean_float(frame.indicators.atr14[idx]),
                limit_label=safe_label,
            )
        )

    program_features: dict[str, Any] = {}
    if len(frame.bars) >= 2:
        try:
            program_features = _sanitize_json(build_program_features_dict(frame))
        except Exception as exc:
            logger.debug("Skipping program_features on record replay (%s): %s", symbol, exc)

    return frame, asc_bars, program_features


# ── Pydantic API Models ──────────────────────────────────────────────────────


class FollowupTurnItem(BaseModel):
    """Serialized view of one persisted ``FollowupTurn``."""

    turn: int
    ts_ms: int
    user: str
    ai_content: str
    ai_reasoning: str | None = None
    usage: dict[str, Any] = Field(default_factory=dict)
    cancelled: bool = False


class RecordListItem(BaseModel):
    """Summary card item returned by ``GET /api/records``."""

    record_id: str
    symbol: str
    timeframe: str
    timestamp_ms: int
    cycle_position: str
    cycle_label: str
    direction: str
    trend_label: str
    order_type: str
    order_direction: str | None = None
    trade_confidence: int | None = None
    is_actionable: bool
    is_partial: bool
    followup_count: int = 0
    has_followups: bool = False
    suggested_source: WebSourceKind = "ashare"
    file_mtime: float


class RecordListResponse(BaseModel):
    """Paginated response payload for ``GET /api/records``."""

    total: int
    limit: int
    offset: int
    available_timeframes: list[str] = Field(default_factory=list)
    items: list[RecordListItem] = Field(default_factory=list)


class RecordDetailResponse(BaseModel):
    """Full historical replay & follow-up payload for ``GET /api/records/{record_id}``."""

    record_id: str
    symbol: str
    timeframe: str
    timestamp_local_iso: str
    timestamp_ms: int
    bar_count: int
    decision_stance: str
    suggested_source: WebSourceKind
    is_partial: bool
    partial_reason: str | None = None
    htf_text: str = ""
    bars: list[MarketKlineBar] = Field(default_factory=list)
    program_features: dict[str, Any] = Field(default_factory=dict)
    analysis: dict[str, Any]
    followups: list[FollowupTurnItem] = Field(default_factory=list)


class RecordDeleteResponse(BaseModel):
    """Response payload for ``DELETE /api/records/{record_id}``."""

    record_id: str
    deleted: bool
    removed_followup_file: bool


class FollowupRequest(BaseModel):
    """Request payload for ``POST /api/records/{record_id}/followup``."""

    message: str = Field(...)


class FollowupCreatedResponse(BaseModel):
    """Response payload for ``POST /api/records/{record_id}/followup``."""

    job_id: str
    record_id: str
    status: JobStatus


class FollowupCancelResponse(BaseModel):
    """Response payload for ``POST /api/records/{record_id}/followup/{job_id}/cancel``."""

    job_id: str
    record_id: str
    cancelled: bool
    status: JobStatus


class _HeadlessTokenLedger:
    """Qt-free duck-typed token ledger implementing ``.add(usage)`` for FreeChatSession."""

    def __init__(self) -> None:
        self.entries: list[AIUsage] = []

    def add(self, usage: AIUsage) -> None:
        self.entries.append(usage)


def _usage_payload_from_usage(usage: AIUsage | dict[str, Any]) -> dict[str, Any]:
    if isinstance(usage, dict):
        prompt = int(usage.get("prompt_tokens") or 0)
        cached = int(usage.get("cached_prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        total = int(usage.get("total_tokens") or (prompt + completion))
    else:
        prompt = int(usage.prompt_tokens or 0)
        cached = int(usage.cached_prompt_tokens or 0)
        completion = int(usage.completion_tokens or 0)
        total = int(usage.total_tokens or (prompt + completion))
    hit_rate = round((cached / prompt) * 100.0, 1) if prompt > 0 else 0.0
    return {
        "prompt_tokens": prompt,
        "cached_prompt_tokens": cached,
        "completion_tokens": completion,
        "total_tokens": total,
        "cache_hit_rate_pct": hit_rate,
    }


# ── Service ──────────────────────────────────────────────────────────────────


class RecordsService:
    """Coordinates historical record indexing, snapshot replay, deletion, and follow-ups."""

    def __init__(
        self,
        *,
        store: WebStore,
        job_manager: JobManager,
        records_dir: Path | None = None,
        prompt_dir: Path | None = None,
        settings_loader: Callable[[], Settings] | None = None,
        llm_client_factory: Callable[[AIProviderSettings], Any] | None = None,
        session_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._store = store
        self._job_manager = job_manager
        self._records_dir = Path(records_dir) if records_dir is not None else RECORDS_PENDING_DIR
        self._prompt_dir = Path(prompt_dir) if prompt_dir is not None else PROMPT_DIR
        self._settings_loader = settings_loader or (lambda: load_settings(SETTINGS_JSON_PATH))
        self._llm_client_factory = llm_client_factory
        self._session_factory = session_factory
        self._record_locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    @property
    def records_dir(self) -> Path:
        return self._records_dir

    def sync_index(self) -> RecordSyncStats:
        """Run incremental mtime-based synchronization against ``records_dir``."""
        return self._store.sync_records_dir(self._records_dir)

    def _resolve_record_paths(self, record_id: str) -> tuple[str, Path, Path]:
        safe_id = validate_record_id(record_id)
        root = self._records_dir.resolve()
        json_path = (root / f"{safe_id}.json").resolve()
        followup_path = (root / f"{safe_id}.followups.jsonl").resolve()
        if json_path.parent != root or followup_path.parent != root:
            raise WebAPIError(400, "invalid_record_id", f"Unsafe record_id: {record_id!r}.")
        return safe_id, json_path, followup_path

    def _meta_to_list_item(self, meta: StoredAnalysisRecordMeta) -> RecordListItem:
        cycle_label = (
            format_cycle_with_direction(meta.cycle_position, meta.direction)
            if meta.cycle_position
            else "—"
        )
        trend_label = (
            format_trend_label(meta.direction, meta.cycle_position)
            if (meta.direction or meta.cycle_position)
            else "—"
        )
        followup_count = count_followup_turns(self._records_dir / f"{meta.record_id}.followups.jsonl")
        suggested_source: WebSourceKind = "ashare" if is_ashare_symbol(meta.symbol) else "tradingview"
        return RecordListItem(
            record_id=meta.record_id,
            symbol=meta.symbol,
            timeframe=meta.timeframe,
            timestamp_ms=meta.timestamp_ms,
            cycle_position=meta.cycle_position,
            cycle_label=cycle_label,
            direction=meta.direction,
            trend_label=trend_label,
            order_type=meta.order_type,
            order_direction=meta.order_direction,
            trade_confidence=meta.trade_confidence,
            is_actionable=meta.is_actionable,
            is_partial=meta.is_partial,
            followup_count=followup_count,
            has_followups=followup_count > 0,
            suggested_source=suggested_source,
            file_mtime=meta.file_mtime,
        )

    def list_records(
        self,
        *,
        symbol: str | None = None,
        timeframe: str | None = None,
        order_only: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> RecordListResponse:
        """Incrementally sync disk records and return paginated filtered metadata."""
        self.sync_index()
        safe_limit = max(1, min(200, int(limit)))
        safe_offset = max(0, int(offset))
        total, rows = self._store.list_records(
            symbol=symbol,
            timeframe=timeframe,
            order_only=order_only,
            limit=safe_limit,
            offset=safe_offset,
        )
        timeframes = self._store.list_distinct_timeframes()
        return RecordListResponse(
            total=total,
            limit=safe_limit,
            offset=safe_offset,
            available_timeframes=timeframes,
            items=[self._meta_to_list_item(r) for r in rows],
        )

    def get_record_detail(self, record_id: str) -> RecordDetailResponse:
        """Load, project, and return one historical analysis record with replay bars & follow-ups."""
        safe_id, json_path, followup_path = self._resolve_record_paths(record_id)
        if not json_path.is_file():
            raise WebAPIError(404, "record_not_found", f"Analysis record {safe_id!r} not found.")

        try:
            record, partial_reason = load_record_with_partial_reason(json_path)
        except (OSError, json.JSONDecodeError, ValidationError, ValueError, TypeError) as exc:
            raise WebAPIError(
                422,
                "record_corrupt",
                f"Failed to parse analysis record {safe_id!r}: {exc}",
            ) from exc

        settings = self._settings_loader()
        api_key = settings.provider.api_key or ""
        secrets = (api_key,) if api_key else ()

        frame, asc_bars, program_features = build_replay_klines_from_record(record)
        projected = project_analysis_record(
            record,
            settings=settings,
            frame=frame,
            secrets=secrets,
        )
        projected["record_id"] = safe_id

        turns = read_followup_turns(followup_path)
        followup_items = [
            FollowupTurnItem(
                turn=t.turn,
                ts_ms=t.ts_ms,
                user=t.user,
                ai_content=t.ai_content,
                ai_reasoning=t.ai_reasoning,
                usage=dict(t.usage or {}),
                cancelled=t.cancelled,
            )
            for t in turns
        ]

        symbol = str(record.meta.symbol or "").strip()
        suggested_source: WebSourceKind = "ashare" if is_ashare_symbol(symbol) else "tradingview"
        is_partial = bool(partial_reason) or (record.exception is not None)

        return RecordDetailResponse(
            record_id=safe_id,
            symbol=symbol,
            timeframe=str(record.meta.timeframe or "").strip(),
            timestamp_local_iso=str(record.meta.timestamp_local_iso or ""),
            timestamp_ms=int(record.meta.timestamp_local_ms),
            bar_count=len(asc_bars) or int(record.meta.bar_count or 0),
            decision_stance=str(record.meta.decision_stance or "balanced"),
            suggested_source=suggested_source,
            is_partial=is_partial,
            partial_reason=partial_reason,
            htf_text=str(record.htf_text or ""),
            bars=asc_bars,
            program_features=program_features,
            analysis=projected,
            followups=followup_items,
        )

    def delete_record(self, record_id: str) -> RecordDeleteResponse:
        """Delete a record JSON, its companion ``.followups.jsonl``, and SQLite index row."""
        safe_id, json_path, followup_path = self._resolve_record_paths(record_id)
        existed_json = json_path.is_file()
        existed_index = self._store.get_record_meta(safe_id) is not None
        if not existed_json and not existed_index:
            raise WebAPIError(404, "record_not_found", f"Analysis record {safe_id!r} not found.")

        if existed_json:
            try:
                json_path.unlink()
            except OSError as exc:
                raise WebAPIError(
                    500,
                    "record_delete_failed",
                    f"Failed to delete record file {json_path.name}: {exc}",
                ) from exc

        removed_followup = False
        if followup_path.is_file():
            try:
                followup_path.unlink()
                removed_followup = True
            except OSError as exc:
                logger.warning("Failed to delete follow-up sidecar %s: %s", followup_path.name, exc)

        self._store.delete_record_meta(safe_id)
        invalidate_latest_record_cache()

        return RecordDeleteResponse(
            record_id=safe_id,
            deleted=True,
            removed_followup_file=removed_followup,
        )

    def _lock_for_record(self, record_id: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._record_locks.get(record_id)
            if lock is None:
                lock = threading.Lock()
                self._record_locks[record_id] = lock
            return lock

    def _require_followup_job(self, record_id: str, job_id: str) -> JobSnapshot:
        safe_id = validate_record_id(record_id)
        snap = self._job_manager.get_job(job_id)
        if (
            snap is None
            or snap.kind != "followup"
            or snap.metadata.get("record_id") != safe_id
        ):
            raise WebAPIError(
                404,
                "job_not_found",
                f"Follow-up job {job_id!r} for record {safe_id!r} not found.",
            )
        return snap

    def require_followup_stream_job(self, record_id: str, job_id: str) -> JobSnapshot:
        """Ensure *job_id* exists and belongs to a follow-up turn for *record_id*."""
        return self._require_followup_job(record_id, job_id)

    def submit_followup(
        self,
        record_id: str,
        req: FollowupRequest,
    ) -> FollowupCreatedResponse:
        """Start a streaming ``FreeChatSession`` follow-up turn for *record_id*."""
        safe_id, json_path, followup_path = self._resolve_record_paths(record_id)
        if not json_path.is_file():
            raise WebAPIError(404, "record_not_found", f"Analysis record {safe_id!r} not found.")

        message = (req.message or "").strip()
        if not message:
            raise WebAPIError(400, "invalid_message", "追问内容不能为空。")

        settings = self._settings_loader()
        uses_default_llm = self._llm_client_factory is None and self._session_factory is None
        if uses_default_llm and not provider_api_key_configured(settings):
            raise WebAPIError(
                400,
                "api_key_missing",
                "尚未配置 AI API Key, 请先前往「系统设置」填写后重试。",
            )

        def _worker(ctx: JobContext) -> dict[str, Any]:
            return self._execute_followup(
                ctx,
                record_id=safe_id,
                json_path=json_path,
                followup_path=followup_path,
                message=message,
            )

        snap = self._job_manager.submit(
            "followup",
            _worker,
            metadata={"record_id": safe_id, "message": message},
        )
        return FollowupCreatedResponse(
            job_id=snap.job_id,
            record_id=safe_id,
            status=snap.status,
        )

    def cancel_followup(self, record_id: str, job_id: str) -> FollowupCancelResponse:
        """Trigger cooperative cancellation for an in-flight follow-up turn."""
        safe_id = validate_record_id(record_id)
        self._require_followup_job(safe_id, job_id)
        cancelled = self._job_manager.cancel(job_id)
        updated = self._require_followup_job(safe_id, job_id)
        return FollowupCancelResponse(
            job_id=job_id,
            record_id=safe_id,
            cancelled=cancelled,
            status=updated.status,
        )

    def _build_llm_client(self, provider_settings: AIProviderSettings) -> Any:
        if self._llm_client_factory is not None:
            return self._llm_client_factory(provider_settings)
        return LLMClient(provider_settings)

    def _execute_followup(
        self,
        ctx: JobContext,
        *,
        record_id: str,
        json_path: Path,
        followup_path: Path,
        message: str,
    ) -> dict[str, Any]:
        settings = self._settings_loader()
        api_key = settings.provider.api_key or ""
        secrets = (api_key,) if api_key else ()

        record_lock = self._lock_for_record(record_id)
        with record_lock:
            try:
                record, _ = load_record_with_partial_reason(json_path)
            except (OSError, json.JSONDecodeError, ValidationError, ValueError, TypeError) as exc:
                msg = sanitize_error_text(f"读取历史记录失败: {exc}", secrets=secrets)
                ctx.emit(
                    "error",
                    {"record_id": record_id, "code": "record_corrupt", "message": msg},
                    sticky=True,
                )
                raise RuntimeError(msg) from exc

            existing_turns = read_followup_turns(followup_path)
            pending_writer = PendingWriter(
                pending_dir=self._records_dir,
                event_bus=None,
                api_key=api_key,
            )
            ledger = _HeadlessTokenLedger()

            if self._session_factory is not None:
                session = self._session_factory(
                    base_record=record,
                    pending_writer=pending_writer,
                    ledger=ledger,
                    settings=settings,
                    record_id=record_id,
                    existing_turns=existing_turns,
                )
            else:
                client = self._build_llm_client(settings.provider)
                assembler = PromptAssembler(
                    self._prompt_dir,
                    prompt_settings=settings.prompt,
                )
                session = FreeChatSession(
                    base_record=record,
                    client=client,
                    assembler=assembler,
                    pending_writer=pending_writer,
                    ledger=ledger,
                    settings=settings,
                    kline_snapshot_fn=None,
                    record_id=record_id,
                )
                session.load_existing_turns(existing_turns)

            def _on_reasoning(tok: str) -> None:
                if tok:
                    ctx.emit(
                        "reasoning_delta",
                        {"record_id": record_id, "delta": tok},
                        sticky=False,
                    )

            def _on_content(tok: str) -> None:
                if tok:
                    ctx.emit(
                        "content_delta",
                        {"record_id": record_id, "delta": tok},
                        sticky=False,
                    )

            try:
                reply: AIReply = session.send(
                    message,
                    ctx.cancel_token,
                    on_reasoning_token=_on_reasoning,
                    on_content_token=_on_content,
                )
            except CancelledError as exc:
                persisted = getattr(session, "last_persisted_turn", None)
                turn_dict = persisted.model_dump() if isinstance(persisted, FollowupTurn) else None
                ctx.emit(
                    "error",
                    {
                        "record_id": record_id,
                        "code": "cancelled",
                        "message": "追问已取消",
                        "cancelled": True,
                        "turn": turn_dict,
                    },
                    sticky=True,
                )
                raise JobCancelledError("Follow-up cancelled") from exc
            except Exception as exc:
                call_err = classify_call_error(exc, api_key=api_key)
                safe_msg = sanitize_error_text(
                    call_err.summary or str(exc),
                    secrets=secrets,
                )
                ctx.emit(
                    "error",
                    {
                        "record_id": record_id,
                        "code": call_err.type,
                        "message": safe_msg,
                        "status_code": call_err.status_code,
                        "cancelled": False,
                    },
                    sticky=True,
                )
                raise RuntimeError(safe_msg) from exc

            persisted_turn = getattr(session, "last_persisted_turn", None)
            if isinstance(persisted_turn, FollowupTurn):
                turn_obj = persisted_turn
            else:
                turn_obj = FollowupTurn(
                    turn=int(getattr(session, "turn_count", len(existing_turns) + 1)),
                    ts_ms=now_local_ms(),
                    user=message,
                    ai_content=reply.content,
                    ai_reasoning=reply.reasoning_content or None,
                    usage={
                        "prompt_tokens": int(reply.usage.prompt_tokens or 0),
                        "cached_prompt_tokens": int(reply.usage.cached_prompt_tokens or 0),
                        "completion_tokens": int(reply.usage.completion_tokens or 0),
                        "total_tokens": int(reply.usage.total_tokens or 0),
                    },
                    cancelled=False,
                )

            usage_payload = _usage_payload_from_usage(reply.usage)
            turn_payload = FollowupTurnItem(
                turn=turn_obj.turn,
                ts_ms=turn_obj.ts_ms,
                user=turn_obj.user,
                ai_content=turn_obj.ai_content,
                ai_reasoning=turn_obj.ai_reasoning,
                usage=dict(turn_obj.usage or {}),
                cancelled=turn_obj.cancelled,
            ).model_dump()

            done_payload = {
                "record_id": record_id,
                "turn": turn_payload,
                "usage": usage_payload,
            }
            ctx.emit("done", done_payload, sticky=True)
            return done_payload
