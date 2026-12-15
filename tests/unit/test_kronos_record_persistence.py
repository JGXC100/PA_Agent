"""Behavioral tests for Record ID Kronos forecast persistence and History replay (#64)."""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from pa_agent.ai.adjudicator import StageAdjudicator
from pa_agent.ai.prompt_assembler import PromptAssembler
from pa_agent.ai.provider import AIReply, AIUsage
from pa_agent.ai.router import route_strategy_files
from pa_agent.config.settings import (
    AIProviderSettings,
    KronosModelSize,
    KronosSettings,
    Settings,
    save_settings,
)
from pa_agent.data.base import DataSource, IndicatorBundle, KlineBar, KlineFrame
from pa_agent.kronos import (
    KRONOS_REQUIRED_PACKAGES,
    KronosBackendPredictRequest,
    KronosBackendPredictResponse,
    KronosBackendStatus,
    KronosCancelledError,
    KronosDependencyError,
    KronosForecastResult,
    KronosPredictedBar,
    KronosPreloadResult,
    KronosQuantilePoint,
    KronosService,
    KronosSummaryMetrics,
    KronosUnloadResult,
)
from pa_agent.orchestrator import TwoStageOrchestrator
from pa_agent.records.experience_reader import ExperienceReader
from pa_agent.records.pending_writer import PendingWriter
from pa_agent.records.schema import AnalysisRecord, RecordMeta
from pa_agent.util.threading import CancelToken, OrchestratorEvent
from pa_agent.web.analysis_service import AnalysisService
from pa_agent.web.app import create_app
from pa_agent.web.auth import resolve_auth_config
from pa_agent.web.jobs import JobManager
from pa_agent.web.market import MarketService
from pa_agent.web.routes.settings import SettingsService
from pa_agent.web.store import WebStore
from tests.fixtures.gate_trace import (
    make_bar_by_bar_summary,
    make_mandatory_gate_trace_proceed,
)

_CN_TZ = ZoneInfo("Asia/Shanghai")

_PROMPT_FILES = (
    "提示词大纲_人设与思维方式.txt",
    "市场诊断框架.txt",
    "二元决策.txt",
    "二元决策_闸门.txt",
    "文件16-K线信号识别.txt",
    "逐棒分析检查单.txt",
    "文件17-止损和止盈与仓位管理.txt",
    "文件18-突破失败与突破测试.txt",
    "文件19-H1H2-L1L2计数.txt",
    "文件20-AlwaysIn与20GB.txt",
    "文件21-铁丝网与无交易环境.txt",
    "文件22-信号失败后的磁力位.txt",
    "上涨通道分析识别.txt",
    "上涨通道交易策略.txt",
    "下跌通道分析识别.txt",
    "下跌通道交易策略.txt",
    "极速上涨分析识别.txt",
    "极速上涨交易策略.txt",
    "极速下跌分析识别.txt",
    "极速下跌交易策略.txt",
    "震荡区间分析识别.txt",
    "震荡区间交易策略.txt",
    "文件13-窄通道与宽通道策略.txt",
    "文件14-楔形形态分析交易.txt",
    "文件15-二次入场机会.txt",
    "文件23-MeasuredMove与结构目标.txt",
    "文件24-最终旗形与趋势末端.txt",
    "文件25-主要趋势反转MTR.txt",
    "文件27-三角形与收敛形态.txt",
    "文件28-双重顶底与微型结构.txt",
)


def _make_sample_kronos_forecast(
    *,
    symbol: str = "300725",
    timeframe: str = "1d",
    bias: str = "bullish",
    pred_len: int = 20,
    last_close: float = 40.0,
    k1_ts_open_ms: int = 1_767_225_600_000,
) -> KronosForecastResult:
    sign = 1.0 if bias == "bullish" else (-1.0 if bias == "bearish" else 0.0)
    t1_ms = k1_ts_open_ms + 86_400_000
    t2_ms = k1_ts_open_ms + 2 * 86_400_000
    c1 = round(last_close * (1.0 + 0.01 * sign), 2)
    c2 = round(last_close * (1.0 + 0.03 * sign), 2)
    return KronosForecastResult(
        source="ashare",
        symbol=symbol,
        exchange="",
        timeframe=timeframe,
        model_size="small",
        device="cpu",
        lookback_requested=400,
        lookback_used=40,
        pred_len=pred_len,
        sample_count=10,
        temperature=1.0,
        top_p=0.9,
        latency_ms=64,
        generated_at_ms=k1_ts_open_ms + 3_600_000,
        k1_ts_open_ms=k1_ts_open_ms,
        last_close=last_close,
        predicted_bars=[
            KronosPredictedBar(
                step=1,
                time=t1_ms // 1000,
                ts_open_ms=t1_ms,
                open=last_close,
                high=round(max(last_close, c1) + 0.4, 2),
                low=round(min(last_close, c1) - 0.3, 2),
                close=c1,
                volume=120_000.0,
            ),
            KronosPredictedBar(
                step=2,
                time=t2_ms // 1000,
                ts_open_ms=t2_ms,
                open=c1,
                high=round(max(c1, c2) + 0.5, 2),
                low=round(min(c1, c2) - 0.3, 2),
                close=c2,
                volume=125_000.0,
            ),
        ],
        quantiles=[
            KronosQuantilePoint(
                step=1,
                time=t1_ms // 1000,
                ts_open_ms=t1_ms,
                p10=round(c1 - 0.8, 2),
                p50=c1,
                p90=round(c1 + 0.9, 2),
            ),
            KronosQuantilePoint(
                step=2,
                time=t2_ms // 1000,
                ts_open_ms=t2_ms,
                p10=round(c2 - 1.2, 2),
                p50=c2,
                p90=round(c2 + 1.4, 2),
            ),
        ],
        summary=KronosSummaryMetrics(
            bullish_probability_pct=74.0 if bias == "bullish" else (24.0 if bias == "bearish" else 50.0),
            expected_return_pct=round(4.5 * sign, 2),
            mean_return_pct=round(4.2 * sign, 2),
            p10_return_pct=-2.1 if bias == "bullish" else -6.8,
            p90_return_pct=9.4 if bias == "bullish" else 1.6,
            predicted_high_p90=round(last_close * 1.09, 2),
            predicted_low_p10=round(last_close * 0.96, 2),
            next_bar_bullish_pct=65.0 if bias == "bullish" else 25.0,
            next_bar_bearish_pct=25.0 if bias == "bullish" else 65.0,
            next_bar_neutral_pct=10.0,
            dispersion_pct=9.5,
            bias=bias,  # type: ignore[arg-type]
        ),
    )


def _base_record_dict() -> dict[str, Any]:
    return {
        "meta": {
            "timestamp_local_iso": "2026-12-14T15:00:00+08:00",
            "timestamp_local_ms": 1_797_231_600_000,
            "symbol": "300725",
            "timeframe": "1d",
            "bar_count": 2,
            "ai_provider": {},
            "decision_stance": "balanced",
        },
        "kline_data": [],
        "htf_text": "",
        "stage1_messages": [],
        "stage1_response": None,
        "stage1_diagnosis": None,
        "stage2_messages": [],
        "stage2_response": None,
        "stage2_decision": None,
        "strategy_files_used": [],
        "experience_loaded": [],
        "exception": None,
        "usage_total": {"prompt_tokens": 0, "completion_tokens": 0},
    }


def test_analysis_record_optional_kronos_forecast_legacy_compat_and_extra_forbid(
    tmp_path: Path,
) -> None:
    """AnalysisRecord persists optional kronos_forecast, loads legacy JSON without it, and forbids unknown fields."""
    # 1. Legacy JSON without kronos_forecast key validates cleanly with default None
    legacy_raw = _base_record_dict()
    assert "kronos_forecast" not in legacy_raw
    legacy_record = AnalysisRecord.model_validate(legacy_raw)
    assert legacy_record.kronos_forecast is None

    # 2. Strict extra="forbid" remains enforced
    with pytest.raises(ValidationError):
        AnalysisRecord.model_validate({**legacy_raw, "unexpected_unknown_field": True})

    # 3. Record carrying serialized KronosForecastResult survives PendingWriter save_full -> disk -> reload
    forecast_dict = _make_sample_kronos_forecast(bias="bullish").model_dump(mode="json")
    record = AnalysisRecord(
        meta=RecordMeta(**legacy_raw["meta"]),
        kline_data=[],
        htf_text="",
        stage1_messages=[],
        stage1_response=None,
        stage1_diagnosis=None,
        stage2_messages=[],
        stage2_response=None,
        stage2_decision=None,
        strategy_files_used=[],
        experience_loaded=[],
        exception=None,
        usage_total={"prompt_tokens": 100, "completion_tokens": 50},
        kronos_forecast=forecast_dict,
    )

    writer = PendingWriter(pending_dir=tmp_path, api_key="sk-secret-key-9999")
    saved_path = writer.save_full(record)
    assert saved_path.is_file()
    assert saved_path.stem == record.record_id

    persisted_raw = json.loads(saved_path.read_text(encoding="utf-8"))
    assert persisted_raw["kronos_forecast"] == forecast_dict
    assert persisted_raw["kronos_forecast"]["model_size"] == "small"
    assert persisted_raw["kronos_forecast"]["device"] == "cpu"

    reloaded = AnalysisRecord.model_validate(persisted_raw)
    assert reloaded.kronos_forecast == forecast_dict
    assert reloaded == record


class _ScriptedLLMClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        on_reasoning_token: Any = None,
        on_content_token: Any = None,
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        cancel_token: CancelToken | None = None,
        timeout_s: float = 600.0,
    ) -> AIReply:
        _ = (messages, thinking, reasoning_effort, cancel_token, timeout_s)
        content = self._responses.pop(0)
        if on_reasoning_token:
            on_reasoning_token("推理完成")
        if on_content_token:
            on_content_token(content)
        return AIReply(
            content=content,
            reasoning_content="推理完成",
            usage=AIUsage(prompt_tokens=1000, cached_prompt_tokens=500, completion_tokens=200),
            raw={"content": content},
            request_id="req-t4",
            latency_ms=10.0,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        cancel_token: CancelToken | None = None,
        timeout_s: float = 600.0,
    ) -> AIReply:
        return self.stream_chat(
            messages,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            cancel_token=cancel_token,
            timeout_s=timeout_s,
        )


def _make_prompt_dir(root: Path) -> Path:
    prompt_dir = root / "prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    for fname in _PROMPT_FILES:
        (prompt_dir / fname).write_text(f"[PROMPT:{fname}]", encoding="utf-8")
    return prompt_dir


def _make_closed_frame(symbol: str = "300725", timeframe: str = "1d", count: int = 30) -> KlineFrame:
    start = datetime(2026, 1, 5, 0, 0, tzinfo=_CN_TZ)
    asc: list[KlineBar] = []
    price = 32.0
    cur = start
    built = 0
    while built < count:
        if cur.weekday() < 5:
            ts_ms = float(int(cur.timestamp() * 1000))
            o = round(price, 2)
            c = round(price + 0.25, 2)
            h = round(c + 0.15, 2)
            lo = round(o - 0.10, 2)
            vol = 150_000.0 + built * 1000.0
            asc.append(
                KlineBar(
                    seq=count - built,
                    ts_open=ts_ms,
                    open=o,
                    high=h,
                    low=lo,
                    close=c,
                    volume=vol,
                    amount=round(c * vol, 2),
                    pct_chg=0.75,
                    closed=True,
                )
            )
            price = c
            built += 1
        cur += timedelta(days=1)
    newest_first = tuple(reversed(asc))
    ema = tuple(round(b.close - 0.5, 3) for b in newest_first)
    atr = tuple(0.5 for _ in newest_first)
    return KlineFrame(
        symbol=symbol,
        timeframe=timeframe,
        bars=newest_first,
        indicators=IndicatorBundle(ema20=ema, atr14=atr),
        snapshot_ts_local_ms=int(newest_first[0].ts_open) + 86_400_000,
    )


def _valid_stage1_json(*, max_seq: int = 30, gate_result: str = "proceed") -> str:
    payload: dict[str, Any] = {
        "cycle_position": "normal_channel",
        "direction": "bullish",
        "diagnosis_confidence": 80,
        "market_phase": "stable",
        "detected_patterns": [],
        "key_signals": ["HH+HL 结构延续"],
        "htf_context": "周线多头通道",
        "entry_setup": "回踩 EMA20 寻找做多机会",
        "strategy_files_needed": ["上涨通道分析识别.txt"],
        "bar_by_bar_summary": make_bar_by_bar_summary(5),
        "gate_trace": make_mandatory_gate_trace_proceed(max_seq=max_seq),
        "gate_result": gate_result,
    }
    return json.dumps(payload, ensure_ascii=False)


def _valid_stage2_no_order_json() -> str:
    payload: dict[str, Any] = {
        "decision": {
            "order_type": "不下单",
            "order_direction": None,
            "entry_price": None,
            "take_profit_price": None,
            "take_profit_price_2": None,
            "stop_loss_price": None,
            "reasoning": "等待有效信号棒确认。",
            "diagnosis_confidence": 80,
            "diagnosis_confidence_reasoning": "延续阶段一结论",
            "trade_confidence": 0,
            "trade_confidence_reasoning": "暂无入场信号",
            "estimated_win_rate": None,
            "estimated_win_rate_reasoning": None,
            "key_factors": ["上涨通道"],
            "watch_points": ["关注回调止跌信号"],
            "risk_assessment": "等待确认",
            "invalidation_condition": None,
        },
        "diagnosis_summary": {
            "cycle_position": "normal_channel",
            "direction": "bullish",
            "key_signals": ["HH+HL 结构延续"],
        },
        "decision_trace": [
            {
                "node_id": "9.0",
                "question": "当前是否存在合格的入场信号棒?",
                "answer": "否",
                "reason": "等待回踩确认",
                "bar_range": "K2-K1",
            }
        ],
        "terminal": {"node_id": "9.0", "outcome": "wait", "label": "等待有效信号棒"},
        "next_cycle_prediction": {
            "cycle": "normal_channel",
            "direction": "bullish",
            "probabilities": {
                "spike": 5,
                "micro_channel": 5,
                "tight_channel": 10,
                "normal_channel": 45,
                "broad_channel": 15,
                "trending_tr": 10,
                "trading_range": 5,
                "extreme_tr": 5,
            },
            "reasoning": "通道延续概率最高。",
            "unpredictable": False,
            "features_used": ["stage1_diagnosis"],
        },
    }
    return json.dumps(payload, ensure_ascii=False)


def _make_orchestrator(
    root: Path,
    responses: list[str],
) -> tuple[TwoStageOrchestrator, Path]:
    settings = Settings()
    settings.general.decision_stance = "balanced"
    settings.provider = AIProviderSettings(
        base_url="https://api.deepseek.com",
        api_key="sk-test-t4",
        model="deepseek-chat",
        thinking=False,
    )
    pending_dir = root / "pending"
    exp_dir = root / "experience"
    pending_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)
    orch = TwoStageOrchestrator(
        client=_ScriptedLLMClient(responses),  # type: ignore[arg-type]
        assembler=PromptAssembler(prompt_dir=_make_prompt_dir(root)),
        router=route_strategy_files,
        adjudicator=StageAdjudicator(settings.validation),
        pending_writer=PendingWriter(pending_dir=pending_dir, event_bus=None, api_key="sk-test-t4"),
        exp_reader=ExperienceReader(exp_dir),
        settings=settings,
    )
    return orch, pending_dir


def test_two_stage_orchestrator_persists_kronos_forecast_by_record_id_and_none_for_pure_pa(
    tmp_path: Path,
) -> None:
    """TwoStageOrchestrator persists kronos_forecast on full, gate-wait, and partial records; None for pure PA."""
    frame = _make_closed_frame(count=30)
    k1_ts_ms = int(frame.bars[0].ts_open)
    forecast_dict = _make_sample_kronos_forecast(
        symbol=frame.symbol,
        timeframe=frame.timeframe,
        bias="bullish",
        last_close=frame.bars[0].close,
        k1_ts_open_ms=k1_ts_ms,
    ).model_dump(mode="json")

    # 1. Full two-stage run with kronos_forecast persists snapshot inside {Record ID}.json
    orch_full, dir_full = _make_orchestrator(
        tmp_path / "full",
        [_valid_stage1_json(max_seq=30), _valid_stage2_no_order_json()],
    )
    input_copy = json.loads(json.dumps(forecast_dict))
    events: list[OrchestratorEvent] = []
    rec_full = orch_full.submit(
        frame,
        CancelToken(),
        events.append,
        kronos_forecast=input_copy,
    )
    # Mutating caller dict afterward does not mutate persisted record
    input_copy["symbol"] = "MUTATED"
    assert OrchestratorEvent.RecordSaved in events
    assert rec_full.kronos_forecast == forecast_dict

    disk_full = dir_full / f"{rec_full.record_id}.json"
    assert disk_full.is_file()
    raw_full = json.loads(disk_full.read_text(encoding="utf-8"))
    assert raw_full["kronos_forecast"] == forecast_dict
    assert AnalysisRecord.model_validate(raw_full).kronos_forecast == forecast_dict

    # 2. Gate short-circuit run also retains kronos_forecast on disk
    orch_wait, dir_wait = _make_orchestrator(
        tmp_path / "wait",
        [_valid_stage1_json(max_seq=30, gate_result="wait")],
    )
    rec_wait = orch_wait.submit(
        frame,
        CancelToken(),
        lambda _e: None,
        kronos_forecast=forecast_dict,
    )
    disk_wait = dir_wait / f"{rec_wait.record_id}.json"
    assert json.loads(disk_wait.read_text(encoding="utf-8"))["kronos_forecast"] == forecast_dict

    # 3. Cancelled partial run retains kronos_forecast on disk
    orch_cancel, dir_cancel = _make_orchestrator(tmp_path / "cancel", [])
    cancelled_tok = CancelToken()
    cancelled_tok.set()
    rec_cancel = orch_cancel.submit(
        frame,
        cancelled_tok,
        lambda _e: None,
        kronos_forecast=forecast_dict,
    )
    disk_cancel = dir_cancel / f"{rec_cancel.record_id}.json"
    raw_cancel = json.loads(disk_cancel.read_text(encoding="utf-8"))
    assert raw_cancel["_partial_reason"] == "user_cancelled"
    assert raw_cancel["kronos_forecast"] == forecast_dict

    # 4. Pure-PA run (omitting kronos_forecast) stores None on disk
    orch_pure, dir_pure = _make_orchestrator(
        tmp_path / "pure",
        [_valid_stage1_json(max_seq=30), _valid_stage2_no_order_json()],
    )
    rec_pure = orch_pure.submit(frame, CancelToken(), lambda _e: None)
    assert rec_pure.kronos_forecast is None
    disk_pure = dir_pure / f"{rec_pure.record_id}.json"
    assert json.loads(disk_pure.read_text(encoding="utf-8"))["kronos_forecast"] is None


class _FakeWebDataSource(DataSource):
    def __init__(self, bars: list[KlineBar]) -> None:
        self._bars = list(bars)

    def connect(self) -> None:
        return None

    def disconnect(self) -> None:
        return None

    def list_symbols(self) -> list[str]:
        return ["300725"]

    def supported_timeframes(self) -> list[str]:
        return ["15m", "1h", "4h", "1d", "1w"]

    def subscribe(self, symbol: str, timeframe: str) -> None:
        _ = (symbol, timeframe)

    def unsubscribe(self) -> None:
        return None

    def latest_snapshot(self, n: int) -> list[KlineBar]:
        return list(self._bars[:n])


class _FakeWebKronosBackend:
    def __init__(self, *, available: bool = True, drift_sign: float = 1.0) -> None:
        self.available = available
        self.drift_sign = drift_sign
        self.loaded_model: KronosModelSize | None = None
        self.predict_calls: list[KronosBackendPredictRequest] = []

    def probe_status(self, settings: KronosSettings) -> KronosBackendStatus:
        _ = settings
        return KronosBackendStatus(
            available=self.available,
            missing_packages=() if self.available else KRONOS_REQUIRED_PACKAGES,
            resolved_device="cpu",
            loaded=self.loaded_model is not None,
            loaded_model_size=self.loaded_model,
            loaded_device="cpu" if self.loaded_model else None,
            loaded_weight_source="huggingface:https://huggingface.co" if self.loaded_model else None,
        )

    def preload(
        self,
        settings: KronosSettings,
        *,
        model_size: KronosModelSize | None = None,
        cancel_token: CancelToken | None = None,
    ) -> KronosPreloadResult:
        if cancel_token is not None and cancel_token.is_set():
            raise KronosCancelledError("preload cancelled")
        if not self.available:
            raise KronosDependencyError(KRONOS_REQUIRED_PACKAGES)
        target = model_size or settings.model_size
        already = self.loaded_model == target
        self.loaded_model = target
        return KronosPreloadResult(
            ok=True,
            model_size=target,
            resolved_device="cpu",
            weight_source="huggingface:https://huggingface.co",
            already_loaded=already,
            load_time_ms=0 if already else 5,
            message="ready",
        )

    def unload(self) -> KronosUnloadResult:
        prev = self.loaded_model
        self.loaded_model = None
        return KronosUnloadResult(
            ok=True,
            unloaded=prev is not None,
            previous_model_size=prev,
            previous_device="cpu" if prev else None,
            message="unloaded",
        )

    def predict_trajectories(
        self,
        request: KronosBackendPredictRequest,
        *,
        cancel_token: CancelToken | None = None,
    ) -> KronosBackendPredictResponse:
        if cancel_token is not None and cancel_token.is_set():
            raise KronosCancelledError("predict cancelled")
        if not self.available:
            raise KronosDependencyError(KRONOS_REQUIRED_PACKAGES)
        self.predict_calls.append(request)
        last_close = float(request.ohlcv_history[-1, 3])
        trajectories = np.zeros((request.sample_count, request.pred_len, 6), dtype=np.float64)
        for s in range(request.sample_count):
            step_drift = self.drift_sign * (0.006 + 0.0004 * s)
            prev = last_close
            for t in range(request.pred_len):
                o = prev
                c = max(0.01, o * (1.0 + step_drift))
                h = max(o, c) * 1.004
                lo = min(o, c) * 0.996
                trajectories[s, t] = [o, h, lo, c, 12_000.0, c * 12_000.0]
                prev = c
        return KronosBackendPredictResponse(
            trajectories=trajectories,
            resolved_device="cpu",
            weight_source="huggingface:https://huggingface.co",
        )


def _valid_stage2_long_json(k1_low: float) -> str:
    entry = round(k1_low - 0.4, 2)
    sl = round(entry - 1.0, 2)
    tp1 = round(entry + 2.0, 2)
    tp2 = round(entry + 3.0, 2)
    payload: dict[str, Any] = {
        "decision": {
            "order_type": "限价单",
            "order_direction": "做多",
            "entry_price": entry,
            "stop_loss_price": sl,
            "take_profit_price": tp1,
            "take_profit_price_2": tp2,
            "reasoning": "顺多通道回踩支撑位挂限价多单。",
            "diagnosis_confidence": 80,
            "diagnosis_confidence_reasoning": "延续阶段一结论",
            "trade_confidence": 78,
            "trade_confidence_reasoning": "结构与盈亏比清晰",
            "estimated_win_rate": 60,
            "estimated_win_rate_reasoning": "顺势回调高胜率",
            "key_factors": ["上涨通道", "EMA20 支撑"],
            "watch_points": ["观察 K1 低点承接"],
            "risk_assessment": "止损结构清晰",
            "invalidation_condition": f"跌破 {sl:.2f}",
        },
        "bar_analysis": {
            "signal_bar": {"bar": "K2", "quality": "strong", "pattern": "h2", "comment": "强阳"},
            "entry_bar": {
                "bar": None,
                "strength": "not_triggered",
                "follow_through": "pending",
                "still_valid": True,
                "freshness": "pending",
            },
        },
        "diagnosis_summary": {
            "cycle_position": "normal_channel",
            "direction": "bullish",
            "key_signals": ["HH+HL 结构延续"],
        },
        "decision_trace": [
            {
                "node_id": "9.0",
                "question": "存在合格信号棒?",
                "answer": "是",
                "reason": "K2 强阳",
                "bar_range": "K2",
            },
            {
                "node_id": "10.1",
                "question": "止损在结构外?",
                "answer": "是",
                "reason": "止损合理",
                "bar_range": "K2-K1",
            },
            {
                "node_id": "10.2",
                "question": "止盈合理?",
                "answer": "是",
                "reason": "2R",
                "bar_range": "K5-K1",
            },
            {
                "node_id": "10.3",
                "question": "交易者方程为正?",
                "answer": "是",
                "reason": "胜率60% 2R",
                "bar_range": "K2-K1",
            },
        ],
        "terminal": {"node_id": "10.3", "outcome": "trade", "label": "执行限价做多计划"},
        "next_cycle_prediction": {
            "cycle": "normal_channel",
            "direction": "bullish",
            "probabilities": {
                "spike": 5,
                "micro_channel": 5,
                "tight_channel": 10,
                "normal_channel": 45,
                "broad_channel": 15,
                "trending_tr": 10,
                "trading_range": 5,
                "extreme_tr": 5,
            },
            "reasoning": "上涨通道延续概率最高。",
            "unpredictable": False,
            "features_used": ["stage1_diagnosis"],
        },
    }
    return json.dumps(payload, ensure_ascii=False)


def _valid_stage1_bear_json(max_seq: int = 40) -> str:
    payload: dict[str, Any] = {
        "cycle_position": "normal_channel",
        "direction": "bearish",
        "diagnosis_confidence": 80,
        "market_phase": "stable",
        "detected_patterns": [],
        "key_signals": ["LH+LL 结构延续"],
        "htf_context": "周线下跌通道",
        "entry_setup": "反弹 EMA20 寻找做空机会",
        "strategy_files_needed": ["下跌通道分析识别.txt"],
        "bar_by_bar_summary": make_bar_by_bar_summary(5),
        "gate_trace": make_mandatory_gate_trace_proceed(max_seq=max_seq),
        "gate_result": "proceed",
    }
    return json.dumps(payload, ensure_ascii=False)


def _valid_stage2_short_json(k1_high: float) -> str:
    entry = round(k1_high + 0.4, 2)
    sl = round(entry + 1.0, 2)
    tp1 = round(entry - 2.0, 2)
    tp2 = round(entry - 3.0, 2)
    payload: dict[str, Any] = {
        "decision": {
            "order_type": "限价单",
            "order_direction": "做空",
            "entry_price": entry,
            "stop_loss_price": sl,
            "take_profit_price": tp1,
            "take_profit_price_2": tp2,
            "reasoning": "下跌通道反弹阻力位挂限价空单。",
            "diagnosis_confidence": 80,
            "diagnosis_confidence_reasoning": "延续阶段一结论",
            "trade_confidence": 78,
            "trade_confidence_reasoning": "结构与盈亏比清晰",
            "estimated_win_rate": 60,
            "estimated_win_rate_reasoning": "顺势反弹做空高胜率",
            "key_factors": ["下跌通道"],
            "watch_points": ["观察 K1 高点压制"],
            "risk_assessment": "止损结构清晰",
            "invalidation_condition": f"突破 {sl:.2f}",
        },
        "bar_analysis": {
            "signal_bar": {"bar": "K2", "quality": "strong", "pattern": "l2", "comment": "强阴"},
            "entry_bar": {
                "bar": None,
                "strength": "not_triggered",
                "follow_through": "pending",
                "still_valid": True,
                "freshness": "pending",
            },
        },
        "diagnosis_summary": {
            "cycle_position": "normal_channel",
            "direction": "bearish",
            "key_signals": ["LH+LL 结构延续"],
        },
        "decision_trace": [
            {
                "node_id": "9.0",
                "question": "存在合格信号棒?",
                "answer": "是",
                "reason": "K2 强阴",
                "bar_range": "K2",
            },
            {
                "node_id": "10.1",
                "question": "止损在结构外?",
                "answer": "是",
                "reason": "止损合理",
                "bar_range": "K2-K1",
            },
            {
                "node_id": "10.2",
                "question": "止盈合理?",
                "answer": "是",
                "reason": "2R",
                "bar_range": "K5-K1",
            },
            {
                "node_id": "10.3",
                "question": "交易者方程为正?",
                "answer": "是",
                "reason": "胜率60% 2R",
                "bar_range": "K2-K1",
            },
        ],
        "terminal": {"node_id": "10.3", "outcome": "trade", "label": "执行限价做空计划"},
        "next_cycle_prediction": {
            "cycle": "normal_channel",
            "direction": "bearish",
            "probabilities": {
                "spike": 5,
                "micro_channel": 5,
                "tight_channel": 10,
                "normal_channel": 45,
                "broad_channel": 15,
                "trending_tr": 10,
                "trading_range": 5,
                "extreme_tr": 5,
            },
            "reasoning": "下跌通道延续概率最高。",
            "unpredictable": False,
            "features_used": ["stage1_diagnosis"],
        },
    }
    return json.dumps(payload, ensure_ascii=False)


def _wait_terminal(client: TestClient, url: str, timeout_s: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(url)
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in ("completed", "cancelled", "failed"):
            return body
        time.sleep(0.02)
    raise AssertionError(f"Job at {url} did not reach terminal status within {timeout_s}s")


def _build_e2e_app(
    root: Path,
    *,
    bars: list[KlineBar],
    drift_sign: float,
    llm_responses: list[str],
    kronos_available: bool = True,
) -> tuple[Any, Path, _FakeWebKronosBackend]:
    settings_path = root / "settings.json"
    cfg = Settings(
        provider=AIProviderSettings(
            base_url="https://api.deepseek.com",
            api_key="sk-secret-t4-e2e-9999",
            model="deepseek-chat",
            thinking=False,
        ),
        kronos=KronosSettings(lookback=40, pred_len=15, sample_count=8),
    )
    save_settings(cfg, settings_path)

    pending_dir = root / "pending"
    exp_dir = root / "experience"
    pending_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    store = WebStore(root / "web_index.db")
    jm = JobManager(max_workers=4)
    market_svc = MarketService(
        source_factory=lambda _kind: _FakeWebDataSource(bars),
        universe_loader=lambda: (["300725"], {"300725": "药石科技"}),
    )
    settings_svc = SettingsService(settings_path=settings_path)
    backend = _FakeWebKronosBackend(available=kronos_available, drift_sign=drift_sign)
    kronos_core = KronosService(backend=backend)
    llm_client = _ScriptedLLMClient(llm_responses)

    app = create_app(
        auth_config=resolve_auth_config(host="127.0.0.1", password=""),
        job_manager=jm,
        market_service=market_svc,
        settings_service=settings_svc,
        kronos_service=kronos_core,
        web_store=store,
        records_dir=pending_dir,
        static_dir=None,
    )
    app.state.analysis_service = AnalysisService(
        job_manager=jm,
        market_service=market_svc,
        store=store,
        pending_dir=pending_dir,
        prompt_dir=_make_prompt_dir(root),
        experience_dir=exp_dir,
        settings_loader=settings_svc.load_current_settings,
        llm_client_factory=lambda _p: llm_client,
        kronos_service=app.state.kronos_service,
    )
    return app, pending_dir, backend


def test_web_e2e_standalone_kronos_no_disk_files_and_analysis_persists_for_history_replay(
    tmp_path: Path,
) -> None:
    """Standalone Kronos creates zero record files; Kronos-enabled two-stage run persists by Record ID and replays on GET /api/records/{record_id}."""
    frame = _make_closed_frame(count=50)
    bars = list(frame.bars)
    app, pending_dir, backend = _build_e2e_app(
        tmp_path,
        bars=bars,
        drift_sign=1.0,
        llm_responses=[
            _valid_stage1_json(max_seq=40),
            _valid_stage2_long_json(bars[0].low),
        ],
    )

    with TestClient(app) as client:
        # 1. Standalone Workbench Kronos forecast MUST remain strictly in-memory (no disk files in records/pending)
        k_resp = client.post(
            "/api/kronos/forecasts",
            json={
                "source": "ashare",
                "symbol": "300725",
                "timeframe": "1d",
                "pred_len": 15,
                "sample_count": 8,
            },
        )
        assert k_resp.status_code == 200
        k_done = _wait_terminal(client, f"/api/kronos/forecasts/{k_resp.json()['job_id']}")
        assert k_done["status"] == "completed"
        assert len(backend.predict_calls) == 1
        assert list(pending_dir.glob("*.json")) == []

        # 2. Two-stage analysis with include_kronos=True reuses cache and persists kronos_forecast inside Record ID JSON
        a_resp = client.post(
            "/api/analysis/runs",
            json={
                "source": "ashare",
                "symbol": "300725",
                "timeframe": "1d",
                "bars": 40,
                "mode": "two_stage",
                "include_kronos": True,
                "kronos_pred_len": 15,
            },
        )
        assert a_resp.status_code == 200
        a_done = _wait_terminal(client, f"/api/analysis/runs/{a_resp.json()['job_id']}")
        assert a_done["status"] == "completed"
        record_id = a_done["record_id"]
        assert isinstance(record_id, str) and record_id
        assert len(backend.predict_calls) == 1  # Reused cached standalone forecast

        # Verify persisted JSON on disk contains kronos_forecast verbatim
        record_file = pending_dir / f"{record_id}.json"
        assert record_file.is_file()
        persisted = json.loads(record_file.read_text(encoding="utf-8"))
        assert persisted["kronos_forecast"] is not None
        assert persisted["kronos_forecast"]["pred_len"] == 15
        assert len(persisted["kronos_forecast"]["predicted_bars"]) == 15
        assert len(persisted["kronos_forecast"]["quantiles"]) == 15
        assert persisted["kronos_forecast"]["summary"]["bias"] == "bullish"
        assert persisted["kronos_forecast"]["disclaimer"]

        # 3. History list & detail endpoints replay persisted forecast and deterministic alignment
        list_resp = client.get("/api/records")
        assert list_resp.status_code == 200
        assert any(it["record_id"] == record_id for it in list_resp.json()["items"])

        detail_resp = client.get(f"/api/records/{record_id}")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["record_id"] == record_id
        assert detail["kronos_forecast"] == persisted["kronos_forecast"]
        assert detail["analysis"]["kronos_forecast"] == persisted["kronos_forecast"]
        assert detail["kronos_alignment"]["status"] == "aligned"
        assert detail["kronos_alignment"]["label"] == "PA 与 Kronos 共振"
        assert detail["kronos_alignment"]["pa_direction"] == "bullish"
        assert detail["kronos_alignment"]["kronos_bias"] == "bullish"
        assert detail["analysis"]["kronos_alignment"] == detail["kronos_alignment"]
        # Forecast timestamps strictly follow historical K1 bar for chart overlay alignment
        assert detail["kronos_forecast"]["predicted_bars"][0]["time"] > detail["bars"][-1]["time"]


def test_history_detail_projects_divergent_long_only_pure_pa_and_legacy_records(
    tmp_path: Path,
) -> None:
    """GET /api/records/{record_id} returns divergent/neutral alignment, None for pure-PA, and loads legacy JSON without kronos_forecast."""
    frame = _make_closed_frame(count=50)
    bars = list(frame.bars)

    # Case A: Bearish Kronos vs bullish PA long -> divergent alignment persisted & replayed
    app_div, dir_div, _ = _build_e2e_app(
        tmp_path / "divergent",
        bars=bars,
        drift_sign=-1.0,
        llm_responses=[
            _valid_stage1_json(max_seq=40),
            _valid_stage2_long_json(bars[0].low),
        ],
    )
    with TestClient(app_div) as client:
        r = client.post(
            "/api/analysis/runs",
            json={
                "source": "ashare",
                "symbol": "300725",
                "timeframe": "1d",
                "bars": 40,
                "mode": "two_stage",
                "include_kronos": True,
            },
        )
        done = _wait_terminal(client, f"/api/analysis/runs/{r.json()['job_id']}")
        assert done["status"] == "completed"
        rid = done["record_id"]
        detail = client.get(f"/api/records/{rid}").json()
        assert detail["kronos_forecast"]["summary"]["bias"] == "bearish"
        assert detail["kronos_alignment"]["status"] == "divergent"
        assert detail["kronos_alignment"]["label"] == "PA 与 Kronos 分歧"
        assert detail["analysis"]["kronos_alignment"] == detail["kronos_alignment"]

        # Drop a legacy desktop JSON file without kronos_forecast key into pending_dir
        legacy_rid = "2025-10-12_10-30-00_XAUUSDm_15m"
        legacy_payload = _base_record_dict()
        legacy_payload["meta"]["symbol"] = "XAUUSDm"
        legacy_payload["meta"]["timeframe"] = "15m"
        legacy_payload["meta"]["timestamp_local_ms"] = 1_760_236_200_000
        assert "kronos_forecast" not in legacy_payload
        (dir_div / f"{legacy_rid}.json").write_text(
            json.dumps(legacy_payload, ensure_ascii=False),
            encoding="utf-8",
        )
        legacy_list = client.get("/api/records").json()
        assert any(it["record_id"] == legacy_rid for it in legacy_list["items"])
        legacy_detail = client.get(f"/api/records/{legacy_rid}").json()
        assert legacy_detail["kronos_forecast"] is None
        assert legacy_detail["kronos_alignment"] is None
        assert legacy_detail["analysis"]["kronos_forecast"] is None
        assert legacy_detail["analysis"]["kronos_alignment"] is None

    # Case B: Pure-PA run stores null kronos_forecast and replays as None
    app_pure, dir_pure, backend_pure = _build_e2e_app(
        tmp_path / "pure_pa",
        bars=bars,
        drift_sign=1.0,
        llm_responses=[
            _valid_stage1_json(max_seq=40),
            _valid_stage2_long_json(bars[0].low),
        ],
    )
    with TestClient(app_pure) as client:
        r = client.post(
            "/api/analysis/runs",
            json={
                "source": "ashare",
                "symbol": "300725",
                "timeframe": "1d",
                "bars": 40,
                "mode": "two_stage",
                "include_kronos": False,
            },
        )
        done = _wait_terminal(client, f"/api/analysis/runs/{r.json()['job_id']}")
        assert done["status"] == "completed"
        assert len(backend_pure.predict_calls) == 0
        rid = done["record_id"]
        persisted = json.loads((dir_pure / f"{rid}.json").read_text(encoding="utf-8"))
        assert persisted["kronos_forecast"] is None
        detail = client.get(f"/api/records/{rid}").json()
        assert detail["kronos_forecast"] is None
        assert detail["kronos_alignment"] is None
        assert detail["analysis"]["kronos_forecast"] is None
        assert detail["analysis"]["kronos_alignment"] is None

    # Case C: long_only=True suppresses short order -> preserves kronos_forecast & neutral alignment on replay
    app_lo, dir_lo, _ = _build_e2e_app(
        tmp_path / "long_only",
        bars=bars,
        drift_sign=-1.0,
        llm_responses=[
            _valid_stage1_bear_json(max_seq=40),
            _valid_stage2_short_json(bars[0].high),
        ],
    )
    with TestClient(app_lo) as client:
        r = client.post(
            "/api/analysis/runs",
            json={
                "source": "ashare",
                "symbol": "300725",
                "timeframe": "1d",
                "bars": 40,
                "mode": "two_stage",
                "long_only": True,
                "include_kronos": True,
            },
        )
        done = _wait_terminal(client, f"/api/analysis/runs/{r.json()['job_id']}")
        assert done["status"] == "completed"
        rid = done["record_id"]
        persisted = json.loads((dir_lo / f"{rid}.json").read_text(encoding="utf-8"))
        assert persisted["kronos_forecast"] is not None
        detail = client.get(f"/api/records/{rid}").json()
        assert detail["analysis"]["decision"]["long_only_suppressed"] is True
        assert detail["kronos_forecast"] == persisted["kronos_forecast"]
        assert detail["kronos_alignment"]["status"] == "neutral"
        assert detail["kronos_alignment"]["pa_direction"] == "neutral"

    # Case D: Kronos unavailable (degraded to pure PA) -> persists kronos_forecast=None & replays cleanly
    app_deg, dir_deg, _ = _build_e2e_app(
        tmp_path / "degraded",
        bars=bars,
        drift_sign=1.0,
        llm_responses=[
            _valid_stage1_json(max_seq=40),
            _valid_stage2_long_json(bars[0].low),
        ],
        kronos_available=False,
    )
    with TestClient(app_deg) as client:
        r = client.post(
            "/api/analysis/runs",
            json={
                "source": "ashare",
                "symbol": "300725",
                "timeframe": "1d",
                "bars": 40,
                "mode": "two_stage",
                "include_kronos": True,
            },
        )
        done = _wait_terminal(client, f"/api/analysis/runs/{r.json()['job_id']}")
        assert done["status"] == "completed"
        assert done["kronos_notice"] is not None
        rid = done["record_id"]
        persisted = json.loads((dir_deg / f"{rid}.json").read_text(encoding="utf-8"))
        assert persisted["kronos_forecast"] is None
        detail = client.get(f"/api/records/{rid}").json()
        assert detail["kronos_forecast"] is None
        assert detail["kronos_alignment"] is None
