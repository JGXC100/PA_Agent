"""End-to-end HTTP/SSE integration tests for Kronos preflight linkage, cache reuse,
cooperative cancellation, graceful degradation, and alignment in Web Analysis API (#63).
"""
from __future__ import annotations

import copy
import json
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from fastapi.testclient import TestClient

from pa_agent.ai.provider import AIReply, AIUsage
from pa_agent.config.settings import (
    AIProviderSettings,
    KronosModelSize,
    KronosSettings,
    Settings,
    save_settings,
)
from pa_agent.data.base import DataSource, KlineBar, KlineFrame
from pa_agent.kronos import (
    KRONOS_REQUIRED_PACKAGES,
    KronosBackendPredictRequest,
    KronosBackendPredictResponse,
    KronosBackendStatus,
    KronosCancelledError,
    KronosDependencyError,
    KronosPreloadResult,
    KronosService,
    KronosUnloadResult,
)
from pa_agent.records.pending_writer import PendingWriter
from pa_agent.records.schema import AnalysisRecord, RecordMeta
from pa_agent.scanner import FAST_SCAN_SYSTEM_PROMPT, FastScanResult
from pa_agent.util.threading import CancelToken, OrchestratorEvent
from pa_agent.web.analysis_service import AnalysisService
from pa_agent.web.app import create_app
from pa_agent.web.auth import resolve_auth_config
from pa_agent.web.jobs import JobManager
from pa_agent.web.market import MarketService
from pa_agent.web.routes.settings import SettingsService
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


def _create_prompt_dir(tmp_path: Path) -> Path:
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    for fname in _PROMPT_FILES:
        (prompt_dir / fname).write_text(f"[PROMPT:{fname}]", encoding="utf-8")
    return prompt_dir


def _make_bars_newest_first(count: int = 80) -> list[KlineBar]:
    base = datetime(2025, 9, 1, 0, 0, tzinfo=_CN_TZ)
    asc: list[KlineBar] = []
    price = 30.0
    cur = base
    built = 0
    while built < count:
        if cur.weekday() < 5:
            ts_ms = float(int(cur.timestamp() * 1000))
            o = round(price, 2)
            c = round(price + 0.25, 2)
            h = round(c + 0.16, 2)
            lo = round(o - 0.12, 2)
            vol = 180_000.0 + built * 1000.0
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
                    pct_chg=0.8,
                    closed=True,
                )
            )
            price = c
            built += 1
        cur += timedelta(days=1)
    return list(reversed(asc))


class _FakeDataSource(DataSource):
    def __init__(self, bars: list[KlineBar]) -> None:
        self._bars = list(bars)
        self.fetch_calls: list[int] = []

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
        self.fetch_calls.append(n)
        return list(self._bars[:n])


class _FakeKronosBackend:
    def __init__(
        self,
        *,
        available: bool = True,
        drift_sign: float = 1.0,
        predict_hook: Callable[[KronosBackendPredictRequest, CancelToken | None], np.ndarray]
        | None = None,
    ) -> None:
        self.available = available
        self.drift_sign = drift_sign
        self.predict_hook = predict_hook
        self.predict_calls: list[KronosBackendPredictRequest] = []
        self.loaded_model: KronosModelSize | None = None

    def probe_status(self, settings: KronosSettings) -> KronosBackendStatus:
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
        if self.predict_hook is not None:
            trajectories = self.predict_hook(request, cancel_token)
        else:
            last_close = float(request.ohlcv_history[-1, 3])
            trajectories = np.zeros(
                (request.sample_count, request.pred_len, 6), dtype=np.float64
            )
            for s in range(request.sample_count):
                step_drift = self.drift_sign * (0.005 + 0.0005 * s)
                prev = last_close
                for t in range(request.pred_len):
                    o = prev
                    c = max(0.01, o * (1.0 + step_drift))
                    h = max(o, c) * 1.004
                    lo = min(o, c) * 0.996
                    trajectories[s, t] = [o, h, lo, c, 10_000.0, c * 10_000.0]
                    prev = c
        return KronosBackendPredictResponse(
            trajectories=trajectories,
            resolved_device="cpu",
            weight_source="huggingface:https://huggingface.co",
        )


class _RecordingLLMClient:
    """Fake LLMClient capturing exact Stage 1 / Stage 2 / Fast messages."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []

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
        _ = (thinking, reasoning_effort, cancel_token, timeout_s)
        self.calls.append(copy.deepcopy(messages))
        content = self._responses.pop(0)
        if on_reasoning_token:
            on_reasoning_token("思考完成")
        if on_content_token:
            on_content_token(content)
        return AIReply(
            content=content,
            reasoning_content="思考完成",
            usage=AIUsage(prompt_tokens=2000, cached_prompt_tokens=1400, completion_tokens=300),
            raw={"content": content},
            request_id="req-web-test",
            latency_ms=12.0,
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


def _valid_stage1_json(max_seq: int = 40) -> str:
    return json.dumps(
        {
            "cycle_position": "normal_channel",
            "direction": "bullish",
            "diagnosis_confidence": 82,
            "market_phase": "stable",
            "detected_patterns": [],
            "key_signals": ["多头通道延续"],
            "htf_context": "日线多头结构",
            "entry_setup": "回调限价做多",
            "strategy_files_needed": ["上涨通道分析识别.txt"],
            "bar_by_bar_summary": make_bar_by_bar_summary(5),
            "gate_trace": make_mandatory_gate_trace_proceed(max_seq=max_seq),
            "gate_result": "proceed",
        },
        ensure_ascii=False,
    )


def _valid_stage2_long_json(k1_low: float) -> str:
    entry = round(k1_low - 0.4, 2)
    stop = round(entry - 1.0, 2)
    tp1 = round(entry + 2.0, 2)
    tp2 = round(entry + 3.0, 2)
    return json.dumps(
        {
            "decision": {
                "order_type": "限价单",
                "order_direction": "做多",
                "entry_price": entry,
                "stop_loss_price": stop,
                "take_profit_price": tp1,
                "take_profit_price_2": tp2,
                "reasoning": "顺多通道回踩限价接多。",
                "diagnosis_confidence": 82,
                "diagnosis_confidence_reasoning": "与阶段一一致",
                "trade_confidence": 78,
                "trade_confidence_reasoning": "通道支撑清晰",
                "estimated_win_rate": 60,
                "estimated_win_rate_reasoning": "顺势回调高胜率",
                "key_factors": ["上涨通道"],
                "watch_points": ["关注支撑测试"],
                "risk_assessment": "止损清晰",
                "invalidation_condition": f"跌破 {stop:.2f}",
            },
            "diagnosis_summary": {
                "cycle_position": "normal_channel",
                "direction": "bullish",
                "key_signals": ["多头通道延续"],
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
            "terminal": {"node_id": "10.3", "outcome": "trade", "label": "限价做多"},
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
                "reasoning": "通道延续",
                "unpredictable": False,
                "features_used": ["stage1_diagnosis"],
            },
        },
        ensure_ascii=False,
    )


def _parse_sse(body: str) -> list[tuple[int, str, dict[str, Any]]]:
    frames: list[tuple[int, str, dict[str, Any]]] = []
    for raw_block in body.split("\n\n"):
        block = raw_block.strip()
        if not block or block.startswith(":"):
            continue
        eid = 0
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("id:"):
                eid = int(line.split(":", 1)[1].strip())
            elif line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            frames.append((eid, event_name, json.loads("\n".join(data_lines))))
    return frames


def _wait_analysis_terminal(client: TestClient, job_id: str, timeout_s: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(f"/api/analysis/runs/{job_id}")
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in ("completed", "cancelled", "failed"):
            return body
        time.sleep(0.02)
    raise AssertionError(f"Analysis job {job_id} did not reach terminal status in {timeout_s}s")


def _wait_kronos_terminal(client: TestClient, job_id: str, timeout_s: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(f"/api/kronos/forecasts/{job_id}")
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in ("completed", "cancelled", "failed"):
            return body
        time.sleep(0.02)
    raise AssertionError(f"Kronos job {job_id} did not reach terminal status in {timeout_s}s")


def _build_test_app(
    tmp_path: Path,
    *,
    bars: list[KlineBar],
    backend: _FakeKronosBackend,
    llm_client: _RecordingLLMClient | None = None,
    kronos_settings: KronosSettings | None = None,
    api_key: str = "sk-super-secret-9999",
    orchestrator_factory: Any = None,
    fast_scanner_factory: Any = None,
):
    settings_path = tmp_path / "settings.json"
    cfg = Settings(
        provider=AIProviderSettings(
            base_url="https://api.deepseek.com",
            api_key=api_key,
            model="deepseek-chat",
            thinking=False,
        ),
        kronos=kronos_settings or KronosSettings(lookback=40, pred_len=20, sample_count=10),
    )
    save_settings(cfg, settings_path)

    data_source = _FakeDataSource(bars)
    market_svc = MarketService(
        source_factory=lambda _kind: data_source,
        universe_loader=lambda: (["300725"], {"300725": "药石科技"}),
    )
    job_mgr = JobManager(max_workers=4)
    settings_svc = SettingsService(settings_path=settings_path)
    kronos_core = KronosService(backend=backend)
    pending_dir = tmp_path / "pending"
    exp_dir = tmp_path / "experience"
    pending_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)
    prompt_dir = _create_prompt_dir(tmp_path)

    app = create_app(
        auth_config=resolve_auth_config(host="127.0.0.1", password=""),
        job_manager=job_mgr,
        market_service=market_svc,
        settings_service=settings_svc,
        kronos_service=kronos_core,
        records_dir=pending_dir,
    )
    app.state.analysis_service = AnalysisService(
        job_manager=job_mgr,
        market_service=market_svc,
        pending_dir=pending_dir,
        prompt_dir=prompt_dir,
        experience_dir=exp_dir,
        settings_loader=settings_svc.load_current_settings,
        llm_client_factory=(lambda _p: llm_client) if llm_client is not None else None,
        orchestrator_factory=orchestrator_factory,
        fast_scanner_factory=fast_scanner_factory,
        kronos_service=app.state.kronos_service,
    )
    return app, data_source


def test_analysis_preflight_reuses_matching_kronos_cache_without_redundant_inference(
    tmp_path: Path,
) -> None:
    bars = _make_bars_newest_first(60)
    backend = _FakeKronosBackend(available=True, drift_sign=1.0)
    llm_client = _RecordingLLMClient(
        [_valid_stage1_json(max_seq=40), _valid_stage2_long_json(bars[0].low)]
    )
    app, _ = _build_test_app(tmp_path, bars=bars, backend=backend, llm_client=llm_client)

    with TestClient(app) as client:
        # 1. User runs standalone Kronos forecast on Workbench (pred_len=30, sample_count=12)
        k_create = client.post(
            "/api/kronos/forecasts",
            json={
                "source": "ashare",
                "symbol": "300725",
                "timeframe": "1d",
                "pred_len": 30,
                "sample_count": 12,
            },
        )
        assert k_create.status_code == 200
        k_done = _wait_kronos_terminal(client, k_create.json()["job_id"])
        assert k_done["status"] == "completed"
        assert len(backend.predict_calls) == 1

        # 2. User runs two-stage AI analysis with include_kronos=True and matching pred_len=30
        a_create = client.post(
            "/api/analysis/runs",
            json={
                "source": "ashare",
                "symbol": "300725",
                "timeframe": "1d",
                "bars": 40,
                "mode": "two_stage",
                "include_kronos": True,
                "kronos_pred_len": 30,
                "kronos_sample_count": 10,  # differs from standalone 12, still hits analysis cache!
            },
        )
        assert a_create.status_code == 200
        created = a_create.json()
        assert created["include_kronos"] is True

        done = _wait_analysis_terminal(client, created["job_id"])
        assert done["status"] == "completed"
        # ZERO redundant Kronos inference!
        assert len(backend.predict_calls) == 1

        assert done["include_kronos"] is True
        assert done["kronos_cached"] is True
        assert done["kronos_notice"] is None
        assert done["kronos_forecast"]["pred_len"] == 30
        assert done["kronos_alignment"]["status"] == "aligned"
        assert done["result"]["kronos_forecast"]["pred_len"] == 30
        assert done["result"]["kronos_alignment"]["status"] == "aligned"

        # Stage 1 prompt has ZERO Kronos content; Stage 2 user turn receives Kronos soft reference
        assert len(llm_client.calls) == 2
        for msg in llm_client.calls[0]:
            assert "Kronos" not in str(msg.get("content", ""))
        assert "Kronos 量化统计参考" in llm_client.calls[1][-1]["content"]
        assert "未来30根" in llm_client.calls[1][-1]["content"]

        # SSE replay stream includes sticky kronos_forecast(cached=True) and result
        sse_resp = client.get(f"/api/analysis/runs/{created['job_id']}/stream")
        assert sse_resp.status_code == 200
        frames = _parse_sse(sse_resp.text)
        kronos_frames = [data for _eid, ev, data in frames if ev == "kronos_forecast"]
        assert len(kronos_frames) == 1
        assert kronos_frames[0]["cached"] is True
        assert kronos_frames[0]["forecast"]["pred_len"] == 30


def test_analysis_preflight_auto_runs_on_cache_miss_honors_settings_default_and_override(
    tmp_path: Path,
) -> None:
    bars = _make_bars_newest_first(60)
    # Bearish Kronos trajectories vs bullish PA long order -> divergent alignment
    backend = _FakeKronosBackend(available=True, drift_sign=-1.0)
    llm_client = _RecordingLLMClient(
        [
            _valid_stage1_json(max_seq=40),
            _valid_stage2_long_json(bars[0].low),
            _valid_stage1_json(max_seq=40),
            _valid_stage2_long_json(bars[0].low),
        ]
    )
    app, _ = _build_test_app(
        tmp_path,
        bars=bars,
        backend=backend,
        llm_client=llm_client,
        kronos_settings=KronosSettings(
            lookback=40,
            pred_len=20,
            sample_count=8,
            inject_into_analysis=True,
        ),
    )

    with TestClient(app) as client:
        # 1. Omitting include_kronos inherits settings.kronos.inject_into_analysis=True
        create_auto = client.post(
            "/api/analysis/runs",
            json={
                "source": "ashare",
                "symbol": "300725",
                "timeframe": "1d",
                "bars": 40,
                "mode": "two_stage",
            },
        )
        assert create_auto.status_code == 200
        assert create_auto.json()["include_kronos"] is True
        done_auto = _wait_analysis_terminal(client, create_auto.json()["job_id"])
        assert done_auto["status"] == "completed"
        assert len(backend.predict_calls) == 1
        assert done_auto["kronos_cached"] is False
        assert done_auto["kronos_forecast"]["summary"]["bias"] == "bearish"
        assert done_auto["kronos_alignment"]["status"] == "divergent"
        assert done_auto["result"]["kronos_alignment"]["status"] == "divergent"

        sse_frames = _parse_sse(client.get(f"/api/analysis/runs/{create_auto.json()['job_id']}/stream").text)
        preflight_msgs = [
            data.get("message", "")
            for _eid, ev, data in sse_frames
            if ev == "stage_status" and data.get("stage") == "preflight"
        ]
        assert any("Kronos" in m or "蒙特卡洛" in m for m in preflight_msgs)
        assert any(ev == "kronos_forecast" and data.get("cached") is False for _eid, ev, data in sse_frames)

        # 2. Explicit include_kronos=False overrides settings default -> pure PA run
        create_off = client.post(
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
        assert create_off.status_code == 200
        assert create_off.json()["include_kronos"] is False
        done_off = _wait_analysis_terminal(client, create_off.json()["job_id"])
        assert done_off["status"] == "completed"
        assert len(backend.predict_calls) == 1  # unchanged
        assert done_off["kronos_forecast"] is None
        assert done_off["kronos_alignment"] is None
        assert done_off["result"]["kronos_forecast"] is None
        assert done_off["result"]["kronos_alignment"] is None
        # Second run's Stage 2 prompt has zero Kronos text
        assert "Kronos" not in llm_client.calls[3][-1]["content"]


def test_analysis_fast_mode_injects_kronos_and_projects_alignment(tmp_path: Path) -> None:
    bars = _make_bars_newest_first(60)
    k1_close = bars[0].close
    backend = _FakeKronosBackend(available=True, drift_sign=1.0)
    fast_json = json.dumps(
        {
            "cycle_position": "normal_channel",
            "direction": "bullish",
            "action": "deep_dive",
            "score": 84,
            "setup_type": "H2",
            "order_direction": "做多",
            "entry_hint": round(k1_close, 2),
            "stop_hint": round(k1_close - 1.0, 2),
            "tp1_hint": round(k1_close + 2.0, 2),
            "key_signals": ["多头回踩信号"],
            "summary": "多头通道顺势回踩",
        },
        ensure_ascii=False,
    )
    llm_client = _RecordingLLMClient([fast_json])
    app, _ = _build_test_app(tmp_path, bars=bars, backend=backend, llm_client=llm_client)

    with TestClient(app) as client:
        resp = client.post(
            "/api/analysis/runs",
            json={
                "source": "ashare",
                "symbol": "300725",
                "timeframe": "1d",
                "bars": 40,
                "mode": "fast",
                "include_kronos": True,
            },
        )
        assert resp.status_code == 200
        done = _wait_analysis_terminal(client, resp.json()["job_id"])
        assert done["status"] == "completed"
        assert done["kronos_forecast"]["summary"]["bias"] == "bullish"
        assert done["kronos_alignment"]["status"] == "aligned"
        assert done["result"]["kronos_forecast"]["summary"]["bias"] == "bullish"
        assert done["result"]["kronos_alignment"]["status"] == "aligned"

        assert len(llm_client.calls) == 1
        assert llm_client.calls[0][0]["content"] == FAST_SCAN_SYSTEM_PROMPT
        assert "Kronos 量化统计参考" in llm_client.calls[0][1]["content"]


def test_analysis_preflight_degrades_gracefully_on_missing_deps_and_runtime_error(
    tmp_path: Path,
) -> None:
    bars = _make_bars_newest_first(60)
    secret_key = "sk-super-secret-9999"

    # Case A: missing optional [kronos] dependencies
    backend_missing = _FakeKronosBackend(available=False)
    llm_a = _RecordingLLMClient(
        [_valid_stage1_json(max_seq=40), _valid_stage2_long_json(bars[0].low)]
    )
    app_a, ds_a = _build_test_app(
        tmp_path / "missing_deps",
        bars=bars,
        backend=backend_missing,
        llm_client=llm_a,
        api_key=secret_key,
    )
    with TestClient(app_a) as client:
        res = client.post(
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
        assert res.status_code == 200
        job_id = res.json()["job_id"]
        done = _wait_analysis_terminal(client, job_id)
        assert done["status"] == "completed"
        assert done["kronos_forecast"] is None
        assert done["kronos_alignment"] is None
        assert done["kronos_notice"] is not None
        assert done["kronos_notice"]["level"] == "warning"
        assert done["kronos_notice"]["code"] == "kronos_dependencies_missing"
        assert "pip install" in done["kronos_notice"].get("install_hint", "")
        # Did NOT waste an extra 400-bar Kronos fetch when optional deps are missing
        assert len(ds_a.fetch_calls) == 1
        assert "Kronos" not in llm_a.calls[1][-1]["content"]

        frames = _parse_sse(client.get(f"/api/analysis/runs/{job_id}/stream").text)
        notices = [data for _eid, ev, data in frames if ev == "kronos_notice"]
        assert len(notices) == 1
        assert notices[0]["code"] == "kronos_dependencies_missing"

    # Case B: non-cancellation runtime error containing a secret -> sanitized notice + pure PA succeeds
    def _boom(_req: KronosBackendPredictRequest, _tok: CancelToken | None) -> np.ndarray:
        raise RuntimeError(f"CUDA OOM while authenticating with {secret_key}")

    backend_err = _FakeKronosBackend(available=True, predict_hook=_boom)
    llm_b = _RecordingLLMClient(
        [_valid_stage1_json(max_seq=40), _valid_stage2_long_json(bars[0].low)]
    )
    app_b, _ = _build_test_app(
        tmp_path / "runtime_err",
        bars=bars,
        backend=backend_err,
        llm_client=llm_b,
        api_key=secret_key,
    )
    with TestClient(app_b) as client:
        res = client.post(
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
        assert res.status_code == 200
        job_id = res.json()["job_id"]
        done = _wait_analysis_terminal(client, job_id)
        assert done["status"] == "completed"
        assert done["kronos_forecast"] is None
        assert done["kronos_notice"] is not None
        assert secret_key not in done["kronos_notice"]["message"]
        assert "CUDA OOM" in done["kronos_notice"]["message"]

        sse_text = client.get(f"/api/analysis/runs/{job_id}/stream").text
        assert secret_key not in sse_text
        frames = _parse_sse(sse_text)
        assert any(ev == "kronos_notice" for _eid, ev, _data in frames)


def test_analysis_preflight_respects_cooperative_cancellation_during_kronos(
    tmp_path: Path,
) -> None:
    bars = _make_bars_newest_first(60)
    entered_predict = threading.Event()

    def _blocking_predict(_req: KronosBackendPredictRequest, tok: CancelToken | None) -> np.ndarray:
        entered_predict.set()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if tok is not None and tok.is_set():
                raise KronosCancelledError("cancelled during preflight")
            time.sleep(0.01)
        raise AssertionError("cancel_token was not observed inside Kronos preflight")

    backend = _FakeKronosBackend(available=True, predict_hook=_blocking_predict)
    llm_client = _RecordingLLMClient([])
    app, _ = _build_test_app(tmp_path, bars=bars, backend=backend, llm_client=llm_client)

    with TestClient(app) as client:
        res = client.post(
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
        assert res.status_code == 200
        job_id = res.json()["job_id"]

        assert entered_predict.wait(timeout=3.0)
        cancel_resp = client.post(f"/api/analysis/runs/{job_id}/cancel")
        assert cancel_resp.status_code == 200

        done = _wait_analysis_terminal(client, job_id)
        assert done["status"] == "cancelled"
        assert done["kronos_notice"] is None
        assert len(llm_client.calls) == 0


def test_analysis_service_guards_kronos_kwargs_for_minimal_custom_fakes(tmp_path: Path) -> None:
    bars = _make_bars_newest_first(60)
    backend = _FakeKronosBackend(available=True, drift_sign=1.0)

    class _MinimalFakeOrch:
        def __init__(self, pending_writer: PendingWriter) -> None:
            self._pw = pending_writer

        # Deliberately omits kronos_summary_text and **kwargs to mirror legacy test fakes
        def submit(
            self,
            frame: KlineFrame,
            cancel_token: CancelToken,
            on_event: Any,
            *,
            on_stage1_reasoning: Any = None,
            on_stage1_content: Any = None,
            on_stage2_reasoning: Any = None,
            on_stage2_content: Any = None,
            on_stage2_files: Any = None,
            previous_record: Any = None,
            incremental_new_bar_count: int | None = None,
        ) -> AnalysisRecord:
            _ = (
                cancel_token,
                on_stage1_reasoning,
                on_stage1_content,
                on_stage2_reasoning,
                on_stage2_content,
                on_stage2_files,
                previous_record,
                incremental_new_bar_count,
            )
            on_event(OrchestratorEvent.Stage1Started)
            on_event(OrchestratorEvent.Stage1Done)
            on_event(OrchestratorEvent.Stage2Started)
            on_event(OrchestratorEvent.Stage2Done)
            rec = AnalysisRecord(
                meta=RecordMeta(
                    timestamp_local_iso="2026-03-10T15:00:00+08:00",
                    timestamp_local_ms=1_773_126_000_000,
                    symbol=frame.symbol,
                    timeframe=frame.timeframe,
                    bar_count=len(frame.bars),
                    ai_provider={"model": "fake"},
                    decision_stance="balanced",
                ),
                kline_data=[],
                htf_text="",
                stage1_messages=[],
                stage1_response={},
                stage1_diagnosis={"cycle_position": "normal_channel", "direction": "bullish", "gate_result": "proceed"},
                stage2_messages=[],
                stage2_response={},
                stage2_decision={
                    "diagnosis_summary": {"cycle_position": "normal_channel", "direction": "bullish"},
                    "decision": {
                        "order_type": "限价单",
                        "order_direction": "做多",
                        "entry_price": 40.0,
                        "stop_loss_price": 39.0,
                        "take_profit_price": 42.0,
                        "trade_confidence": 80,
                        "estimated_win_rate": 60,
                        "reasoning": "ok",
                    },
                },
                strategy_files_used=[],
                experience_loaded=[],
                exception=None,
                usage_total={"prompt_tokens": 100, "cached_prompt_tokens": 0, "completion_tokens": 20},
            )
            self._pw.save_full(rec)
            on_event(OrchestratorEvent.RecordSaved)
            return rec

    class _MinimalFakeScanner:
        # Deliberately omits kronos_summary_text and **kwargs
        def scan_one(self, frame: KlineFrame, *, cancel_token: CancelToken | None = None) -> FastScanResult:
            _ = cancel_token
            return FastScanResult(
                symbol=frame.symbol,
                timeframe=frame.timeframe,
                last_bar_ts_ms=int(frame.bars[0].ts_open),
                cycle_position="normal_channel",
                direction="bullish",
                action="deep_dive",
                score=85,
                setup_type="H2",
                order_direction="做多",
                entry_hint=40.0,
                stop_hint=39.0,
                tp1_hint=42.0,
                summary="ok",
            )

    app, _ = _build_test_app(
        tmp_path,
        bars=bars,
        backend=backend,
        orchestrator_factory=lambda *, pending_writer, **_kw: _MinimalFakeOrch(pending_writer),
        fast_scanner_factory=lambda **_kw: _MinimalFakeScanner(),
    )

    with TestClient(app) as client:
        r1 = client.post(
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
        assert r1.status_code == 200
        d1 = _wait_analysis_terminal(client, r1.json()["job_id"])
        assert d1["status"] == "completed"
        assert d1["kronos_alignment"]["status"] == "aligned"

        r2 = client.post(
            "/api/analysis/runs",
            json={
                "source": "ashare",
                "symbol": "300725",
                "timeframe": "1d",
                "bars": 40,
                "mode": "fast",
                "include_kronos": True,
            },
        )
        assert r2.status_code == 200
        d2 = _wait_analysis_terminal(client, r2.json()["job_id"])
        assert d2["status"] == "completed"
        assert d2["kronos_alignment"]["status"] == "aligned"


def test_default_analysis_route_wires_kronos_service_and_settings_from_app_state(
    tmp_path: Path,
) -> None:
    bars = _make_bars_newest_first(60)
    settings_path = tmp_path / "settings.json"
    cfg = Settings(
        provider=AIProviderSettings(api_key="sk-route-test"),
        kronos=KronosSettings(lookback=40, pred_len=10, sample_count=4, inject_into_analysis=True),
    )
    save_settings(cfg, settings_path)

    entered_predict = threading.Event()

    def _blocking_predict(_req: KronosBackendPredictRequest, tok: CancelToken | None) -> np.ndarray:
        entered_predict.set()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if tok is not None and tok.is_set():
                raise KronosCancelledError("cancelled")
            time.sleep(0.01)
        raise AssertionError("expected cancel")

    market_svc = MarketService(
        source_factory=lambda _k: _FakeDataSource(bars),
        universe_loader=lambda: (["300725"], {"300725": "药石科技"}),
    )
    backend = _FakeKronosBackend(available=True, predict_hook=_blocking_predict)
    app = create_app(
        auth_config=resolve_auth_config(host="127.0.0.1", password="secret-password"),
        market_service=market_svc,
        settings_service=SettingsService(settings_path=settings_path),
        kronos_service=KronosService(backend=backend),
        records_dir=tmp_path / "records",
    )

    with TestClient(app) as client:
        # Unauthenticated request is gated by AdaptiveAuthMiddleware
        unauth = client.post(
            "/api/analysis/runs",
            json={"source": "ashare", "symbol": "300725", "timeframe": "1d", "include_kronos": True},
        )
        assert unauth.status_code == 401
        assert unauth.json()["error"]["code"] == "unauthorized"

        # Log in and verify default route lazily wires settings_service & kronos_service from app.state
        login = client.post("/api/auth/login", json={"password": "secret-password"})
        assert login.status_code == 200

        created = client.post(
            "/api/analysis/runs",
            json={"source": "ashare", "symbol": "300725", "timeframe": "1d", "bars": 40},
        )
        assert created.status_code == 200
        body = created.json()
        assert body["include_kronos"] is True

        # Proves the route-created AnalysisService actually invoked app.state.kronos_service
        assert entered_predict.wait(timeout=3.0)
        assert client.post(f"/api/analysis/runs/{body['job_id']}/cancel").status_code == 200
        done = _wait_analysis_terminal(client, body["job_id"])
        assert done["status"] == "cancelled"
        assert len(backend.predict_calls) == 1

