"""Seam-level behavioral tests for Kronos soft-reference injection, Stage 1 purity,
Stage Adjudicator invariance, single-stage fast scan, and PA-vs-Kronos alignment (#63).
"""
from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import tiktoken

from pa_agent.ai.adjudicator import StageAdjudicator
from pa_agent.ai.prompt_assembler import PromptAssembler
from pa_agent.ai.provider import AIReply, AIUsage
from pa_agent.ai.router import route_strategy_files
from pa_agent.config.settings import AIProviderSettings, Settings, ValidationSettings
from pa_agent.data.base import IndicatorBundle, KlineBar, KlineFrame
from pa_agent.kronos import (
    KronosForecastResult,
    KronosPredictedBar,
    KronosQuantilePoint,
    KronosSummaryMetrics,
    format_kronos_prompt_summary,
)
from pa_agent.orchestrator import TwoStageOrchestrator
from pa_agent.records.experience_reader import ExperienceReader
from pa_agent.records.pending_writer import PendingWriter
from pa_agent.records.schema import AnalysisRecord, RecordMeta
from pa_agent.scanner import (
    FAST_SCAN_SYSTEM_PROMPT,
    FastScanConfig,
    FastScanResult,
    SingleStageScanner,
    build_fast_scan_messages,
)
from pa_agent.util.threading import CancelToken, OrchestratorEvent
from pa_agent.web.presenters import project_analysis_record, project_fast_scan_result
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


def _make_prompt_assembler(tmp_path: Path) -> PromptAssembler:
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    for fname in _PROMPT_FILES:
        (prompt_dir / fname).write_text(f"[PROMPT:{fname}]", encoding="utf-8")
    return PromptAssembler(prompt_dir=prompt_dir)


def _make_bull_frame(
    symbol: str = "300725",
    timeframe: str = "1d",
    count: int = 30,
    *,
    start_day_offset: int = 0,
) -> KlineFrame:
    start = datetime(2026, 1, 5, 0, 0, tzinfo=_CN_TZ) + timedelta(days=start_day_offset)
    asc: list[KlineBar] = []
    price = 30.0
    for idx in range(count):
        ts_ms = float(int((start + timedelta(days=idx)).timestamp() * 1000))
        o = round(price, 2)
        c = round(price + 0.30, 2)
        h = round(c + 0.18, 2)
        lo = round(o - 0.12, 2)
        price = c
        asc.append(
            KlineBar(
                seq=count - idx,
                ts_open=ts_ms,
                open=o,
                high=h,
                low=lo,
                close=c,
                volume=120_000.0 + idx * 1000.0,
                amount=round(c * (120_000.0 + idx * 1000.0), 2),
                pct_chg=1.0,
                closed=True,
            )
        )
    newest_first = tuple(reversed(asc))
    ema = tuple(round(b.close - 0.6, 3) for b in newest_first)
    atr = tuple(0.55 for _ in newest_first)
    return KlineFrame(
        symbol=symbol,
        timeframe=timeframe,
        bars=newest_first,
        indicators=IndicatorBundle(ema20=ema, atr14=atr),
        snapshot_ts_local_ms=int(newest_first[0].ts_open) + 86_400_000,
    )


def _make_sample_forecast(
    *,
    bias: str = "bullish",
    pred_len: int = 20,
    last_close: float = 38.7,
) -> KronosForecastResult:
    sign = 1.0 if bias == "bullish" else (-1.0 if bias == "bearish" else 0.0)
    term_close = round(last_close * (1.0 + 0.05 * sign), 2)
    p10_close = round(last_close * (0.95 + 0.02 * sign), 2)
    p90_close = round(last_close * (1.06 + 0.04 * sign), 2)
    return KronosForecastResult(
        source="ashare",
        symbol="300725",
        exchange="",
        timeframe="1d",
        model_size="small",
        device="cpu",
        lookback_requested=400,
        lookback_used=30,
        pred_len=pred_len,
        sample_count=10,
        temperature=1.0,
        top_p=0.9,
        latency_ms=85,
        generated_at_ms=1_772_500_000_000,
        k1_ts_open_ms=1_772_400_000_000,
        last_close=last_close,
        predicted_bars=[
            KronosPredictedBar(
                step=1,
                time=1_772_486_400,
                ts_open_ms=1_772_486_400_000,
                open=last_close,
                high=round(last_close * 1.015, 2),
                low=round(last_close * 0.992, 2),
                close=round(last_close * (1.0 + 0.006 * sign), 2),
                volume=100_000.0,
            )
        ],
        quantiles=[
            KronosQuantilePoint(
                step=pred_len,
                time=1_774_128_000,
                ts_open_ms=1_774_128_000_000,
                p10=p10_close,
                p50=term_close,
                p90=p90_close,
            )
        ],
        summary=KronosSummaryMetrics(
            bullish_probability_pct=72.0 if bias == "bullish" else (25.0 if bias == "bearish" else 50.0),
            expected_return_pct=round(5.0 * sign, 2),
            mean_return_pct=round(4.6 * sign, 2),
            p10_return_pct=round((p10_close - last_close) / last_close * 100.0, 2),
            p90_return_pct=round((p90_close - last_close) / last_close * 100.0, 2),
            predicted_high_p90=round(p90_close * 1.01, 2),
            predicted_low_p10=round(p10_close * 0.99, 2),
            next_bar_bullish_pct=60.0 if bias == "bullish" else 30.0,
            next_bar_bearish_pct=30.0 if bias == "bullish" else 60.0,
            next_bar_neutral_pct=10.0,
            dispersion_pct=11.4,
            bias=bias,  # type: ignore[arg-type]
        ),
    )


def test_soft_reference_formatter_includes_metrics_and_hard_pa_guardrails() -> None:
    forecast = _make_sample_forecast(bias="bullish", pred_len=20, last_close=38.7)
    summary = format_kronos_prompt_summary(forecast)

    # Quantitative metrics coverage
    assert "未来20根" in summary
    assert "72.0%" in summary
    assert "+5.00%" in summary
    assert "P10-P90" in summary
    assert "T+1" in summary
    assert "离散度 11.40%" in summary

    # Explicit soft-reference guardrails
    assert "胜率" in summary
    assert "止盈目标" in summary
    assert "风险评估" in summary
    assert "观察要点" in summary
    assert "Stage 1 (Market Diagnosis)" in summary
    assert "信号K" in summary
    assert "Stage Adjudicator" in summary
    assert "Retry Cheat" in summary

    # Compactness check (~100-token target budget)
    enc = tiktoken.get_encoding("cl100k_base")
    assert len(summary) <= 450
    assert len(enc.encode(summary)) <= 280


def test_prompt_assembler_injects_kronos_only_into_stage2_preserving_kv_prefix(
    tmp_path: Path,
) -> None:
    assembler = _make_prompt_assembler(tmp_path)
    frame = _make_bull_frame()
    kronos_text = format_kronos_prompt_summary(_make_sample_forecast())
    stage1_json = {
        "cycle_position": "normal_channel",
        "direction": "bullish",
        "diagnosis_confidence": 80,
        "gate_result": "proceed",
        "gate_trace": [{"node_id": "1.1", "answer": "是", "bar_range": "K30-K1", "reason": "ok"}],
    }
    provider_cfg = AIProviderSettings(
        base_url="https://api.deepseek.com",
        api_key="sk-test",
        model="deepseek-chat",
    )

    # Stage 1 full & incremental prompts remain untouched and never include Kronos text
    s1_messages = assembler.build_stage1(frame)
    assert "Kronos" not in s1_messages[0]["content"]
    assert "Kronos" not in s1_messages[1]["content"]

    prev_record = AnalysisRecord(
        meta=RecordMeta(
            timestamp_local_iso="2026-02-01T15:00:00+08:00",
            timestamp_local_ms=int(frame.bars[1].ts_open),
            symbol=frame.symbol,
            timeframe=frame.timeframe,
            bar_count=len(frame.bars) - 1,
            ai_provider={"model": "deepseek-chat"},
            decision_stance="balanced",
        ),
        kline_data=[],
        htf_text="",
        stage1_messages=s1_messages,
        stage1_response={"content": "{}"},
        stage1_diagnosis=stage1_json,
        stage2_messages=[],
        stage2_response=None,
        stage2_decision=None,
        strategy_files_used=[],
        experience_loaded=[],
        exception=None,
        usage_total={},
    )
    inc_s1_messages = assembler.build_incremental_stage1(
        frame, prev_record, 1, provider_settings=provider_cfg
    )
    for msg in inc_s1_messages:
        assert "Kronos" not in str(msg.get("content", ""))

    # Stage 2 prefix-chain mode: messages[0..2] stay byte-identical (KV prefix cache preserved)
    s2_chain_pure = assembler.build_stage2_continuation(
        frame=frame,
        stage1_messages=s1_messages,
        stage1_reply_content='{"cycle_position":"normal_channel"}',
        stage1_json=stage1_json,
        strategy_files=["上涨通道分析识别.txt"],
        experience_entries=[],
        decision_stance="balanced",
        provider_settings=provider_cfg,
        use_prefix_chain=True,
    )
    s2_chain_kronos = assembler.build_stage2_continuation(
        frame=frame,
        stage1_messages=s1_messages,
        stage1_reply_content='{"cycle_position":"normal_channel"}',
        stage1_json=stage1_json,
        strategy_files=["上涨通道分析识别.txt"],
        experience_entries=[],
        decision_stance="balanced",
        provider_settings=provider_cfg,
        use_prefix_chain=True,
        kronos_summary_text=kronos_text,
    )
    assert len(s2_chain_pure) == 4
    assert len(s2_chain_kronos) == 4
    assert s2_chain_kronos[:3] == s2_chain_pure[:3]
    assert "Kronos" not in s2_chain_pure[3]["content"]
    assert kronos_text in s2_chain_kronos[3]["content"]

    # Passing kronos_summary_text=None is byte-identical to omitting it
    s2_chain_none = assembler.build_stage2_continuation(
        frame=frame,
        stage1_messages=s1_messages,
        stage1_reply_content='{"cycle_position":"normal_channel"}',
        stage1_json=stage1_json,
        strategy_files=["上涨通道分析识别.txt"],
        experience_entries=[],
        decision_stance="balanced",
        provider_settings=provider_cfg,
        use_prefix_chain=True,
        kronos_summary_text=None,
    )
    assert s2_chain_none == s2_chain_pure

    # Standalone Stage 2 (both build_stage2 and non-prefix-chain continuation) injects into user prompt only
    s2_standalone_pure = assembler.build_stage2(
        frame, stage1_json, ["上涨通道分析识别.txt"], [], decision_stance="balanced"
    )
    s2_standalone_kronos = assembler.build_stage2(
        frame,
        stage1_json,
        ["上涨通道分析识别.txt"],
        [],
        decision_stance="balanced",
        kronos_summary_text=kronos_text,
    )
    assert s2_standalone_kronos[0] == s2_standalone_pure[0]
    assert "Kronos" not in s2_standalone_pure[1]["content"]
    assert kronos_text in s2_standalone_kronos[1]["content"]


class _RecordingFakeLLMClient:
    """Fake LLMClient recording exact message payloads sent by TwoStageOrchestrator."""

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
        assert self._responses, "Fake LLMClient ran out of scripted responses"
        content = self._responses.pop(0)
        if on_reasoning_token:
            on_reasoning_token("思考中")
        if on_content_token:
            on_content_token(content)
        return AIReply(
            content=content,
            reasoning_content="思考中",
            usage=AIUsage(prompt_tokens=1000, cached_prompt_tokens=600, completion_tokens=200),
            raw={"content": content},
            request_id="req-fake",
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


def _valid_stage1_payload(max_seq: int = 30, **overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "cycle_position": "normal_channel",
        "direction": "bullish",
        "diagnosis_confidence": 78,
        "market_phase": "stable",
        "detected_patterns": [],
        "key_signals": ["HH+HL 结构延续"],
        "htf_context": "日线多头趋势",
        "entry_setup": "回踩 EMA20 寻找 H2 做多",
        "strategy_files_needed": ["上涨通道分析识别.txt"],
        "bar_by_bar_summary": make_bar_by_bar_summary(5),
        "gate_trace": make_mandatory_gate_trace_proceed(max_seq=max_seq),
        "gate_result": "proceed",
    }
    payload.update(overrides)
    return payload


def _valid_stage2_no_order_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "decision": {
            "order_type": "不下单",
            "order_direction": None,
            "entry_price": None,
            "take_profit_price": None,
            "take_profit_price_2": None,
            "stop_loss_price": None,
            "reasoning": "等待回踩信号棒确认。",
            "diagnosis_confidence": 78,
            "diagnosis_confidence_reasoning": "延续阶段一结论",
            "trade_confidence": 0,
            "trade_confidence_reasoning": "暂无入场计划",
            "estimated_win_rate": None,
            "estimated_win_rate_reasoning": None,
            "key_factors": ["上涨通道"],
            "watch_points": ["关注 K1 后回踩反应"],
            "risk_assessment": "保持观望",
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
        "terminal": {
            "node_id": "9.0",
            "outcome": "wait",
            "label": "等待有效信号棒",
        },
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
    payload.update(overrides)
    return payload


def _build_real_orchestrator(
    tmp_path: Path,
    client: _RecordingFakeLLMClient,
    *,
    validation_settings: ValidationSettings | None = None,
    decision_stance: str = "balanced",
) -> TwoStageOrchestrator:
    settings = Settings()
    settings.general.decision_stance = decision_stance  # type: ignore[assignment]
    settings.provider = AIProviderSettings(
        base_url="https://api.deepseek.com",
        api_key="sk-test",
        model="deepseek-chat",
        thinking=False,
    )
    if validation_settings is not None:
        settings.validation = validation_settings
    assembler = _make_prompt_assembler(tmp_path)
    pending_dir = tmp_path / "pending"
    exp_dir = tmp_path / "experience"
    pending_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)
    return TwoStageOrchestrator(
        client=client,  # type: ignore[arg-type]
        assembler=assembler,
        router=route_strategy_files,
        adjudicator=StageAdjudicator(settings.validation),
        pending_writer=PendingWriter(pending_dir=pending_dir, event_bus=None, api_key="sk-test"),
        exp_reader=ExperienceReader(exp_dir),
        settings=settings,
    )


def test_two_stage_orchestrator_stage1_byte_identical_and_stage2_receives_kronos(
    tmp_path: Path,
) -> None:
    frame = _make_bull_frame(count=30)
    kronos_text = format_kronos_prompt_summary(_make_sample_forecast(bias="bullish"))
    s1_raw = json.dumps(_valid_stage1_payload(max_seq=30), ensure_ascii=False)
    s2_raw = json.dumps(_valid_stage2_no_order_payload(), ensure_ascii=False)

    # Full run: pure PA vs Kronos-injected
    client_pure = _RecordingFakeLLMClient([s1_raw, s2_raw])
    orch_pure = _build_real_orchestrator(tmp_path / "pure", client_pure)
    rec_pure = orch_pure.submit(frame, CancelToken(), lambda _e: None)
    assert rec_pure.exception is None

    client_kronos = _RecordingFakeLLMClient([s1_raw, s2_raw])
    orch_kronos = _build_real_orchestrator(tmp_path / "kronos", client_kronos)
    rec_kronos = orch_kronos.submit(
        frame,
        CancelToken(),
        lambda _e: None,
        kronos_summary_text=kronos_text,
    )
    assert rec_kronos.exception is None

    # Stage 1 prompts MUST be byte-for-byte identical
    assert client_pure.calls[0] == client_kronos.calls[0]
    for msg in client_kronos.calls[0]:
        assert "Kronos" not in str(msg.get("content", ""))

    # Stage 2 prefix messages[0..2] MUST stay byte-identical (KV cache preserved),
    # while Stage 2 user turn receives Kronos soft-reference text ONLY when enabled
    assert client_kronos.calls[1][:3] == client_pure.calls[1][:3]
    assert "Kronos" not in client_pure.calls[1][3]["content"]
    assert kronos_text in client_kronos.calls[1][3]["content"]

    # Incremental Stage 1 run MUST also remain byte-for-byte identical with/without Kronos
    frame_next = _make_bull_frame(count=30, start_day_offset=1)
    client_inc_pure = _RecordingFakeLLMClient([s1_raw, s2_raw])
    orch_inc_pure = _build_real_orchestrator(tmp_path / "inc_pure", client_inc_pure)
    orch_inc_pure.submit(
        frame_next,
        CancelToken(),
        lambda _e: None,
        previous_record=rec_pure,
        incremental_new_bar_count=1,
    )

    client_inc_kronos = _RecordingFakeLLMClient([s1_raw, s2_raw])
    orch_inc_kronos = _build_real_orchestrator(tmp_path / "inc_kronos", client_inc_kronos)
    orch_inc_kronos.submit(
        frame_next,
        CancelToken(),
        lambda _e: None,
        previous_record=rec_pure,
        incremental_new_bar_count=1,
        kronos_summary_text=kronos_text,
    )
    assert client_inc_pure.calls[0] == client_inc_kronos.calls[0]
    for msg in client_inc_kronos.calls[0]:
        assert "Kronos" not in str(msg.get("content", ""))
    assert kronos_text in client_inc_kronos.calls[1][-1]["content"]


def test_two_stage_orchestrator_adjudicator_and_retry_cheat_invariant_with_kronos(
    tmp_path: Path,
) -> None:
    frame = _make_bull_frame(count=30)
    bearish_kronos_text = format_kronos_prompt_summary(_make_sample_forecast(bias="bearish"))
    k1_high = frame.bars[0].high

    # 1. Stage 2 counter-trend order chasing bearish Kronos against bullish Stage 1 is REJECTED
    s1_bull = _valid_stage1_payload(max_seq=30, direction="bullish")
    s2_bad_short = _valid_stage2_no_order_payload()
    entry_short = round(k1_high + 0.5, 2)
    s2_bad_short["decision"].update(
        {
            "order_type": "限价单",
            "order_direction": "做空",
            "entry_price": entry_short,
            "stop_loss_price": round(entry_short + 1.0, 2),
            "take_profit_price": round(entry_short - 2.0, 2),
            "take_profit_price_2": round(entry_short - 3.0, 2),
            "trade_confidence": 72,
            "trade_confidence_reasoning": "强行跟随 Kronos 偏空做空",
            "estimated_win_rate": 60,
            "estimated_win_rate_reasoning": "统计偏空",
            "invalidation_condition": "突破止损位",
        }
    )
    s2_bad_short["bar_analysis"] = {
        "signal_bar": {"bar": "K2", "quality": "strong", "pattern": "l2", "comment": "K2"},
        "entry_bar": {
            "bar": None,
            "strength": "not_triggered",
            "follow_through": "pending",
            "still_valid": True,
            "freshness": "pending",
        },
    }
    s2_bad_short["decision_trace"] = [
        {
            "node_id": "2.3",
            "question": "方向是否清晰?",
            "answer": "是",
            "branch": "bullish",
            "reason": "阶段一为多头",
            "bar_range": "K5-K1",
        },
        {
            "node_id": "9.0",
            "question": "信号棒?",
            "answer": "是",
            "reason": "K2",
            "bar_range": "K2",
        },
        {
            "node_id": "10.1",
            "question": "止损位是否设在结构位外?",
            "answer": "是",
            "reason": "止损设在结构上方",
            "bar_range": "K2-K1",
        },
        {
            "node_id": "10.2",
            "question": "止盈目标是否合理?",
            "answer": "是",
            "reason": "满足 2R",
            "bar_range": "K5-K1",
        },
        {
            "node_id": "10.3",
            "question": "交易者方程?",
            "answer": "是",
            "reason": "RR=2.0",
            "bar_range": "K2-K1",
        },
    ]
    s2_bad_short["terminal"] = {"node_id": "10.3", "outcome": "trade", "label": "限价做空"}

    events: list[OrchestratorEvent] = []
    client_contra = _RecordingFakeLLMClient(
        [json.dumps(s1_bull, ensure_ascii=False), json.dumps(s2_bad_short, ensure_ascii=False)]
    )
    orch_contra = _build_real_orchestrator(
        tmp_path / "contra",
        client_contra,
        validation_settings=ValidationSettings(stage2_coherence_checks=True),
        decision_stance="aggressive",
    )
    rec_contra = orch_contra.submit(
        frame,
        CancelToken(),
        events.append,
        kronos_summary_text=bearish_kronos_text,
    )
    assert OrchestratorEvent.Stage2Failed in events
    assert rec_contra.exception is not None
    assert any(
        d.get("kind") == "stage2_coherence" and d.get("field_path") == "decision.order_direction"
        for d in (rec_contra.exception.get("diagnostics") or [])
    )
    assert bearish_kronos_text in client_contra.calls[1][-1]["content"]

    # 2. Default ValidationSettings still rejects invalid Stage 2 trade_metrics (breakout without basis)
    s2_bad_metrics = copy.deepcopy(s2_bad_short)
    s2_bad_metrics["decision"].update(
        {
            "order_type": "突破单",
            "order_direction": "做多",
            "entry_price": round(k1_high + 1.5, 2),
            "stop_loss_price": round(k1_high - 0.5, 2),
            "take_profit_price": round(k1_high + 5.5, 2),
            "take_profit_price_2": round(k1_high + 7.5, 2),
            "entry_basis_bar": None,
            "entry_basis_extreme": None,
            "entry_rule": None,
        }
    )
    s2_bad_metrics["bar_analysis"]["entry_bar"] = {
        "bar": "K1",
        "strength": "strong",
        "freshness": "fresh",
        "follow_through": True,
        "comment": "K1 突破确认",
    }
    metrics_events: list[OrchestratorEvent] = []
    client_metrics = _RecordingFakeLLMClient(
        [json.dumps(s1_bull, ensure_ascii=False), json.dumps(s2_bad_metrics, ensure_ascii=False)]
    )
    orch_metrics = _build_real_orchestrator(
        tmp_path / "metrics",
        client_metrics,
        decision_stance="aggressive",
    )
    rec_metrics = orch_metrics.submit(
        frame,
        CancelToken(),
        metrics_events.append,
        kronos_summary_text=bearish_kronos_text,
    )
    assert OrchestratorEvent.Stage2Failed in metrics_events
    assert rec_metrics.exception is not None
    assert any(
        d.get("kind") == "trade_metrics" for d in (rec_metrics.exception.get("diagnostics") or [])
    )

    # 3. Retry Cheat during Stage 1 retry stays strictly enforced even when kronos_summary_text is supplied
    s1_missing_htf = _valid_stage1_payload(max_seq=30, cycle_position="normal_channel")
    del s1_missing_htf["htf_context"]
    s1_cheat = _valid_stage1_payload(max_seq=30, cycle_position="trading_range")

    cheat_events: list[OrchestratorEvent] = []
    client_cheat = _RecordingFakeLLMClient(
        [
            json.dumps(s1_missing_htf, ensure_ascii=False),
            json.dumps(s1_cheat, ensure_ascii=False),
        ]
    )
    orch_cheat = _build_real_orchestrator(
        tmp_path / "cheat",
        client_cheat,
        validation_settings=ValidationSettings(retry_enabled=True, retry_max=2),
    )
    rec_cheat = orch_cheat.submit(
        frame,
        CancelToken(),
        cheat_events.append,
        kronos_summary_text=bearish_kronos_text,
    )
    assert OrchestratorEvent.Stage1Failed in cheat_events
    assert rec_cheat.exception is not None
    assert rec_cheat.exception.get("cheat_detected") is True
    assert len(client_cheat.calls) == 2  # Stage 1 attempt 0 + attempt 1; Stage 2 never called


def test_fast_scan_injects_kronos_into_user_prompt_only_and_preserves_hard_invariants() -> None:
    frame = _make_bull_frame(count=30)
    kronos_text = format_kronos_prompt_summary(_make_sample_forecast(bias="bearish"))
    cfg = FastScanConfig(long_only=True, decision_stance="balanced", max_bars=30)

    msgs_pure = build_fast_scan_messages(frame, config=cfg)
    msgs_none = build_fast_scan_messages(frame, config=cfg, kronos_summary_text=None)
    msgs_kronos = build_fast_scan_messages(frame, config=cfg, kronos_summary_text=kronos_text)

    # Static system prompt remains byte-for-byte identical for KV cache reuse
    assert msgs_none == msgs_pure
    assert msgs_kronos[0] == msgs_pure[0]
    assert msgs_kronos[0]["content"] == FAST_SCAN_SYSTEM_PROMPT
    assert "Kronos" not in msgs_kronos[0]["content"]
    assert "Kronos" not in msgs_pure[1]["content"]

    # Kronos soft reference appears in user prompt before the JSON tail instruction
    user_kronos = msgs_kronos[1]["content"]
    assert kronos_text in user_kronos
    assert user_kronos.index(kronos_text) < user_kronos.index("请立即输出单个裸 JSON 对象。")

    # SingleStageScanner passes kronos_summary_text through and preserves hard long_only safety
    bad_short_reply = json.dumps(
        {
            "cycle_position": "normal_channel",
            "direction": "bearish",
            "action": "deep_dive",
            "score": 82,
            "setup_type": "L2",
            "order_direction": "做空",
            "entry_price": 38.5,
            "entry_hint": 38.5,
            "stop_hint": 39.5,
            "tp1_hint": 36.5,
            "key_signals": ["跟随 Kronos 偏空"],
            "summary": "尝试做空",
        },
        ensure_ascii=False,
    )
    fake_client = _RecordingFakeLLMClient([bad_short_reply])
    scanner = SingleStageScanner(fake_client, cfg)
    res = scanner.scan_one(frame, kronos_summary_text=kronos_text)

    assert len(fake_client.calls) == 1
    assert fake_client.calls[0][0]["content"] == FAST_SCAN_SYSTEM_PROMPT
    assert kronos_text in fake_client.calls[0][1]["content"]
    # long_only hard invariant still suppresses counter-rule short orders
    assert res.action == "skip"
    assert res.order_direction is None
    assert res.entry_hint is None


def _make_record_for_alignment(
    frame: KlineFrame,
    *,
    order_type: str = "限价单",
    order_direction: str | None = "做多",
    trade_confidence: int = 75,
) -> AnalysisRecord:
    entry = 38.0 if order_type != "不下单" else None
    sl = (37.0 if order_direction == "做多" else 39.0) if order_type != "不下单" else None
    tp1 = (40.0 if order_direction == "做多" else 36.0) if order_type != "不下单" else None
    return AnalysisRecord(
        meta=RecordMeta(
            timestamp_local_iso="2026-03-10T15:00:00+08:00",
            timestamp_local_ms=1_773_126_000_000,
            symbol=frame.symbol,
            timeframe=frame.timeframe,
            bar_count=len(frame.bars),
            ai_provider={"model": "deepseek-chat"},
            decision_stance="balanced",
        ),
        kline_data=[],
        htf_text="",
        stage1_messages=[],
        stage1_response={},
        stage1_diagnosis={
            "cycle_position": "normal_channel",
            "direction": "bullish" if order_direction != "做空" else "bearish",
            "diagnosis_confidence": 80,
            "gate_result": "proceed",
        },
        stage2_messages=[],
        stage2_response={},
        stage2_decision={
            "diagnosis_summary": {
                "cycle_position": "normal_channel",
                "direction": "bullish" if order_direction != "做空" else "bearish",
            },
            "decision": {
                "order_type": order_type,
                "order_direction": order_direction,
                "entry_price": entry,
                "stop_loss_price": sl,
                "take_profit_price": tp1,
                "take_profit_price_2": None,
                "diagnosis_confidence": 80,
                "trade_confidence": trade_confidence,
                "estimated_win_rate": 60 if order_type != "不下单" else None,
                "reasoning": "结构清晰。",
            },
        },
        strategy_files_used=[],
        experience_loaded=[],
        exception=None,
        usage_total={"prompt_tokens": 1000, "cached_prompt_tokens": 500, "completion_tokens": 200},
    )


def test_presenter_computes_deterministic_alignment_and_attaches_forecast_for_two_stage_and_fast() -> (
    None
):
    frame = _make_bull_frame(count=30)
    bull_fc = _make_sample_forecast(bias="bullish")
    bear_fc = _make_sample_forecast(bias="bearish")
    neutral_fc = _make_sample_forecast(bias="neutral")

    long_rec = _make_record_for_alignment(frame, order_type="限价单", order_direction="做多")
    short_rec = _make_record_for_alignment(frame, order_type="限价单", order_direction="做空")
    wait_rec = _make_record_for_alignment(frame, order_type="不下单", order_direction=None)

    # 1. Pure PA without Kronos forecast -> both fields None
    pure = project_analysis_record(long_rec, settings=Settings(), frame=frame)
    assert pure["kronos_forecast"] is None
    assert pure["kronos_alignment"] is None

    # 2. Long + Bullish Kronos -> aligned
    aligned_long = project_analysis_record(
        long_rec, settings=Settings(), frame=frame, kronos_forecast=bull_fc
    )
    assert json.dumps(aligned_long, ensure_ascii=False, allow_nan=False)
    assert aligned_long["kronos_forecast"]["summary"]["bias"] == "bullish"
    assert aligned_long["kronos_alignment"]["status"] == "aligned"
    assert aligned_long["kronos_alignment"]["pa_direction"] == "bullish"
    assert aligned_long["kronos_alignment"]["kronos_bias"] == "bullish"
    assert aligned_long["kronos_alignment"]["label"] == "PA 与 Kronos 共振"

    # 3. Long + Bearish Kronos (passed as dict) -> divergent
    divergent_long = project_analysis_record(
        long_rec,
        settings=Settings(),
        frame=frame,
        kronos_forecast=bear_fc.model_dump(mode="json"),
    )
    assert divergent_long["kronos_alignment"]["status"] == "divergent"
    assert divergent_long["kronos_alignment"]["label"] == "PA 与 Kronos 分歧"

    # 4. Short + Bearish Kronos (long_only=False) -> aligned
    aligned_short = project_analysis_record(
        short_rec, settings=Settings(), frame=frame, long_only=False, kronos_forecast=bear_fc
    )
    assert aligned_short["kronos_alignment"]["status"] == "aligned"
    assert aligned_short["kronos_alignment"]["pa_direction"] == "bearish"

    # 5. Short suppressed by long_only=True -> neutral
    suppressed_long_only = project_analysis_record(
        short_rec, settings=Settings(), frame=frame, long_only=True, kronos_forecast=bear_fc
    )
    assert suppressed_long_only["decision"]["long_only_suppressed"] is True
    assert suppressed_long_only["kronos_alignment"]["status"] == "neutral"
    assert suppressed_long_only["kronos_alignment"]["pa_direction"] == "neutral"

    # 6. Long suppressed by confidence_threshold -> neutral
    strict_settings = Settings()
    strict_settings.general.decision_confidence_threshold = 90
    suppressed_conf = project_analysis_record(
        long_rec, settings=strict_settings, frame=frame, kronos_forecast=bull_fc
    )
    assert suppressed_conf["decision"]["confidence_suppressed"] is True
    assert suppressed_conf["kronos_alignment"]["status"] == "neutral"

    # 7. No-order or neutral Kronos -> neutral
    assert (
        project_analysis_record(wait_rec, settings=Settings(), frame=frame, kronos_forecast=bull_fc)[
            "kronos_alignment"
        ]["status"]
        == "neutral"
    )
    assert (
        project_analysis_record(
            long_rec, settings=Settings(), frame=frame, kronos_forecast=neutral_fc
        )["kronos_alignment"]["status"]
        == "neutral"
    )

    # 8. Single-stage fast scan projection
    fast_long = FastScanResult(
        symbol="300725",
        timeframe="1d",
        last_bar_ts_ms=int(frame.bars[0].ts_open),
        cycle_position="normal_channel",
        direction="bullish",
        action="deep_dive",
        score=82,
        setup_type="H2",
        order_direction="做多",
        entry_hint=38.0,
        stop_hint=37.0,
        tp1_hint=40.0,
        summary="顺势回踩",
    )
    fast_watch = FastScanResult(
        symbol="300725",
        timeframe="1d",
        last_bar_ts_ms=int(frame.bars[0].ts_open),
        cycle_position="trading_range",
        direction="neutral",
        action="watch",
        score=52,
        setup_type="none",
        order_direction=None,
        summary="区间观察",
    )

    fast_pure = project_fast_scan_result(fast_long, frame=frame)
    assert fast_pure["kronos_forecast"] is None
    assert fast_pure["kronos_alignment"] is None

    fast_aligned = project_fast_scan_result(fast_long, frame=frame, kronos_forecast=bull_fc)
    assert fast_aligned["kronos_forecast"]["pred_len"] == 20
    assert fast_aligned["kronos_alignment"]["status"] == "aligned"

    fast_divergent = project_fast_scan_result(fast_long, frame=frame, kronos_forecast=bear_fc)
    assert fast_divergent["kronos_alignment"]["status"] == "divergent"

    fast_neutral = project_fast_scan_result(fast_watch, frame=frame, kronos_forecast=bull_fc)
    assert fast_neutral["kronos_alignment"]["status"] == "neutral"



