"""Unit tests for the Qt-free Web analysis presenter adapter."""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from pa_agent.config.settings import Settings
from pa_agent.data.base import IndicatorBundle, KlineBar, KlineFrame
from pa_agent.records.schema import AnalysisRecord, RecordMeta
from pa_agent.scanner.models import FastScanResult
from pa_agent.web.presenters import project_analysis_record, project_fast_scan_result

_CN_TZ = ZoneInfo("Asia/Shanghai")


def _make_frame(symbol: str = "300725", timeframe: str = "1d", count: int = 30) -> KlineFrame:
    start = datetime(2026, 2, 1, 0, 0, tzinfo=_CN_TZ)
    asc_bars: list[KlineBar] = []
    price = 25.0
    for idx in range(count):
        ts_ms = float(int((start + timedelta(days=idx)).timestamp() * 1000))
        o = round(price, 2)
        c = round(price + 0.25, 2)
        h = round(c + 0.15, 2)
        lo = round(o - 0.12, 2)
        price = c
        asc_bars.append(
            KlineBar(
                seq=count - idx,
                ts_open=ts_ms,
                open=o,
                high=h,
                low=lo,
                close=c,
                volume=120_000.0 + idx * 500.0,
                amount=c * (120_000.0 + idx * 500.0),
                pct_chg=1.0,
                closed=True,
            )
        )
    newest_first = tuple(reversed(asc_bars))
    ema = tuple(round(b.close - 0.5, 3) for b in newest_first)
    atr = tuple(0.45 for _ in newest_first)
    return KlineFrame(
        symbol=symbol,
        timeframe=timeframe,
        bars=newest_first,
        indicators=IndicatorBundle(ema20=ema, atr14=atr),
        snapshot_ts_local_ms=int(newest_first[0].ts_open),
    )


def _make_record(
    *,
    frame: KlineFrame | None = None,
    stage1_diagnosis: dict[str, Any] | None = None,
    stage2_decision: dict[str, Any] | None = None,
    decision_stance: str = "balanced",
    exception: dict[str, Any] | None = None,
) -> AnalysisRecord:
    f = frame or _make_frame()
    kline_data = [
        {
            "seq": b.seq,
            "ts_open": b.ts_open,
            "open": b.open,
            "high": b.high,
            "low": b.low,
            "close": b.close,
            "volume": b.volume,
        }
        for b in f.bars
    ]
    default_s1: dict[str, Any] = {
        "cycle_position": "broad_channel",
        "direction": "bullish",
        "market_phase": "stable",
        "diagnosis_confidence": 82,
        "support_levels": ["31.20-31.50", "30.40"],
        "resistance_levels": ["33.60", "34.80-35.20"],
        "key_signals": ["多头高2回踩EMA20", "阳线收于高位"],
        "gate_result": "proceed",
        "gate_trace": [
            {
                "node_id": "1.1",
                "question": "数据是否充分?",
                "answer": "是",
                "bar_range": "K30-K1",
                "reason": "共30根完整已收盘K线",
                "source": "local_rules",
            },
            {
                "node_id": "2.3",
                "question": "当前结构方向?",
                "answer": "是",
                "branch": "bullish",
                "bar_range": "K8-K1",
                "reason": "程序方向投票 +4, 多头占优",
                "source": "local_rules",
            },
        ],
    }
    default_s2: dict[str, Any] = {
        "diagnosis_summary": {
            "cycle_position": "broad_channel",
            "direction": "bullish",
            "market_phase": "stable",
            "key_signals": ["多头高2回踩EMA20"],
        },
        "next_cycle_prediction": {
            "direction": "bullish",
            "probabilities": {"broad_channel": 55, "trading_range": 30, "tight_channel": 15},
            "reasoning": "顺势上行概率更高",
        },
        "decision": {
            "order_type": "限价单",
            "order_direction": "做多",
            "entry_price": 32.00,
            "stop_loss_price": 31.20,
            "take_profit_price": 33.20,
            "take_profit_price_2": 34.40,
            "diagnosis_confidence": 82,
            "diagnosis_confidence_reasoning": "结构清晰, 高点与低点同步抬高",
            "trade_confidence": 76,
            "trade_confidence_reasoning": "K1阳线强收且贴近EMA20支撑",
            "estimated_win_rate": 58,
            "estimated_win_rate_reasoning": "顺势H2入场历史胜率较高",
            "reasoning": "宽幅上涨通道回踩下沿后出现强阳信号棒, 按1.5R设TP1、3R设TP2。",
            "key_factors": ["顺势H2", "贴近EMA20支撑"],
            "watch_points": ["关注33.60前高阻力反应", "若连续十字星需减仓"],
            "risk_assessment": "止损位于前波段低点下方",
            "invalidation_condition": "收盘有效跌破31.20结构低点",
        },
        "decision_trace": [
            {
                "node_id": "9.1",
                "question": "信号棒是否合格?",
                "answer": "是",
                "bar_range": "K1",
                "reason": "阳线实体占比72%, 收于上部",
                "source": "local_rules",
            },
            {
                "node_id": "10.3",
                "question": "交易者方程是否满足?",
                "answer": "是",
                "bar_range": "K1",
                "reason": "胜率58% * 1.5R > 42% * 1R, 正期望通过",
            },
            {
                "node_id": "11.2",
                "question": "是否采用限价单挂入?",
                "answer": "是",
                "bar_range": "K1",
                "reason": "回调限价32.00挂单入场",
            },
        ],
        "terminal": {
            "node_id": "11.2",
            "outcome": "trade",
            "label": "限价单做多",
        },
        "gate_shortcircuited": False,
    }
    return AnalysisRecord(
        meta=RecordMeta(
            timestamp_local_iso="2026-03-02T15:05:00+08:00",
            timestamp_local_ms=1772435100000,
            symbol=f.symbol,
            timeframe=f.timeframe,
            bar_count=len(f.bars),
            ai_provider={"model": "deepseek-flash"},
            decision_stance=decision_stance,
        ),
        kline_data=kline_data,
        htf_text="",
        stage1_messages=[
            {"role": "system", "content": "S1 system"},
            {"role": "user", "content": "S1 user"},
        ],
        stage1_response={
            "reasoning_content": "Stage 1 深度思考...",
            "usage": {"cache_hit_rate_pct": 85.0},
        },
        stage1_diagnosis=default_s1 if stage1_diagnosis is None else stage1_diagnosis,
        stage2_messages=[
            {"role": "system", "content": "S2 system"},
            {"role": "user", "content": "S2 user"},
        ],
        stage2_response={
            "reasoning_content": "Stage 2 决策推导...",
            "usage": {"cache_hit_rate_pct": 72.5},
        },
        stage2_decision=default_s2 if stage2_decision is None else stage2_decision,
        strategy_files_used=["strategy_broad_channel.txt"],
        experience_loaded=[{"filename": "exp_01.json"}],
        exception=exception,
        usage_total={
            "prompt_tokens": 10000,
            "cached_prompt_tokens": 7500,
            "completion_tokens": 1200,
            "total_tokens": 11200,
        },
    )


def test_project_analysis_record_produces_decision_card_overlays_and_usage() -> None:
    frame = _make_frame()
    record = _make_record(frame=frame)
    settings = Settings()

    payload = project_analysis_record(record, settings=settings, frame=frame)

    # Strictly JSON-serializable without NaN/Inf
    serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    assert serialized

    assert payload["mode"] == "two_stage"
    assert payload["record_id"] == record.record_id
    assert payload["symbol"] == "300725"
    assert payload["timeframe"] == "1d"

    decision = payload["decision"]
    assert decision["actionable"] is True
    assert decision["order_type"] == "限价单"
    assert decision["order_direction"] == "做多"
    assert decision["market_cycle"] == "broad_channel"
    assert decision["market_cycle_label"] == "上涨宽通道"
    assert decision["diagnosis_confidence"] == 82
    assert decision["trade_confidence"] == 76
    assert decision["entry_price"] == 32.0
    assert decision["stop_loss_price"] == 31.2
    assert decision["take_profit_price"] == 33.2
    assert decision["take_profit_price_2"] == 34.4
    assert decision["risk_reward_ratio"] == 1.5
    assert decision["risk_reward_text"] == "1.50 : 1"
    assert decision["trader_equation_passed"] is True
    assert decision["estimated_win_rate"] == 58
    assert decision["estimated_win_rate_text"] == "58%"
    assert "宽幅上涨通道" in decision["reasoning"]
    assert decision["watch_points"] == ["关注33.60前高阻力反应", "若连续十字星需减仓"]
    assert decision["invalidation_condition"] == "收盘有效跌破31.20结构低点"

    overlays = payload["chart_overlays"]
    line_by_kind = {line["kind"]: line for line in overlays["price_lines"]}
    assert set(line_by_kind.keys()) == {"entry", "stop_loss", "tp1", "tp2"}
    assert line_by_kind["entry"]["price"] == 32.0
    assert line_by_kind["stop_loss"]["price"] == 31.2
    assert line_by_kind["tp1"]["price"] == 33.2
    assert line_by_kind["tp2"]["price"] == 34.4

    zones = overlays["zones"]
    assert len(zones) == 2
    kinds = {z["kind"] for z in zones}
    assert kinds == {"support", "resistance"}

    # Recent K1-K20 sequence markers sorted ascending by timestamp
    bar_markers = overlays["bar_seq_markers"]
    assert len(bar_markers) == 20
    assert [m["seq"] for m in bar_markers] == list(range(20, 0, -1))
    assert bar_markers[-1]["label"] == "K1"
    assert [m["time"] for m in bar_markers] == sorted(m["time"] for m in bar_markers)

    usage = payload["usage"]
    assert usage["prompt_tokens"] == 10000
    assert usage["cached_prompt_tokens"] == 7500
    assert usage["completion_tokens"] == 1200
    assert usage["total_tokens"] == 11200
    assert usage["cache_hit_rate_pct"] == 75.0
    assert usage["stage1_cache_hit_pct"] == 85.0
    assert usage["stage2_cache_hit_pct"] == 72.5

    assert payload["prompt_files"]["strategy_files_used"] == ["strategy_broad_channel.txt"]
    assert payload["prompt_files"]["experience_count"] == 1
    assert len(payload["stream_stages"]) == 2


def test_project_analysis_record_trace_timeline_highlights_overrides_bar_ranges_and_terminal() -> None:
    frame = _make_frame()
    s1 = {
        "cycle_position": "broad_channel",
        "direction": "bullish",
        "gate_result": "proceed",
        "gate_trace": [
            {
                "node_id": "1.1",
                "answer": "是",
                "bar_range": "K30-K1",
                "reason": "数据充足",
                "source": "local_rules",
            },
            {
                "node_id": "2.3",
                "answer": "是",
                "branch": "bullish",
                "bar_range": "K8-K1",
                "reason": "AI结合近端阳线覆盖程序中性判定",
                "overridden_by_ai": True,
                "program_answer": "中性",
                "program_branch": "neutral",
                "override_reason": "近3根连续强阳线构成突破",
            },
        ],
    }
    s2 = {
        "diagnosis_summary": {"cycle_position": "broad_channel", "direction": "bullish"},
        "decision": {
            "order_type": "不下单",
            "order_direction": None,
            "entry_price": None,
            "stop_loss_price": None,
            "take_profit_price": None,
            "reasoning": "§14禁止规则触发, 程序改判不下单。",
            "trade_confidence": 20,
        },
        "decision_adjustments": [
            {"rule": "section14_hard_gate", "reason": "Stage Adjudicator 改判不下单"}
        ],
        "decision_trace": [
            {
                "node_id": "9.1",
                "answer": "是",
                "bar_range": "K1",
                "reason": "程序核验信号棒",
                "source": "local_rules",
            },
            {
                "node_id": "14",
                "answer": "是",
                "bar_range": "K3-K1",
                "reason": "【程序改判】连续买入高潮后禁止追多",
                "source": "adjudicator_override",
            },
        ],
        "terminal": {"node_id": "14", "outcome": "reject", "label": "触犯§14禁止规则"},
        "gate_shortcircuited": False,
    }
    record = _make_record(frame=frame, stage1_diagnosis=s1, stage2_decision=s2)
    payload = project_analysis_record(record, settings=Settings(), frame=frame)

    trace = payload["trace"]
    assert trace["gate_result"] == "proceed"
    assert trace["gate_shortcircuited"] is False
    assert trace["total_nodes"] == 4
    assert trace["override_count"] == 2
    assert trace["program_count"] == 4
    assert trace["terminal"]["node_id"] == "14"
    assert trace["terminal"]["outcome"] == "reject"
    assert len(trace["decision_adjustments"]) == 1

    by_id = {node["node_id"]: node for node in trace["nodes"]}
    assert by_id["1.1"]["source"] == "program"
    assert by_id["1.1"]["bar_range"] == "K30-K1"
    assert by_id["2.3"]["source"] == "ai_override"
    assert by_id["2.3"]["is_program_override"] is True
    assert by_id["2.3"]["overridden_by_ai"] is True
    assert by_id["2.3"]["program_answer"] == "中性"
    assert by_id["2.3"]["override_reason"] == "近3根连续强阳线构成突破"
    assert by_id["14"]["source"] == "program_override"
    assert by_id["14"]["is_program_override"] is True
    assert by_id["14"]["is_terminal"] is True

    section_nums = [sec["section_num"] for sec in trace["sections"]]
    assert section_nums == [1, 2, 9, 14]
    assert trace["sections"][-1]["has_terminal"] is True
    assert trace["sections"][-1]["override_count"] == 1


def test_project_analysis_record_enforces_long_only_and_preserves_continuity_overlay() -> None:
    frame = _make_frame()

    # 1. long_only=True suppresses actionable short order without mutating AnalysisRecord
    short_s2 = {
        "diagnosis_summary": {"cycle_position": "tight_channel", "direction": "bearish"},
        "decision": {
            "order_type": "突破单",
            "order_direction": "做空",
            "entry_price": 30.0,
            "stop_loss_price": 31.0,
            "take_profit_price": 28.5,
            "trade_confidence": 80,
            "estimated_win_rate": 60,
            "reasoning": "顺势空头突破",
        },
        "decision_trace": [{"node_id": "11.1", "answer": "是", "bar_range": "K1", "reason": "做空"}],
        "terminal": {"node_id": "11.1", "outcome": "trade", "label": "突破单做空"},
    }
    short_record = _make_record(frame=frame, stage2_decision=short_s2)
    projected_short = project_analysis_record(
        short_record, settings=Settings(), frame=frame, long_only=True
    )
    assert projected_short["decision"]["actionable"] is False
    assert projected_short["decision"]["order_type"] == "不下单"
    assert projected_short["decision"]["long_only_suppressed"] is True
    assert projected_short["chart_overlays"]["price_lines"] == []
    # Original record stays untouched
    assert short_record.stage2_decision is not None
    assert short_record.stage2_decision["decision"]["order_type"] == "突破单"

    # 2. Continuity wait preserves previous long plan price lines on chart overlay
    prev_record = _make_record(frame=frame)
    wait_s2 = {
        "diagnosis_summary": {"cycle_position": "broad_channel", "direction": "bullish"},
        "decision": {
            "order_type": "不下单",
            "order_direction": None,
            "entry_price": None,
            "stop_loss_price": None,
            "take_profit_price": None,
            "reasoning": "前序挂单尚未触发, 保持原计划等待。",
            "trade_confidence": 50,
        },
        "decision_trace": [{"node_id": "9.0", "answer": "等待", "bar_range": "K1", "reason": "等待触发"}],
        "terminal": {"node_id": "9.0", "outcome": "wait", "label": "延续等待"},
    }
    wait_record = _make_record(frame=frame, stage2_decision=wait_s2)
    projected_wait = project_analysis_record(
        wait_record,
        settings=Settings(),
        frame=frame,
        previous_record=prev_record,
        long_only=True,
    )
    assert projected_wait["decision"]["actionable"] is False
    assert projected_wait["decision"]["chart_overlay_active"] is True
    kinds = {line["kind"] for line in projected_wait["chart_overlays"]["price_lines"]}
    assert {"entry", "stop_loss", "tp1"}.issubset(kinds)
    assert all(line["continuity"] is True for line in projected_wait["chart_overlays"]["price_lines"])


def test_project_fast_scan_result_maps_deep_dive_overlays_and_masks_error_secrets() -> None:
    frame = _make_frame(symbol="600519", timeframe="1d")
    deep_fast = FastScanResult(
        symbol="600519",
        timeframe="1d",
        last_bar_ts_ms=int(frame.bars[0].ts_open),
        cycle_position="broad_channel",
        direction="bullish",
        action="deep_dive",
        score=81,
        setup_type="H2",
        order_direction="做多",
        entry_hint=32.10,
        stop_hint=31.10,
        tp1_hint=33.60,
        summary="宽幅上涨通道回踩EMA20形成H2多头结构, 建议深度精析。",
        key_signals=("H2回调确认", "贴近EMA20"),
        prompt_tokens=2000,
        cached_prompt_tokens=1500,
        completion_tokens=250,
        cost_cny=0.0015,
    )

    payload = project_fast_scan_result(
        deep_fast,
        frame=frame,
        decision_stance="balanced",
        long_only=True,
        reasoning="快扫推理链",
        raw_content='{"action":"deep_dive"}',
    )
    json.dumps(payload, ensure_ascii=False, allow_nan=False)

    assert payload["mode"] == "fast"
    assert payload["record_id"] is None
    assert payload["decision"]["actionable"] is True
    assert payload["decision"]["fast_action"] == "deep_dive"
    assert payload["decision"]["fast_score"] == 81
    assert payload["decision"]["setup_type"] == "H2"
    assert payload["decision"]["risk_reward_ratio"] == 1.5
    assert payload["usage"]["cache_hit_rate_pct"] == 75.0
    assert payload["usage"]["cost_cny"] == 0.0015
    assert {ln["kind"] for ln in payload["chart_overlays"]["price_lines"]} == {
        "entry",
        "stop_loss",
        "tp1",
    }
    assert len(payload["chart_overlays"]["bar_seq_markers"]) == 20

    # Secret masking in error path
    err_fast = FastScanResult(
        symbol="600519",
        timeframe="1d",
        last_bar_ts_ms=0,
        cycle_position="unknown",
        direction="neutral",
        action="skip",
        score=0,
        error="AuthenticationError: invalid key sk-supersecret1234",
    )
    err_payload = project_fast_scan_result(
        err_fast,
        secrets=("sk-supersecret1234",),
    )
    assert err_payload["decision"]["actionable"] is False
    assert err_payload["exception"] is not None
    assert "sk-supersecret1234" not in err_payload["exception"]["detail"]
    assert "1234" in err_payload["exception"]["detail"]

