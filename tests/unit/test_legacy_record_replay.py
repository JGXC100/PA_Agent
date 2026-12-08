"""Tests that legacy AnalysisRecord files with fallback metadata still load and replay."""
from __future__ import annotations

import json
from pathlib import Path

from pa_agent.demo.record_loader import (
    frame_from_record_klines,
    has_flow_viz_payload,
    is_demo_playable,
    load_analysis_record,
    pick_playable_demo_record,
)
from pa_agent.demo.replayer import DemoReplayer
from pa_agent.records.analysis_history import (
    find_latest_successful_record,
    invalidate_latest_record_cache,
    load_record,
)


def _legacy_record_payload(*, partial_exception: dict | None = None) -> dict:
    payload: dict = {
        "meta": {
            "timestamp_local_iso": "2026-10-12T10:30:00+08:00",
            "timestamp_local_ms": 1_760_236_200_000,
            "symbol": "XAUUSDm",
            "timeframe": "15m",
            "bar_count": 3,
            "decision_stance": "balanced",
            "ai_provider": {
                "model": "deepseek-flash",
                "base_url": "https://token.sensenova.cn/v1",
                "backup_glm_api_key": "****1234",
                "fallbacks": [
                    {
                        "model": "glm-4-flash",
                        "base_url": "https://open.bigmodel.cn/api/paas/v4",
                    }
                ],
            },
        },
        "kline_data": [
            {
                "seq": 1,
                "ts_open": 1_760_235_300,
                "open": 2650.0,
                "high": 2655.0,
                "low": 2648.0,
                "close": 2654.0,
                "volume": 120,
                "closed": True,
            },
            {
                "seq": 2,
                "ts_open": 1_760_234_400,
                "open": 2646.0,
                "high": 2651.0,
                "low": 2645.0,
                "close": 2650.0,
                "volume": 110,
                "closed": True,
            },
            {
                "seq": 3,
                "ts_open": 1_760_233_500,
                "open": 2642.0,
                "high": 2647.0,
                "low": 2641.0,
                "close": 2646.0,
                "volume": 100,
                "closed": True,
            },
        ],
        "htf_text": "1H: 上涨通道",
        "stage1_messages": [
            {"role": "system", "content": "stage1 system"},
            {"role": "user", "content": "stage1 user"},
        ],
        "stage1_response": {
            "status": "finished",
            "content": '{"cycle_position":"正常通道","direction":"bullish","gate_result":"proceed"}',
            "reasoning_content": "思1",
            "fallback_provider": "kilo-free",
            "fallback_model": "nvidia/nemotron-3.5-lightning:free",
            "fallback_base_url": "https://api.kilo.ai/api/gateway",
            "fallback_attempts": [
                {"provider": "primary", "model": "deepseek-flash", "error": "429"},
                {"provider": "kilo-free", "model": "nvidia/nemotron-3.5-lightning:free", "ok": True},
            ],
            "fallback_salvaged": False,
        },
        "stage1_diagnosis": {
            "cycle_position": "正常通道",
            "direction": "bullish",
            "gate_result": "proceed",
            "local_rule_fallback": False,
        },
        "stage2_messages": [
            {"role": "system", "content": "stage2 system"},
            {"role": "user", "content": "stage2 user"},
        ],
        "stage2_response": {
            "status": "finished",
            "content": '{"decision":{"order_type":"限价单","order_direction":"做多"}}',
            "reasoning_content": "思2",
            "fallback_provider": "bigmodel",
            "fallback_model": "glm-4-flash",
            "fallback_base_url": "https://open.bigmodel.cn/api/paas/v4",
            "fallback_attempts": [
                {"provider": "primary", "model": "deepseek-flash", "error": "429"},
                {"provider": "bigmodel", "model": "glm-4-flash", "ok": True},
            ],
            "fallback_salvaged": True,
        },
        "stage2_decision": {
            "decision": {
                "order_type": "限价单",
                "order_direction": "做多",
                "entry_price": 2651.0,
                "stop_loss_price": 2644.0,
                "take_profit_price": 2665.0,
                "trade_confidence": 75,
            },
            "decision_trace": [
                {"node": "3", "question": "趋势方向", "answer": "做多", "result": "proceed"}
            ],
            "terminal": {"outcome": "trade"},
            "lite_mode": True,
        },
        "strategy_files_used": ["上涨通道交易策略.txt"],
        "experience_loaded": [],
        "exception": partial_exception,
        "usage_total": {"prompt_tokens": 1000, "completion_tokens": 200},
    }
    if partial_exception is not None:
        payload["_partial_reason"] = "stage2_fallback_exhausted"
        payload["stage2_decision"] = None
    return payload


def test_legacy_record_with_fallback_metadata_loads_and_replays(
    tmp_path: Path, qtbot
) -> None:
    """A saved record carrying legacy fallback metadata loads, parses bars, and replays."""
    record_path = tmp_path / "2026-10-12_10-30-00_XAUUSDm_15m.json"
    record_path.write_text(
        json.dumps(_legacy_record_payload(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 1. Demo loader seam
    record = load_analysis_record(record_path)
    assert is_demo_playable(record)
    assert has_flow_viz_payload(record)
    assert record.stage1_response["fallback_provider"] == "kilo-free"
    assert record.stage2_response["fallback_salvaged"] is True

    picked = pick_playable_demo_record(directory=tmp_path)
    assert picked is not None
    assert picked[0] == record_path

    # 2. K-line reconstruction seam
    frame = frame_from_record_klines(
        record.kline_data,
        symbol=record.meta.symbol,
        timeframe=record.meta.timeframe,
        snapshot_ts_local_ms=record.meta.timestamp_local_ms,
    )
    assert frame.symbol == "XAUUSDm"
    assert len(frame.bars) == 3
    assert frame.bars[0].seq == 1

    # 3. Analysis history seam
    invalidate_latest_record_cache()
    hist_record = load_record(record_path)
    assert hist_record is not None
    latest = find_latest_successful_record(
        symbol="XAUUSDm", timeframe="15m", directory=tmp_path
    )
    assert latest is not None
    assert latest.meta.timestamp_local_ms == record.meta.timestamp_local_ms

    # 4. DemoReplayer seam (full replay lifecycle)
    replayer = DemoReplayer(record)
    statuses: list[str] = []
    prompts: list[tuple[str, str, str]] = []
    reasoning: list[tuple[str, str]] = []
    strategy_files: list[list[str]] = []
    records_emitted: list[object] = []
    decisions_emitted: list[dict] = []

    replayer.status_update.connect(statuses.append)
    replayer.stage_prompt_ready.connect(lambda s, sy, us: prompts.append((s, sy, us)))
    replayer.reasoning_token.connect(lambda s, ch: reasoning.append((s, ch)))
    replayer.stage2_files_ready.connect(strategy_files.append)
    replayer.record_ready.connect(records_emitted.append)
    replayer.finished.connect(decisions_emitted.append)

    with qtbot.waitSignal(replayer.replay_finished, timeout=10000):
        replayer.start()

    assert ("stage1", "stage1 system", "stage1 user") in prompts
    assert ("stage2", "stage2 system", "stage2 user") in prompts
    assert "".join(ch for st, ch in reasoning if st == "stage1") == "思1"
    assert "".join(ch for st, ch in reasoning if st == "stage2") == "思2"
    assert strategy_files == [["上涨通道交易策略.txt"]]
    assert len(records_emitted) == 1
    assert records_emitted[0] is record
    assert len(decisions_emitted) == 1
    assert decisions_emitted[0]["decision"]["order_type"] == "限价单"
    assert "阶段一完成" in statuses
    assert "阶段二完成" in statuses
    assert "记录已保存" in statuses


def test_legacy_partial_record_with_fallback_exception_loads_safely(tmp_path: Path) -> None:
    """A partial legacy record with _partial_reason and fallback_attempts loads without crashing."""
    partial_path = tmp_path / "2026-10-12_10-35-00_XAUUSDm_15m.json"
    partial_path.write_text(
        json.dumps(
            _legacy_record_payload(
                partial_exception={
                    "category": "rate_limited",
                    "stage": "stage2",
                    "fallback_exhausted": True,
                    "fallback_attempts": [
                        {"provider": "kilo-free", "model": "free-a", "error": "429"}
                    ],
                }
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    record = load_analysis_record(partial_path)
    assert record.exception is not None
    assert record.exception["fallback_exhausted"] is True
    assert is_demo_playable(record)  # stage1_diagnosis is still present

    invalidate_latest_record_cache()
    assert (
        find_latest_successful_record(
            symbol="XAUUSDm", timeframe="15m", directory=tmp_path
        )
        is None
    )
