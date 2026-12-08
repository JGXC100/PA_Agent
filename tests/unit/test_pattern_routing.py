"""Tests for pattern routing overlays and stage-1 pattern coherence."""
from __future__ import annotations

import json

from pa_agent.ai.adjudicator import Stage1Request, StageAccepted, StageAdjudicator, StageRejected
from pa_agent.ai.pattern_routing import (
    ensure_detected_patterns_coherent,
    merge_detected_patterns,
    validate_detected_patterns_vs_key_signals,
)
from pa_agent.ai.router import route_strategy_files
from pa_agent.config.settings import ValidationSettings


def _minimal_stage1(**overrides) -> dict:
    base = {
        "cycle_position": "trading_range",
        "direction": "neutral",
        "diagnosis_confidence": 55,
        "market_phase": "stable",
        "detected_patterns": [],
        "key_signals": [],
        "htf_context": "1h range",
        "entry_setup": "wait",
        "strategy_files_needed": [],
        "risk_warning": "",
        "bar_by_bar_summary": [
            {
                "bar": "K1",
                "role": "structure",
                "bar_type": "inside",
                "context_effect": "neutral",
                "follow_through": "pending",
                "trapped_side": "none",
                "reason": "K1 区间内收",
            }
        ],
        "gate_trace": [
            {
                "node_id": "1.2",
                "question": "是否能识别市场周期？",
                "answer": "否",
                "reason": "区间震荡等待",
                "bar_range": "K5-K1",
            }
        ],
        "gate_result": "wait",
    }
    base.update(overrides)
    return base


def test_merge_detected_patterns_from_entry_setup_wedge() -> None:
    s1 = {
        "cycle_position": "normal_channel",
        "direction": "bullish",
        "detected_patterns": [],
        "bar_analysis": {"entry_setup_type": "wedge"},
    }
    assert merge_detected_patterns(s1) == ["wedge"]


def test_route_loads_file14_when_entry_setup_wedge_only() -> None:
    s1 = {
        "cycle_position": "normal_channel",
        "direction": "bullish",
        "detected_patterns": [],
        "bar_analysis": {"entry_setup_type": "wedge"},
    }
    files = route_strategy_files(s1)
    assert "文件14-楔形形态分析交易.txt" in files


def test_route_loads_file18_on_breakout_pullback_entry_setup() -> None:
    s1 = {
        "cycle_position": "broad_channel",
        "direction": "bullish",
        "detected_patterns": [],
        "bar_analysis": {"entry_setup_type": "breakout_pullback"},
    }
    files = route_strategy_files(s1)
    assert "文件18-突破失败与突破测试.txt" in files


def test_trading_range_syncs_range_patterns_from_text() -> None:
    s1 = _minimal_stage1(
        cycle_position="trading_range",
        direction="neutral",
        detected_patterns=[],
        key_signals=["K线重叠度高，多空力量均衡"],
        risk_warning="区间下沿若被突破，警惕假突破后快速收复",
        bar_analysis={
            "always_in": "neutral",
            "last_closed_bar": "K1",
            "bar_type": "inside",
            "signal_bar": {"bar": None, "quality": "invalid", "reason": "none"},
            "entry_setup_type": "none",
            "follow_through": "pending",
        },
    )
    out = StageAdjudicator(ValidationSettings(normalization_mode="strict")).adjudicate(
        json.dumps(s1, ensure_ascii=False),
        Stage1Request(),
    )
    assert isinstance(out, StageAccepted), out
    tags = set(out.payload["detected_patterns"])
    assert "breakout_failure" in tags
    assert "middle_range" in tags or "overlap" in tags


def test_transition_role_mapped_to_structure() -> None:
    s1 = _minimal_stage1(
        bar_by_bar_summary=[
            {
                "bar": "K1",
                "role": "transition",
                "bar_type": "inside",
                "context_effect": "neutral",
                "follow_through": "pending",
                "trapped_side": "none",
                "reason": "x" * 8,
            }
        ],
    )
    out = StageAdjudicator(ValidationSettings(normalization_mode="strict")).adjudicate(
        json.dumps(s1, ensure_ascii=False),
        Stage1Request(),
    )
    assert isinstance(out, StageAccepted), out
    assert out.payload["bar_by_bar_summary"][0]["role"] == "structure"


def test_key_signals_wedge_without_detected_patterns_fails_coherence() -> None:
    s1 = _minimal_stage1(
        gate_result="wait",
        cycle_position="unknown",
        direction="neutral",
        key_signals=["明显楔形三推结构"],
        detected_patterns=[],
    )
    errs = validate_detected_patterns_vs_key_signals(s1)
    assert any("wedge" in e for e in errs)
    # StageAdjudicator synchronizes detected_patterns during normalization; verify
    # end-to-end adjudicator accepts with rescued wedge tag under coherence checks.
    out = StageAdjudicator(
        ValidationSettings(stage1_coherence_checks=True, strict_bar_by_bar_features=False)
    ).adjudicate(
        json.dumps(s1, ensure_ascii=False),
        Stage1Request(),
    )
    assert isinstance(out, (StageAccepted, StageRejected))
    if isinstance(out, StageAccepted):
        assert "wedge" in out.payload["detected_patterns"]
    else:
        assert any("wedge" in d.detail for d in out.diagnostics)


def test_tr_boundary_syncs_middle_range_and_barbwire() -> None:
    s1 = _minimal_stage1(
        cycle_position="trending_tr",
        direction="bullish",
        detected_patterns=[],
        key_signals=["价格逼近区间下沿"],
        bar_analysis={
            "always_in": "neutral",
            "last_closed_bar": "K1",
            "bar_type": "inside",
            "signal_bar": {"bar": None, "quality": "invalid", "reason": "none"},
            "entry_setup_type": "tr_boundary",
            "follow_through": "pending",
        },
        program_features={"barbwire_candidate": True, "barbwire_score": 0.72},
    )
    out = StageAdjudicator(ValidationSettings(normalization_mode="strict")).adjudicate(
        json.dumps(s1, ensure_ascii=False),
        Stage1Request(),
    )
    assert isinstance(out, StageAccepted), out
    tags = set(out.payload["detected_patterns"])
    assert "middle_range" in tags
    assert "barbwire" in tags
    files = route_strategy_files(out.payload)
    assert "文件21-铁丝网与无交易环境.txt" in files


def test_route_loads_spike_files_for_micro_channel_active() -> None:
    s1 = {
        "cycle_position": "micro_channel",
        "direction": "bullish",
        "spike_stage": "active",
        "detected_patterns": [],
    }
    files = route_strategy_files(s1)
    assert "极速上涨分析识别.txt" in files
    assert "极速上涨交易策略.txt" in files
    assert "上涨通道分析识别.txt" in files


def test_ema_gap_count_does_not_trigger_hl_count_setup() -> None:
    """「EMA缺口计数」must not be mistaken for H1/H2/L1/L2 count entry."""
    s1 = {
        "key_signals": [
            "连续19根K线收盘在EMA下方（EMA缺口计数19），接近20GB极端状态",
        ],
        "detected_patterns": ["reversal_attempt"],
        "risk_warning": "",
        "bar_analysis": {"entry_setup_type": "none"},
    }
    errs = validate_detected_patterns_vs_key_signals(s1)
    assert not any("h1/h2/l1/l2" in e for e in errs)
    merged = merge_detected_patterns(s1)
    assert "reversal_attempt" in merged
    assert not {"h1", "h2", "l1", "l2"}.intersection(merged)


def test_entry_setup_wedge_requires_detected_patterns_tag() -> None:
    s1 = {
        "key_signals": [],
        "detected_patterns": [],
        "bar_analysis": {"entry_setup_type": "wedge"},
    }
    errs = validate_detected_patterns_vs_key_signals(s1)
    assert any("entry_setup_type=wedge" in e for e in errs)


def test_ensure_detected_patterns_adds_h2_from_key_signals() -> None:
    stage1 = {
        "key_signals": ["Low2 short count setup"],
        "detected_patterns": [],
        "bar_analysis": {"entry_setup_type": "none"},
    }
    ensure_detected_patterns_coherent(stage1)
    assert "l2" in stage1["detected_patterns"]


def test_barbwire_not_synced_from_subthreshold_risk_warning() -> None:
    s1 = {
        "cycle_position": "trading_range",
        "direction": "neutral",
        "detected_patterns": [],
        "risk_warning": "铁丝网分数0.20未达阈值，区间中部不宜追单",
        "program_features": {"barbwire_candidate": False, "barbwire_score": 0.2},
        "bar_analysis": {"entry_setup_type": "none"},
    }
    ensure_detected_patterns_coherent(s1)
    assert "barbwire" not in s1["detected_patterns"]


def test_tr_boundary_skips_barbwire_when_not_candidate() -> None:
    s1 = {
        "cycle_position": "trending_tr",
        "direction": "bullish",
        "detected_patterns": [],
        "bar_analysis": {"entry_setup_type": "tr_boundary"},
        "program_features": {"barbwire_candidate": False, "barbwire_score": 0.2},
    }
    ensure_detected_patterns_coherent(s1)
    tags = set(s1["detected_patterns"])
    assert "middle_range" in tags
    assert "barbwire" not in tags
