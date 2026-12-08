"""Tests for pa_agent.gui.stage2_payload cutover to complete_stage2_for_display."""
from __future__ import annotations

import copy
import sys

from pa_agent.gui.stage2_payload import prepare_stage2_for_ui


def test_prepare_stage2_for_ui_completes_legacy_without_mutating_and_without_legacy_import(
    monkeypatch,
) -> None:
    """prepare_stage2_for_ui delegates to Stage Adjudicator display helper and never mutates input."""
    monkeypatch.delitem(sys.modules, "pa_agent.ai.stage2_normalizer", raising=False)

    legacy = {
        "decision": {
            "order_type": "限价单",
            "order_direction": "做多",
            "entry_price": 2000.0,
            "stop_loss_price": 1990.0,
            "take_profit_price": 2025.0,
            "reasoning": "bullish pullback setup",
        },
        "diagnosis_summary": {
            "cycle_position": "normal_channel",
            "direction": "bullish",
        },
    }
    snapshot = copy.deepcopy(legacy)

    shown = prepare_stage2_for_ui(legacy, stage1_json={"cycle_position": "normal_channel", "direction": "bullish"})

    assert legacy == snapshot
    assert isinstance(shown.get("next_bar_prediction"), dict)
    assert isinstance(shown.get("next_cycle_prediction"), dict)
    assert "pa_agent.ai.stage2_normalizer" not in sys.modules


def test_prepare_stage2_for_ui_respects_skip_next_bar_toggle() -> None:
    """skip_next_bar=True omits next_bar_prediction without mutating stored record."""
    stored = {
        "decision": {
            "order_type": "不下单",
            "reasoning": "当前不下单：等待确认。",
        },
        "diagnosis_summary": {
            "cycle_position": "trading_range",
            "direction": "neutral",
        },
        "next_bar_prediction": {
            "direction": "bullish",
            "probabilities": {"bullish": 50, "bearish": 30, "neutral": 20},
            "reasoning": "old prediction",
            "unpredictable": False,
        },
    }
    snapshot = copy.deepcopy(stored)

    shown = prepare_stage2_for_ui(stored, skip_next_bar=True)

    assert stored == snapshot
    assert "next_bar_prediction" not in shown
    assert isinstance(shown.get("next_cycle_prediction"), dict)
