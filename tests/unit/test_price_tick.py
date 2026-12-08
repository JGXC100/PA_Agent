"""Tests for breakout tick inference and entry_price normalization."""
from __future__ import annotations

import json

from pa_agent.ai.adjudicator import Stage2Request, StageAccepted
from pa_agent.data.base import IndicatorBundle, KlineBar, KlineFrame
from pa_agent.util.price_tick import (
    infer_price_tick_from_frame,
    normalize_breakout_basis_extreme,
    normalize_breakout_entry_price,
    round_to_tick,
)
from tests.fixtures.adjudicators import schema_test_adjudicator


def _frame(high: float = 104.0) -> KlineFrame:
    return KlineFrame(
        symbol="XAUUSD",
        timeframe="5m",
        bars=(
            KlineBar(
                seq=1,
                ts_open=1.0,
                open=100.0,
                high=high,
                low=99.0,
                close=103.0,
                volume=1,
                closed=True,
            ),
        ),
        indicators=IndicatorBundle(ema20=(100.0,), atr14=(2.0,)),
        snapshot_ts_local_ms=1,
    )


def test_infer_tick_from_three_decimal_prices() -> None:
    frame = _frame(high=4556.595)
    assert infer_price_tick_from_frame(frame) == 0.001


def test_normalize_breakout_entry_at_high_bumps_up() -> None:
    frame = _frame(high=4556.595)
    decision = {
        "order_type": "突破单",
        "order_direction": "做多",
        "entry_basis_bar": "K1",
        "entry_basis_extreme": "high",
        "entry_price": 4556.595,
    }
    assert normalize_breakout_entry_price(decision, kline_frame=frame)
    assert decision["entry_price"] == round_to_tick(4556.595 + 0.001, 0.001)


def test_normalize_short_breakout_extreme_high_to_low() -> None:
    decision = {
        "order_type": "突破单",
        "order_direction": "做空",
        "entry_basis_extreme": "high",
        "entry_basis_bar": "K3",
        "entry_price": 3.42,
    }
    assert normalize_breakout_basis_extreme(decision)
    assert decision["entry_basis_extreme"] == "low"


def test_stage2_adjudicator_passes_breakout_price_check() -> None:
    frame = _frame(high=104.0)
    payload = {
        "decision": {
            "order_type": "突破单",
            "order_direction": "做多",
            "entry_basis_bar": "K1",
            "entry_basis_extreme": "high",
            "entry_rule": "做多突破单挂在K1高点上方1跳动",
            "entry_price": 104.0,
            "take_profit_price": 120.0,
            "take_profit_price_2": 130.0,
            "stop_loss_price": 99.0,
            "estimated_win_rate": 55,
            "reasoning": "顺势突破",
            "diagnosis_confidence": 70,
            "diagnosis_confidence_reasoning": "趋势明确",
            "trade_confidence": 65,
            "trade_confidence_reasoning": "信号清晰",
            "estimated_win_rate_reasoning": "方程通过",
            "key_factors": ["突破前高"],
            "watch_points": ["关注跟进"],
            "risk_assessment": "止损在低点下方",
            "invalidation_condition": "跌破99.0",
        },
        "diagnosis_summary": {
            "cycle_position": "normal_channel",
            "direction": "bullish",
            "key_signals": ["强阳线"],
        },
        "bar_analysis": {
            "always_in": "long",
            "last_closed_bar": "K1",
            "bar_type": "trend_bull",
            "signal_bar": {
                "bar": "K1",
                "quality": "strong",
                "pattern": "H1",
                "reason": "强趋势棒",
            },
            "entry_bar": {
                "bar": None,
                "strength": "not_triggered",
                "follow_through": "pending",
                "still_valid": True,
                "freshness": "pending",
            },
            "second_entry": {"is_second_entry": False, "type": "none"},
        },
        "decision_trace": [
            {
                "node_id": "10.3",
                "question": "交易者方程是否通过？",
                "answer": "是",
                "reason": "盈亏比和胜率满足要求",
                "bar_range": "K1",
            },
            {
                "node_id": "11.1",
                "question": "是否趋势状态？",
                "answer": "是",
                "reason": "趋势通道延续",
                "bar_range": "K1",
            },
        ],
        "terminal": {"node_id": "11.1", "outcome": "trade", "label": "突破入场"},
    }
    outcome = schema_test_adjudicator().adjudicate(
        json.dumps(payload, ensure_ascii=False),
        Stage2Request(
            decision_stance="aggressive",
            kline_frame=frame,
            include_next_bar_prediction=False,
        ),
    )
    assert isinstance(outcome, StageAccepted), outcome
    assert outcome.payload["decision"]["entry_price"] > 104.0
