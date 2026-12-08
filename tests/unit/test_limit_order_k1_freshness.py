"""Tests for limit-order vs K1 price freshness validation."""
from __future__ import annotations

import json

from pa_agent.ai.adjudicator import Stage2Request, StageAccepted, StageAdjudicator
from pa_agent.config.settings import ValidationSettings
from pa_agent.data.base import IndicatorBundle, KlineBar, KlineFrame
from pa_agent.util.trade_metrics import validate_limit_order_k1_freshness


def _stage2_trade_obj(**decision_overrides) -> dict:
    decision = {
        "order_type": "突破单",
        "order_direction": "做多",
        "entry_price": 102.1,
        "take_profit_price": 106.5,
        "take_profit_price_2": 112.0,
        "stop_loss_price": 100.0,
        "reasoning": "test",
        "diagnosis_confidence": 60,
        "diagnosis_confidence_reasoning": "test",
        "trade_confidence": 50,
        "trade_confidence_reasoning": "test",
        "estimated_win_rate": 60,
        "estimated_win_rate_reasoning": "test",
        "key_factors": [],
        "watch_points": [],
        "risk_assessment": "test",
        "invalidation_condition": "test",
        "entry_basis_bar": "K2",
        "entry_basis_extreme": "high",
        "entry_rule": "K2高点上方1跳动",
    }
    decision.update(decision_overrides)
    return {
        "decision": decision,
        "diagnosis_summary": {
            "cycle_position": "normal_channel",
            "direction": "bullish",
            "key_signals": [],
        },
        "bar_analysis": {
            "always_in": "long",
            "last_closed_bar": "K1",
            "bar_type": "trend_bull",
            "signal_bar": {
                "bar": "K2",
                "quality": "strong",
                "pattern": "H1",
                "reason": "test",
            },
            "entry_bar": {
                "bar": "K1",
                "strength": "strong",
                "follow_through": True,
                "still_valid": True,
                "freshness": "fresh",
            },
            "second_entry": {"is_second_entry": False, "type": "none"},
        },
        "decision_trace": [
            {
                "node_id": "10.3",
                "question": "交易者方程是否通过？",
                "answer": "是",
                "reason": "test",
                "bar_range": "K2-K1",
            },
            {
                "node_id": "11.1",
                "question": "趋势？",
                "answer": "是",
                "reason": "test",
                "bar_range": "K2-K1",
            },
        ],
        "terminal": {"node_id": "11.1", "outcome": "trade", "label": "test"},
    }


def _frame_k1(*, high: float, low: float, close: float) -> KlineFrame:
    return KlineFrame(
        symbol="XAUUSD",
        timeframe="5m",
        bars=(
            KlineBar(
                seq=1,
                ts_open=1.0,
                open=close,
                high=high,
                low=low,
                close=close,
                volume=1,
                closed=True,
            ),
            KlineBar(
                seq=2,
                ts_open=0.0,
                open=100.0,
                high=102.0,
                low=98.0,
                close=101.0,
                volume=1,
                closed=True,
            ),
        ),
        indicators=IndicatorBundle(ema20=(100.0, 100.0), atr14=(2.0, 2.0)),
        snapshot_ts_local_ms=1,
    )


def test_short_limit_rejected_when_k1_exceeds_entry_and_stop() -> None:
    decision = {
        "order_type": "限价单",
        "order_direction": "做空",
        "entry_price": 2650.0,
        "stop_loss_price": 2660.0,
        "take_profit_price": 2640.0,
    }
    frame = _frame_k1(high=2662.0, low=2648.0, close=2661.0)
    errors = validate_limit_order_k1_freshness(decision, frame)
    assert len(errors) >= 2
    assert any("entry" in e for e in errors)
    assert any("stop" in e for e in errors)


def test_short_limit_ok_when_k1_below_entry() -> None:
    decision = {
        "order_type": "限价单",
        "order_direction": "做空",
        "entry_price": 2650.0,
        "stop_loss_price": 2660.0,
        "take_profit_price": 2640.0,
    }
    frame = _frame_k1(high=2648.0, low=2642.0, close=2645.0)
    assert not validate_limit_order_k1_freshness(decision, frame)


def test_planned_limit_allows_k1_wick_touch_entry() -> None:
    """Pending sell limit: K1 wick may exceed entry; only close side matters."""
    decision = {
        "order_type": "限价单",
        "order_direction": "做空",
        "entry_price": 103.5,
        "stop_loss_price": 106.0,
        "take_profit_price": 101.0,
    }
    bar_analysis = {
        "entry_bar": {
            "bar": None,
            "strength": "not_triggered",
            "freshness": "pending",
        }
    }
    frame = _frame_k1(high=104.0, low=100.0, close=103.0)
    errors = validate_limit_order_k1_freshness(
        decision, frame, bar_analysis=bar_analysis
    )
    assert not errors, errors


def test_adjudicator_coerces_stale_short_limit_to_no_order() -> None:
    adjudicator = StageAdjudicator(ValidationSettings(normalization_mode="lenient"))
    obj = _stage2_trade_obj(
        order_type="限价单",
        order_direction="做空",
        entry_price=101.0,
        take_profit_price=98.0,
        stop_loss_price=103.0,
        estimated_win_rate=55,
        entry_basis_bar=None,
        entry_basis_extreme=None,
    )
    obj["bar_analysis"]["always_in"] = "short"
    obj["bar_analysis"]["entry_bar"] = {
        "bar": None,
        "strength": "not_triggered",
        "follow_through": "pending",
        "still_valid": True,
        "freshness": "pending",
    }
    frame = _frame_k1(high=104.0, low=100.0, close=103.5)
    result = adjudicator.adjudicate(
        json.dumps(obj),
        Stage2Request(
            decision_stance="aggressive",
            kline_frame=frame,
        ),
    )
    assert isinstance(result, StageAccepted)
    assert result.payload["decision"]["order_type"] == "不下单"
