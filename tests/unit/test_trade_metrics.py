"""Unit tests for trade_metrics helpers."""
from __future__ import annotations

from pa_agent.util.trade_metrics import (
    adjust_decision_stop_for_tp1_rr_cap,
    compute_risk_reward,
    format_estimated_win_rate,
    format_estimated_win_rate_reasoning,
    is_long_direction,
    max_risk_reward_ratio,
    min_risk_reward_ratio,
    passes_trader_equation,
    validate_order_trade_metrics,
    widen_stop_for_tp1_rr_cap,
)


def test_is_long_direction():
    assert is_long_direction("做多") is True
    assert is_long_direction("做空") is False


def test_compute_risk_reward_short():
    rr = compute_risk_reward(4541, 4510, 4553, "做空")
    assert rr is not None
    assert rr["risk"] == 12
    assert rr["reward"] == 31


def test_rr_bounds_all_stances_share_one_floor() -> None:
    for stance in ("conservative", "balanced", "aggressive", "extreme_aggressive", None):
        assert min_risk_reward_ratio(stance) == 1.0
    assert max_risk_reward_ratio() == 1.0


def test_widen_stop_for_tp1_rr_cap_long():
    # entry=100, tp=110, stop=99 -> risk=1, reward=10, RR=10
    widened = widen_stop_for_tp1_rr_cap(100.0, 110.0, 99.0, "做多", tick=0.01)
    assert widened is not None
    assert widened < 99.0
    rr = compute_risk_reward(100.0, 110.0, widened, "做多")
    assert rr is not None
    assert rr["ratio"] <= 1.0 + 1e-9


def test_widen_stop_for_tp1_rr_cap_short():
    widened = widen_stop_for_tp1_rr_cap(100.0, 90.0, 101.0, "做空", tick=0.01)
    assert widened is not None
    assert widened > 101.0
    rr = compute_risk_reward(100.0, 90.0, widened, "做空")
    assert rr is not None
    assert rr["ratio"] <= 1.0 + 1e-9


def test_adjust_decision_stop_for_tp1_rr_cap_mutates_decision():
    decision = {
        "order_type": "限价单",
        "order_direction": "做多",
        "entry_price": 100.0,
        "take_profit_price": 110.0,
        "stop_loss_price": 99.0,
    }
    assert adjust_decision_stop_for_tp1_rr_cap(decision, tick=0.01)
    rr = compute_risk_reward(
        decision["entry_price"],
        decision["take_profit_price"],
        decision["stop_loss_price"],
        decision["order_direction"],
    )
    assert rr is not None
    assert rr["ratio"] <= 1.0


def test_format_estimated_win_rate_from_model_field():
    decision = {
        "estimated_win_rate": 47,
        "estimated_win_rate_reasoning": "宽通道顺势，方程用 47%",
    }
    assert format_estimated_win_rate(decision) == "47%"
    assert "47" in format_estimated_win_rate_reasoning(decision)


def test_user_screenshot_prices_fail_validation() -> None:
    """0.81:1 with 47% win rate must be rejected when placing an order."""
    decision = {
        "order_type": "突破单",
        "order_direction": "做多",
        "entry_price": 4527.4,
        "take_profit_price": 4529.5,
        "stop_loss_price": 4524.9,
        "estimated_win_rate": 47,
        "reasoning": "test",
        "diagnosis_confidence": 60,
        "diagnosis_confidence_reasoning": "test",
        "trade_confidence": 50,
        "trade_confidence_reasoning": "test",
        "estimated_win_rate_reasoning": "test",
        "key_factors": [],
        "watch_points": [],
        "risk_assessment": "test",
        "invalidation_condition": "test",
        "entry_basis_bar": "K2",
        "entry_basis_extreme": "high",
        "entry_rule": "K2高点上方1跳动",
    }
    errors = validate_order_trade_metrics(decision, decision_stance="aggressive")
    assert errors
    rr = compute_risk_reward(4527.4, 4529.5, 4524.9, "做多")
    assert rr is not None
    assert rr["ratio"] < 1.0
    assert not passes_trader_equation(47, rr["risk"], rr["reward"])


def test_good_trade_passes_aggressive_stance() -> None:
    decision = {
        "order_type": "限价单",
        "order_direction": "做多",
        "entry_price": 2650.0,
        "take_profit_price": 2690.0,
        "take_profit_price_2": 2760.0,
        "stop_loss_price": 2620.0,
        "estimated_win_rate": 52,
    }
    assert not validate_order_trade_metrics(decision, decision_stance="aggressive")


def test_high_rr_allowed_when_trader_equation_passes() -> None:
    """2:1 reward is allowed when there is no upper RR cap."""
    decision = {
        "order_type": "限价单",
        "order_direction": "做多",
        "entry_price": 100.0,
        "take_profit_price": 110.0,
        "take_profit_price_2": 115.0,
        "stop_loss_price": 95.0,
        "estimated_win_rate": 55,
    }
    errors = validate_order_trade_metrics(decision, decision_stance="aggressive")
    assert not errors
    rr = compute_risk_reward(100.0, 110.0, 95.0, "做多")
    assert rr is not None
    assert rr["ratio"] == 2.0
