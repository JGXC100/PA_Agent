"""Property-based tests for StageAdjudicator category classification (task 8.4 / PR7)."""
from __future__ import annotations

import json

from pa_agent.ai.adjudicator import (
    Stage1Request,
    Stage2Request,
    StageAccepted,
    StageAdjudicator,
    StageRejected,
)
from pa_agent.config.settings import ValidationSettings
from tests.fixtures.adjudicators import schema_test_adjudicator
from tests.fixtures.gate_trace import make_bar_by_bar_summary, make_mandatory_gate_trace_proceed

adjudicator = StageAdjudicator(ValidationSettings())
lenient_adjudicator = schema_test_adjudicator()

# ── Minimal valid Stage 1 object ──────────────────────────────────────────────

def _valid_stage1() -> dict:
    return {
        "cycle_position": "normal_channel",
        "direction": "bullish",
        "diagnosis_confidence": 75,
        "market_phase": "stable",
        "detected_patterns": [],
        "key_signals": ["HH+HL structure"],
        "htf_context": "1h bullish",
        "entry_setup": "pullback to EMA20",
        "strategy_files_needed": ["上涨通道分析识别.txt"],
        "risk_warning": "watch for reversal",
        "bar_by_bar_summary": make_bar_by_bar_summary(5),
        "gate_trace": make_mandatory_gate_trace_proceed(max_seq=5),
        "gate_result": "proceed",
    }


def _valid_stage2() -> dict:
    return {
        "decision": {
            "order_direction": None,
            "order_type": "不下单",
            "entry_price": None,
            "take_profit_price": None,
            "stop_loss_price": None,
            "reasoning": "Market unclear",
            "diagnosis_confidence": 40,
            "diagnosis_confidence_reasoning": "周期位置存在歧义",
            "trade_confidence": 30,
            "trade_confidence_reasoning": "缺乏明确入场信号",
            "estimated_win_rate": None,
            "estimated_win_rate_reasoning": "未下单",
            "key_factors": ["unclear structure"],
            "watch_points": ["watch EMA20"],
            "risk_assessment": "high risk",
            "invalidation_condition": "price breaks above 2700",
        },
        "diagnosis_summary": {
            "cycle_position": "normal_channel",
            "direction": "bullish",
            "key_signals": ["HH+HL"],
        },
        "decision_trace": [
            {
                "node_id": "9.1",
                "question": "信号K线是否已经收盘？",
                "answer": "是",
                "reason": "信号K线已收盘，质量可接受，可作为入场依据继续评估。",
                "bar_range": "K1",
            },
            {
                "node_id": "10.1",
                "question": "是否能明确止损？",
                "answer": "是",
                "reason": "止损可放在信号棒外侧，距离在可接受范围内，满足阶段二风控要求。",
                "bar_range": "K1",
            },
            {
                "node_id": "10.2",
                "question": "止损是否过大？",
                "answer": "否",
                "reason": "止损距离相对结构合理，未超过通道宽度约束，可继续评估方程。",
                "bar_range": "K5-K1",
            },
            {
                "node_id": "10.3",
                "question": "交易者方程是否通过？",
                "answer": "否",
                "reason": "按 entry/stop/target 计算 RR 不足，方程不通过，放弃下单。",
                "bar_range": "K1",
            },
        ],
        "terminal": {
            "node_id": "10.3",
            "outcome": "wait",
            "label": "交易者方程未通过",
        },
    }


# ── Category tests ────────────────────────────────────────────────────────────

def test_valid_stage1_returns_ok():
    """Valid Stage 1 JSON returns StageAccepted.

    **Validates: Requirements PR7.1**
    """
    result = adjudicator.adjudicate(json.dumps(_valid_stage1()), Stage1Request())
    assert isinstance(result, StageAccepted), f"Expected StageAccepted, got {result}"


def test_stage1_diagnosis_confidence_score_accepted():
    """0–100 score (integer) for diagnosis_confidence must pass schema validation."""
    obj = _valid_stage1()
    obj["diagnosis_confidence"] = 70
    result = adjudicator.adjudicate(json.dumps(obj), Stage1Request())
    assert isinstance(result, StageAccepted), f"Expected StageAccepted, got {result}"


def test_stage1_diagnosis_confidence_legacy_string_rejected():
    """high/medium/low strings are no longer accepted."""
    obj = _valid_stage1()
    obj["diagnosis_confidence"] = "high"
    result = adjudicator.adjudicate(json.dumps(obj), Stage1Request())
    assert isinstance(result, StageRejected)
    assert result.category == "c"
    assert "diagnosis_confidence" in result.to_record_exception()["invalid_fields"]


def test_valid_stage2_no_order_returns_ok():
    """Valid Stage 2 JSON with 不下单 returns StageAccepted.

    **Validates: Requirements PR7.1**
    """
    result = adjudicator.adjudicate(json.dumps(_valid_stage2()), Stage2Request())
    assert isinstance(result, StageAccepted), f"Expected StageAccepted, got {result}"


def test_syntax_error_is_category_a():
    """Malformed JSON is classified as category a.

    **Validates: Requirements PR7.1**
    """
    result = adjudicator.adjudicate("{not valid json", Stage1Request())
    assert isinstance(result, StageRejected)
    assert result.category == "a"


def test_missing_required_field_is_category_b():
    """JSON missing a required field is classified as category b.

    **Validates: Requirements PR7.1**
    """
    obj = _valid_stage1()
    del obj["cycle_position"]
    result = adjudicator.adjudicate(json.dumps(obj), Stage1Request())
    assert isinstance(result, StageRejected)
    assert result.category == "b"
    assert "cycle_position" in result.to_record_exception()["missing_fields"]


def test_invalid_enum_value_is_category_c():
    """JSON with an invalid enum value is classified as category c.

    **Validates: Requirements PR7.1**
    """
    obj = _valid_stage1()
    obj["direction"] = "sideways"  # not in enum
    result = adjudicator.adjudicate(json.dumps(obj), Stage1Request())
    assert isinstance(result, StageRejected)
    assert result.category == "c"


def test_stage1_bar_role_reversal_attempt_is_normalized():
    """reversal_attempt in bar_by_bar_summary.role maps to signal before schema check."""
    obj = _valid_stage1()
    obj["bar_by_bar_summary"][0]["role"] = "reversal_attempt"
    result = lenient_adjudicator.adjudicate(json.dumps(obj), Stage1Request())
    assert isinstance(result, StageAccepted), f"Expected StageAccepted, got {result}"
    assert result.payload["bar_by_bar_summary"][0]["role"] == "signal"


def test_stage1_bar_role_alias_is_normalized():
    """Common bar_by_bar_summary role aliases are accepted and normalized."""
    obj = _valid_stage1()
    obj["bar_by_bar_summary"][0]["role"] = "continuation"
    result = lenient_adjudicator.adjudicate(json.dumps(obj), Stage1Request())
    assert isinstance(result, StageAccepted), f"Expected StageAccepted, got {result}"
    assert result.payload["bar_by_bar_summary"][0]["role"] == "confirmation"


def test_plain_text_is_category_d():
    """Plain text (no JSON) is classified as category d.

    **Validates: Requirements PR7.1**
    """
    result = adjudicator.adjudicate(
        "I cannot provide a JSON response at this time.",
        Stage1Request(),
    )
    assert isinstance(result, StageRejected)
    assert result.category == "d"


def test_stage2_plain_text_is_category_d_not_stub():
    """Stage 2 prose must fail as category d (no auto 不下单 stub)."""
    prose = (
        "修正完成。以下是所有问题的修改汇总：\n\n"
        "| 问题 | 错误值 | 修正值 |\n"
        "如需进入阶段二决策，随时告诉我。"
    )
    result = adjudicator.adjudicate(prose, Stage2Request())
    assert isinstance(result, StageRejected)
    assert result.category == "d"


def test_no_order_with_non_null_price_is_normalized_to_null():
    """不下单 with stray entry_price is normalized cleanly to null prices (no wasted retry)."""
    obj = _valid_stage2()
    obj["decision"]["entry_price"] = 2650.0  # stray price for 不下单
    result = adjudicator.adjudicate(json.dumps(obj), Stage2Request())
    assert isinstance(result, StageAccepted)
    decision = result.payload["decision"]
    assert decision["order_type"] == "不下单"
    assert decision["entry_price"] is None
    assert decision["stop_loss_price"] is None
    assert decision["take_profit_price"] is None
    assert decision["take_profit_price_2"] is None


def test_markdown_fenced_json_is_accepted():
    """JSON wrapped in markdown fences is accepted."""
    raw = f"```json\n{json.dumps(_valid_stage1())}\n```"
    result = adjudicator.adjudicate(raw, Stage1Request())
    assert isinstance(result, StageAccepted)


def test_truncated_stage1_after_bar_by_bar_summary_fails_when_repair_disabled():
    """Strict mode (disable_truncation_repair=True) rejects truncated Stage 1 as category a."""
    strict_adjudicator = StageAdjudicator(
        ValidationSettings(disable_truncation_repair=True)
    )
    obj = _valid_stage1()
    del obj["gate_trace"]
    del obj["gate_result"]
    truncated = json.dumps(obj, ensure_ascii=False)[:-1] + ","
    result = strict_adjudicator.adjudicate(truncated, Stage1Request())
    assert isinstance(result, StageRejected)
    assert result.category == "a"


def test_truncated_stage1_can_repair_when_lenient_config():
    """Legacy tail inject only when disable_truncation_repair=False."""
    obj = _valid_stage1()
    del obj["gate_trace"]
    del obj["gate_result"]
    truncated = json.dumps(obj, ensure_ascii=False)[:-1] + ","
    result = lenient_adjudicator.adjudicate(truncated, Stage1Request())
    assert isinstance(result, StageAccepted), result
    assert result.payload["gate_result"] == "unknown"
    assert len(result.payload["gate_trace"]) >= 1


def test_stage2_json_with_trailing_fence_only_is_accepted():
    """Bare JSON followed by closing ``` must not trigger Extra data (category a)."""
    raw = json.dumps(_valid_stage2(), ensure_ascii=False, indent=2) + "\n```"
    result = adjudicator.adjudicate(raw, Stage2Request())
    assert isinstance(result, StageAccepted), f"Expected StageAccepted, got {result}"
