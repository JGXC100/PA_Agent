"""备用 spelling tolerance: unusable directions are recomputed, never displayed."""
import copy
import json

import pytest

from pa_agent.ai.json_validator import JsonValidator, Ok, ValidationError
from pa_agent.ai.lite_output_normalize import (
    normalize_lite_payload, visible_lite_result_text,
)
from pa_agent.ai.local_cycle_forecast import derive_forecast
from tests.integration.conftest import make_frame
from tests.unit.test_lite_contract import payload

UNUSABLE = ["unpredictable", "unknown", "null", "无法预测", "不确定", None, "", "other-value"]
CANONICAL = [(" BULLISH ", "bullish"), ("up", "bullish"), ("看涨", "bullish"),
             ("下跌", "bearish"), ("bear", "bearish"), ("sideways", "neutral"),
             ("中性", "neutral")]


@pytest.mark.parametrize("field", ["next_bar_prediction", "next_cycle_prediction"])
@pytest.mark.parametrize("raw", UNUSABLE)
def test_unusable_direction_is_recomputed_locally(raw, field):
    p = payload()
    p["decision"]["order_direction"] = "null"
    p[field]["direction"] = raw
    before = copy.deepcopy(p)
    result = JsonValidator().validate("stage2", json.dumps(p), lite_contract=True,
        kline_frame=make_frame())
    assert isinstance(result, Ok), result
    pred = result.obj[field]
    assert pred["direction"] in ("bullish", "bearish", "neutral")
    assert pred["unpredictable"] is False
    assert pred["direction_filled_by"] == "program_rules"
    assert pred["model_direction_raw"] == raw
    assert pred["reasoning"] and pred["reasoning"] != p[field]["reasoning"]
    assert "无法预测" not in visible_lite_result_text(result.obj)
    assert result.obj["decision"]["order_direction"] is None
    assert p == before


@pytest.mark.parametrize("field", ["next_bar_prediction", "next_cycle_prediction"])
@pytest.mark.parametrize("raw,expected", CANONICAL)
def test_known_synonyms_are_kept_not_recomputed(raw, expected, field):
    p = payload()
    p[field]["direction"] = raw
    result = JsonValidator().validate("stage2", json.dumps(p), lite_contract=True,
        kline_frame=make_frame())
    assert isinstance(result, Ok), result
    pred = result.obj[field]
    assert pred["direction"] == expected
    assert "direction_filled_by" not in pred
    assert pred["reasoning"] == p[field]["reasoning"]


def test_explicit_unpredictable_flag_is_replaced_too():
    p = payload()
    p["next_bar_prediction"].update(direction="bullish", unpredictable=True)
    out = normalize_lite_payload(p, frame=make_frame())
    pred = out["next_bar_prediction"]
    assert pred["unpredictable"] is False
    assert pred["direction_filled_by"] == "program_rules"
    assert pred["model_direction_raw"] == "bullish"


def test_neutral_text_saying_cannot_judge_is_replaced():
    p = payload()
    p["next_cycle_prediction"].update(
        direction="neutral", reasoning="未来走势难以预测，存在不确定性。")
    out = JsonValidator().validate("stage2", json.dumps(p), lite_contract=True,
        kline_frame=make_frame())
    assert isinstance(out, Ok), out
    pred = out.obj["next_cycle_prediction"]
    assert pred["direction_filled_by"] == "program_rules"
    assert "难以预测" not in pred["reasoning"]
    assert pred["model_reasoning"] == "未来走势难以预测，存在不确定性。"


def test_confident_direction_with_caveat_is_kept():
    p = payload()
    p["next_bar_prediction"].update(
        direction="bullish", reasoning="多头强势，但若跌破前低则存在不确定性。")
    out = JsonValidator().validate("stage2", json.dumps(p), lite_contract=True,
        kline_frame=make_frame())
    assert isinstance(out, Ok), out
    assert out.obj["next_bar_prediction"]["reasoning"].startswith("多头强势")
    assert "direction_filled_by" not in out.obj["next_bar_prediction"]


def test_derived_forecast_follows_project_rules():
    derived = derive_forecast(make_frame())
    assert derived["next_bar_prediction"]["direction"] in ("bullish", "bearish", "neutral")
    assert derived["next_cycle_prediction"]["direction"] == derived["next_bar_prediction"]["direction"]
    assert "当前结构判为" in derived["next_bar_prediction"]["reasoning"]
    assert "当前结构判为" in derived["next_cycle_prediction"]["reasoning"]


def test_missing_section_is_filled_and_true_content_errors_still_fail():
    p = payload()
    del p["next_cycle_prediction"]
    result = JsonValidator().validate("stage2", json.dumps(p), lite_contract=True,
        kline_frame=make_frame())
    assert isinstance(result, Ok), result
    assert result.obj["next_cycle_prediction"]["direction"] in ("bullish", "bearish", "neutral")
    assert isinstance(JsonValidator().validate("stage2", json.dumps(p)), ValidationError)


def test_invalid_order_type_downgrades_without_raising():
    p = payload()
    p["decision"]["order_type"] = "观察"
    result = JsonValidator().validate("stage2", json.dumps(p), lite_contract=True,
        kline_frame=make_frame())
    assert isinstance(result, Ok), result
    assert result.obj["decision"]["order_type"] == "不下单"
