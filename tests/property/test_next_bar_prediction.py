"""Property-based tests for next_bar_prediction adjudication (T4, T6).

Covers correctness properties P1–P7 from design.md through the StageAdjudicator public seam.
"""
from __future__ import annotations

import copy
import json

from hypothesis import given, settings as h_settings
from hypothesis import strategies as st

from pa_agent.ai.adjudicator import (
    Stage2Request,
    StageAccepted,
    StageRejected,
)
from tests.fixtures.adjudicators import schema_test_adjudicator

_ADJUDICATOR = schema_test_adjudicator()


def _wrap_prediction(pred: dict) -> dict:
    return {
        "decision": {
            "order_type": "不下单",
            "order_direction": None,
            "entry_price": None,
            "take_profit_price": None,
            "take_profit_price_2": None,
            "stop_loss_price": None,
            "reasoning": "test",
            "diagnosis_confidence": 40,
            "diagnosis_confidence_reasoning": "test",
            "trade_confidence": 30,
            "trade_confidence_reasoning": "test",
            "estimated_win_rate": None,
            "estimated_win_rate_reasoning": "test",
            "key_factors": [],
            "watch_points": [],
            "risk_assessment": "test",
            "invalidation_condition": "test",
        },
        "diagnosis_summary": {
            "cycle_position": "normal_channel",
            "direction": "bullish",
            "key_signals": [],
        },
        "decision_trace": [
            {
                "node_id": "10.3",
                "question": "交易者方程是否通过？",
                "answer": "否",
                "reason": "test",
                "bar_range": "K1",
            }
        ],
        "terminal": {"node_id": "10.3", "outcome": "wait", "label": "test"},
        "next_bar_prediction": copy.deepcopy(pred),
    }


def _adjudicate_prediction(pred: dict):
    return _ADJUDICATOR.adjudicate(
        json.dumps(_wrap_prediction(pred), ensure_ascii=False),
        Stage2Request(include_next_bar_prediction=True),
    )


# ── Strategies ────────────────────────────────────────────────────────────────

_probability_value = st.integers(min_value=0, max_value=100)

_direction_enum = st.sampled_from(["bullish", "bearish", "neutral"])

_features_used = st.lists(st.text(min_size=1, max_size=40, alphabet="abcdefghijklmnopqrstuvwxyz_"), min_size=0, max_size=5)

_reasoning_text = st.text(min_size=0, max_size=3000, alphabet=st.characters(whitelist_categories=("L", "N", "P", "Z")))

_raw_probability = st.one_of(
    st.integers(min_value=-10, max_value=110),
    st.floats(min_value=-10.0, max_value=110.0, allow_nan=False, allow_infinity=False),
)

_prediction_dict = st.fixed_dictionaries(
    {},
    optional={
        "direction": st.one_of(_direction_enum, st.none(), st.text(max_size=10)),
        "probabilities": st.one_of(
            st.fixed_dictionaries(
                {},
                optional={
                    "bullish": _raw_probability,
                    "bearish": _raw_probability,
                    "neutral": _raw_probability,
                },
            ),
            st.none(),
            st.integers(),
            st.text(max_size=10),
        ),
        "reasoning": st.one_of(_reasoning_text, st.integers(), st.none()),
        "unpredictable": st.one_of(st.booleans(), st.integers(), st.none()),
        "features_used": st.one_of(_features_used, st.none(), st.integers()),
    },
)


# ── P4: Reasoning length ≤ 1500 after adjudication ───────────────────────────

@given(pred=_prediction_dict)
@h_settings(max_examples=200)
def test_p4_reasoning_length_bounded(pred: dict):
    """After adjudication acceptance, reasoning length must be ≤ 1500."""
    outcome = _adjudicate_prediction(pred)
    if isinstance(outcome, StageAccepted):
        nb = outcome.payload["next_bar_prediction"]
        assert isinstance(nb.get("reasoning"), str)
        assert len(nb["reasoning"]) <= 1500


# ── P5: features_used minimum set + dedup ────────────────────────────────────

@given(pred=_prediction_dict)
@h_settings(max_examples=200)
def test_p5_features_used_min_set_dedup(pred: dict):
    """features_used must contain stage1_diagnosis and be deduplicated."""
    outcome = _adjudicate_prediction(pred)
    if isinstance(outcome, StageAccepted):
        feats = outcome.payload["next_bar_prediction"].get("features_used")
        assert isinstance(feats, list)
        assert "stage1_diagnosis" in feats
        assert len(feats) == len(set(feats)), f"Duplicates found: {feats}"


# ── P6: Adjudicator normalization is idempotent ──────────────────────────────

@given(pred=_prediction_dict)
@h_settings(max_examples=200)
def test_p6_normalizer_idempotent(pred: dict):
    """Adjudicating an accepted prediction twice produces the same next_bar_prediction."""
    first = _adjudicate_prediction(pred)
    if not isinstance(first, StageAccepted):
        return
    second = _ADJUDICATOR.adjudicate(
        json.dumps(first.payload, ensure_ascii=False),
        Stage2Request(include_next_bar_prediction=True),
    )
    assert isinstance(second, StageAccepted)
    assert first.payload["next_bar_prediction"] == second.payload["next_bar_prediction"]


# ── P1: Probabilities are valid [0, 100] ints with sum in [99, 101] ──────────

@given(pred=_prediction_dict)
@h_settings(max_examples=200)
def test_p1_probabilities_valid_after_normalize(pred: dict):
    """After acceptance, if not unpredictable, probabilities must be valid ints summing to [99, 101]."""
    outcome = _adjudicate_prediction(pred)
    if not isinstance(outcome, StageAccepted):
        return
    nb = outcome.payload["next_bar_prediction"]
    if nb.get("unpredictable"):
        return
    probs = nb.get("probabilities")
    assert isinstance(probs, dict)
    for key in ("bullish", "bearish", "neutral"):
        val = probs.get(key)
        assert isinstance(val, int), f"{key} is not int: {val}"
        assert 0 <= val <= 100, f"{key} out of range: {val}"
    assert 99 <= sum(probs[k] for k in ("bullish", "bearish", "neutral")) <= 101


# ── P2: direction = argmax after normalization ───────────────────────────────

@given(pred=_prediction_dict)
@h_settings(max_examples=200)
def test_p2_direction_equals_argmax(pred: dict):
    """After acceptance, direction must equal argmax of probabilities."""
    outcome = _adjudicate_prediction(pred)
    if not isinstance(outcome, StageAccepted):
        return
    nb = outcome.payload["next_bar_prediction"]
    if nb.get("unpredictable"):
        return
    probs = nb.get("probabilities")
    if not isinstance(probs, dict):
        return
    direction = nb.get("direction")
    if direction is None:
        return
    order = ("bullish", "bearish", "neutral")
    max_val = max(probs[k] for k in order)
    expected = next(k for k in order if probs[k] == max_val)
    assert direction == expected, f"direction={direction}, expected={expected}"


# ── P3: unpredictable branch null consistency ────────────────────────────────

@given(pred=_prediction_dict)
@h_settings(max_examples=200)
def test_p3_unpredictable_null_consistency(pred: dict):
    """If unpredictable=true after acceptance, direction and probabilities must be None."""
    outcome = _adjudicate_prediction(pred)
    if not isinstance(outcome, StageAccepted):
        return
    nb = outcome.payload["next_bar_prediction"]
    if nb.get("unpredictable"):
        assert nb.get("direction") is None
        assert nb.get("probabilities") is None


# ── P7: Rejection prediction diagnostics carry next_bar_prediction field_path ─

@given(pred=_prediction_dict)
@h_settings(max_examples=200)
def test_p7_validator_error_prefix(pred: dict):
    """All prediction diagnostics for next_bar_prediction must target next_bar_prediction.*."""
    outcome = _adjudicate_prediction(pred)
    if isinstance(outcome, StageRejected):
        for diag in outcome.diagnostics:
            if diag.kind == "prediction":
                assert diag.field_path is not None
                assert diag.field_path.startswith("next_bar_prediction"), (
                    f"Bad field_path: {diag.field_path}"
                )
