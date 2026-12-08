"""Seam-level behavioral tests for Stage 2 (Trading Decision) adjudication and display helper."""
from __future__ import annotations

import copy
import json
from typing import Any

from pa_agent.ai.adjudicator import (
    Stage2Request,
    StageAccepted,
    StageAdjudicator,
    StageRejected,
    complete_stage2_for_display,
)
from pa_agent.config.settings import ValidationSettings
from pa_agent.data.base import IndicatorBundle, KlineBar, KlineFrame


def _sample_frame(n: int = 5) -> KlineFrame:
    bars = tuple(
        KlineBar(
            seq=i + 1,
            ts_open=1000.0 - i * 60_000.0,
            open=100.0 + (2 - i) * 0.5,
            high=104.0 - i * 0.5,
            low=98.0 + (2 - i) * 0.5,
            close=102.0 + (2 - i) * 0.3,
            volume=10.0,
            closed=True,
        )
        for i in range(n)
    )
    return KlineFrame(
        symbol="XAUUSD",
        timeframe="15m",
        bars=bars,
        indicators=IndicatorBundle(
            ema20=tuple([100.0] * n),
            atr14=tuple([2.0] * n),
        ),
        snapshot_ts_local_ms=10_000_000,
    )


def _valid_stage2_no_order(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "decision": {
            "order_type": "不下单",
            "order_direction": None,
            "entry_price": None,
            "take_profit_price": None,
            "take_profit_price_2": None,
            "stop_loss_price": None,
            "reasoning": "区间中部等待更清晰结构。",
            "diagnosis_confidence": 65,
            "diagnosis_confidence_reasoning": "与阶段一结论一致",
            "trade_confidence": 0,
            "trade_confidence_reasoning": "无入场计划",
            "estimated_win_rate": None,
            "estimated_win_rate_reasoning": None,
            "key_factors": ["区间中部"],
            "watch_points": ["等待边界测试"],
            "risk_assessment": "中性观望",
            "invalidation_condition": None,
        },
        "diagnosis_summary": {
            "cycle_position": "normal_channel",
            "direction": "bullish",
            "key_signals": ["EMA20支撑"],
        },
        "decision_trace": [
            {
                "node_id": "9.0",
                "question": "当前是否存在合格的入场信号棒？",
                "answer": "否",
                "reason": "K1为十字星，无清晰信号棒",
                "bar_range": "K2-K1",
            },
        ],
        "terminal": {
            "node_id": "9.0",
            "outcome": "wait",
            "label": "等待有效信号棒",
        },
        "next_cycle_prediction": {
            "cycle": "normal_channel",
            "direction": "bullish",
            "probabilities": {
                "spike": 5,
                "micro_channel": 5,
                "tight_channel": 10,
                "normal_channel": 40,
                "broad_channel": 15,
                "trending_tr": 10,
                "trading_range": 10,
                "extreme_tr": 5,
            },
            "reasoning": "通道延续概率最高。",
            "unpredictable": False,
            "features_used": ["stage1_diagnosis"],
        },
    }
    payload.update(overrides)
    return payload


class TestSlice1NextBarToggleAndBasicAcceptance:
    """Basic Stage 2 acceptance, non-mutation, and end-to-end include_next_bar_prediction."""

    def test_accepts_valid_stage2_without_next_bar_when_disabled(self) -> None:
        stage1 = {
            "cycle_position": "normal_channel",
            "direction": "bullish",
            "key_signals": ["EMA20支撑"],
        }
        stage1_before = copy.deepcopy(stage1)
        raw = json.dumps(_valid_stage2_no_order(), ensure_ascii=False)

        outcome = StageAdjudicator().adjudicate(
            raw,
            Stage2Request(
                stage1_diagnosis=stage1,
                include_next_bar_prediction=False,
            ),
        )

        assert isinstance(outcome, StageAccepted), outcome
        assert outcome.ok is True
        assert outcome.stage == "stage2"
        assert outcome.attempts == 1
        assert outcome.messages == []
        assert "next_bar_prediction" not in outcome.payload
        assert isinstance(outcome.payload["next_cycle_prediction"], dict)
        assert stage1 == stage1_before

    def test_strips_unsolicited_and_broken_next_bar_when_disabled(self) -> None:
        payload = _valid_stage2_no_order(
            next_bar_prediction={
                "direction": "totally_invalid_direction",
                "probabilities": {"bullish": 1, "bearish": 1, "neutral": 1},
                "unpredictable": False,
                "reasoning": "",
                "features_used": ["bad_feature"],
                "extra_forbidden": 123,
            }
        )
        raw = json.dumps(payload, ensure_ascii=False)

        outcome = StageAdjudicator().adjudicate(
            raw,
            Stage2Request(include_next_bar_prediction=False),
        )

        assert isinstance(outcome, StageAccepted), outcome
        assert "next_bar_prediction" not in outcome.payload

    def test_synthesizes_and_normalizes_next_bar_when_enabled(self) -> None:
        raw_missing = json.dumps(_valid_stage2_no_order(), ensure_ascii=False)
        out_missing = StageAdjudicator().adjudicate(
            raw_missing,
            Stage2Request(include_next_bar_prediction=True),
        )
        assert isinstance(out_missing, StageAccepted), out_missing
        nb = out_missing.payload["next_bar_prediction"]
        assert nb["direction"] == "bullish"
        assert sum(nb["probabilities"].values()) == 100

        payload_with_nb = _valid_stage2_no_order(
            next_bar_prediction={
                "direction": "bearish",  # disagrees with argmax
                "probabilities": {"bullish": 55.4, "bearish": 34.6, "neutral": 10.0},
                "reasoning": "阳线概率更高。",
                "unpredictable": False,
                "features_used": ["kline_features", "kline_features"],
                "extra_key_should_strip": True,
            }
        )
        out_norm = StageAdjudicator().adjudicate(
            json.dumps(payload_with_nb, ensure_ascii=False),
            Stage2Request(include_next_bar_prediction=True),
        )
        assert isinstance(out_norm, StageAccepted), out_norm
        nb2 = out_norm.payload["next_bar_prediction"]
        assert nb2["direction"] == "bullish"
        assert nb2["probabilities"] == {"bullish": 55, "bearish": 35, "neutral": 10}
        assert nb2["features_used"] == ["stage1_diagnosis", "kline_features"]
        assert "extra_key_should_strip" not in nb2

    def test_invalid_next_bar_rejected_when_enabled(self) -> None:
        # All-zero probabilities with unpredictable=False cannot be rescaled -> fails prediction check
        payload = _valid_stage2_no_order(
            next_bar_prediction={
                "direction": "bullish",
                "probabilities": {"bullish": 0, "bearish": 0, "neutral": 0},
                "reasoning": "测试异常概率和。",
                "unpredictable": False,
                "features_used": ["stage1_diagnosis"],
            }
        )
        outcome = StageAdjudicator().adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(include_next_bar_prediction=True),
        )
        assert isinstance(outcome, StageRejected)
        assert outcome.category == "c"
        assert any(
            d.kind == "prediction"
            and d.field_path == "next_bar_prediction.probabilities"
            and d.retryability == "format"
            for d in outcome.diagnostics
        )


class TestSlice2CompleteStage2ForDisplay:
    """Public complete_stage2_for_display helper: legacy completion, toggle strip, non-mutation."""

    def test_fills_missing_predictions_without_mutating_caller_inputs(self) -> None:
        legacy_s2 = {
            "decision": {"order_type": "不下单", "reasoning": "震荡等待"},
            "diagnosis_summary": {"cycle_position": "broad_channel", "direction": "bearish"},
            "decision_trace": [],
            "terminal": {"node_id": "9.0", "outcome": "wait", "label": "等待"},
        }
        stage1 = {"cycle_position": "broad_channel", "direction": "bearish"}
        s2_before = copy.deepcopy(legacy_s2)
        s1_before = copy.deepcopy(stage1)

        completed = complete_stage2_for_display(
            legacy_s2,
            stage1_diagnosis=stage1,
            include_next_bar_prediction=True,
        )

        assert completed is not legacy_s2
        assert legacy_s2 == s2_before
        assert stage1 == s1_before
        assert isinstance(completed["next_bar_prediction"], dict)
        assert completed["next_bar_prediction"]["direction"] == "bearish"
        assert sum(completed["next_bar_prediction"]["probabilities"].values()) == 100
        assert isinstance(completed["next_cycle_prediction"], dict)
        assert completed["next_cycle_prediction"]["cycle"] == "broad_channel"
        assert sum(completed["next_cycle_prediction"]["probabilities"].values()) == 100

    def test_strips_next_bar_when_disabled_and_completes_next_cycle(self) -> None:
        legacy_s2 = {
            "decision": {"order_type": "不下单", "reasoning": "等待"},
            "diagnosis_summary": {"cycle_position": "trading_range", "direction": "neutral"},
            "next_bar_prediction": {
                "direction": "bullish",
                "probabilities": {"bullish": 50, "bearish": 30, "neutral": 20},
                "unpredictable": False,
                "reasoning": "old",
                "features_used": ["stage1_diagnosis"],
            },
        }
        s2_before = copy.deepcopy(legacy_s2)

        completed = complete_stage2_for_display(
            legacy_s2,
            include_next_bar_prediction=False,
        )

        assert legacy_s2 == s2_before
        assert "next_bar_prediction" not in completed
        assert isinstance(completed["next_cycle_prediction"], dict)
        assert completed["next_cycle_prediction"]["cycle"] == "trading_range"

    def test_falls_back_to_stage1_diagnosis_when_summary_missing(self) -> None:
        legacy_s2 = {"decision": {"order_type": "不下单"}}
        completed = complete_stage2_for_display(
            legacy_s2,
            stage1_diagnosis={"cycle_position": "spike", "direction": "bullish"},
            include_next_bar_prediction=True,
        )
        assert completed["next_bar_prediction"]["direction"] == "bullish"
        assert completed["next_cycle_prediction"]["cycle"] == "spike"


class TestSlice3StructuralAndAliasNormalization:
    """Structural unwrapping, enum aliases, trace normalization, and prediction repairs."""

    def test_unwraps_scalar_wait_decision_and_hoists_root_fields(self) -> None:
        payload = {
            "decision": "wait",
            "decision_trace": [
                {
                    "node": "§6.1",
                    "question": "是否满足区间态？",
                    "answer": "是",
                    "reason": "上沿60857测试≥2次",
                },
                {
                    "node": "§9.0P",
                    "question": "AIS下做空限价是否可行？",
                    "answer": "否",
                    "reason": "结构止损过窄",
                },
                {
                    "node": "§14 禁止项扫描",
                    "question": "是否触犯禁止行为？",
                    "answer": "否",
                    "reason": "未触犯",
                },
            ],
            "reasoning": "direction=neutral且AIS下，当前无合格空头方案，等待更明确信号。",
            "key_factors": ["K1站上EMA20", "AIS仍在"],
            "risk_assessment": "方向矛盾，强行入场风险较高。",
            "watch_points": ["K0若为空头趋势棒则重新评估"],
            "terminal": {"outcome": "wait", "node_id": "9.0P"},
        }
        stage1 = {
            "cycle_position": "trending_tr",
            "direction": "neutral",
            "diagnosis_confidence": 62,
        }
        outcome = StageAdjudicator().adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(stage1_diagnosis=stage1, include_next_bar_prediction=False),
        )
        assert isinstance(outcome, StageAccepted), outcome
        dec = outcome.payload["decision"]
        assert dec["order_type"] == "不下单"
        assert "direction=neutral" in dec["reasoning"]
        assert dec["key_factors"] == ["K1站上EMA20", "AIS仍在"]
        assert dec["entry_price"] is None
        assert outcome.payload["decision_trace"][-1]["node_id"] == "14.1"
        assert "next_bar_prediction" not in outcome.payload

    def test_hoists_nested_terminal_and_misplaced_diagnosis_summary_fields(self) -> None:
        payload = _valid_stage2_no_order()
        payload["decision"]["terminal"] = payload.pop("terminal")
        payload["decision"].pop("estimated_win_rate_reasoning", None)
        payload["diagnosis_summary"] = {
            "cycle_position": "spike",
            "direction": "bearish",
            "estimated_win_rate_reasoning": "双顶结构偏空，胜率约60%。",
        }
        payload["next_cycle_prediction"] = {
            "current_cycle": "spike",
            "predicted_next_cycle": "broad_channel",
            "direction": "bearish",
            "confidence": 60,
            "reasoning": "可能进入宽通道。",
            "probabilities": {
                "spike": 3,
                "micro_channel": 5,
                "tight_channel": 8,
                "normal_channel": 20,
                "broad_channel": 35,
                "trending_tr": 15,
                "trading_range": 10,
                "extreme_tr": 4,
            },
            "features_used": ["stage1_diagnosis", "kline_features"],
        }
        stage1 = {
            "cycle_position": "spike",
            "direction": "bearish",
            "key_signals": ["AIS确认"],
            "diagnosis_confidence": 72,
        }
        outcome = StageAdjudicator().adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(stage1_diagnosis=stage1, include_next_bar_prediction=False),
        )
        assert isinstance(outcome, StageAccepted), outcome
        assert outcome.payload["terminal"]["outcome"] == "wait"
        assert outcome.payload["diagnosis_summary"]["key_signals"] == ["AIS确认"]
        assert "estimated_win_rate_reasoning" not in outcome.payload["diagnosis_summary"]
        assert "current_cycle" not in outcome.payload["next_cycle_prediction"]
        assert outcome.payload["next_cycle_prediction"]["cycle"] == "broad_channel"

    def test_normalizes_bar_analysis_enum_annotations_and_second_entry_null(self) -> None:
        payload = _valid_stage2_no_order(
            bar_analysis={
                "always_in": "AIL (失效中)",
                "last_closed_bar": "K1",
                "bar_type": "outside_bull（沿用阶段一bar_analysis.bar_type）",
                "signal_bar": {
                    "bar": "K2",
                    "quality": "moderate（中等信号）",
                    "pattern": "no_signal",
                    "reason": "",
                },
                "entry_bar": {
                    "bar": "K1",
                    "strength": "pending",
                    "follow_through": False,
                    "still_valid": False,
                    "freshness": "invalid（K1突破K2 low后反向，信号失效）",
                },
                "second_entry": {"is_second_entry": False, "type": None},
            }
        )
        stage1 = {
            "cycle_position": "normal_channel",
            "direction": "bullish",
            "bar_analysis": {"bar_type": "outside_bull"},
        }
        outcome = StageAdjudicator().adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(stage1_diagnosis=stage1, include_next_bar_prediction=False),
        )
        assert isinstance(outcome, StageAccepted), outcome
        ba = outcome.payload["bar_analysis"]
        assert ba["always_in"] == "neutral"
        assert ba["bar_type"] == "outside_bull"
        assert ba["signal_bar"]["quality"] == "medium"
        assert ba["signal_bar"]["pattern"] == "none"
        assert ba["signal_bar"]["reason"]
        assert ba["entry_bar"]["strength"] == "not_triggered"
        assert ba["entry_bar"]["freshness"] == "pending"
        assert ba["second_entry"]["type"] == "none"

    def test_normalizes_english_no_order_and_openclaw_trade_aliases(self) -> None:
        # Case A: English order_type=no_order + primary shorthand in next_cycle
        payload_no = _valid_stage2_no_order()
        payload_no["decision"]["order_type"] = "no_order"
        payload_no["next_cycle_prediction"] = {
            "primary": "trading_range",
            "primary_probability": 30,
            "direction": "neutral",
            "reasoning": "可能进入区间",
            "probabilities": {
                "spike": 2,
                "micro_channel": 3,
                "tight_channel": 5,
                "normal_channel": 10,
                "broad_channel": 25,
                "trending_tr": 20,
                "trading_range": 30,
                "extreme_tr": 5,
            },
        }
        out_no = StageAdjudicator().adjudicate(
            json.dumps(payload_no, ensure_ascii=False),
            Stage2Request(include_next_bar_prediction=False),
        )
        assert isinstance(out_no, StageAccepted), out_no
        assert out_no.payload["decision"]["order_type"] == "不下单"
        assert out_no.payload["next_cycle_prediction"]["cycle"] == "trading_range"

        # Case B: OpenClaw English direction + breakout_entry outcome + limit_order_pending
        frame = KlineFrame(
            symbol="XAUUSD",
            timeframe="5m",
            bars=(
                KlineBar(seq=1, ts_open=1.0, open=101.0, high=104.0, low=100.0, close=103.0, volume=1, closed=True),
                KlineBar(seq=2, ts_open=0.0, open=100.0, high=102.0, low=98.0, close=101.0, volume=1, closed=True),
            ),
            indicators=IndicatorBundle(ema20=(100.0, 100.0), atr14=(2.0, 2.0)),
            snapshot_ts_local_ms=1,
        )
        payload_trade = {
            "decision": {
                "order_type": "breakout",
                "order_direction": "bearish",
                "entry_price": 99.9,
                "take_profit_price": 93.0,
                "take_profit_price_2": 88.0,
                "stop_loss_price": 104.1,
                "entry_basis_bar": "K1",
                "entry_basis_extreme": "low",
                "entry_rule": "K1低点下方1跳动",
                "reasoning": "顺势空头突破",
                "diagnosis_confidence": 70,
                "diagnosis_confidence_reasoning": "t",
                "trade_confidence": 60,
                "trade_confidence_reasoning": "t",
                "estimated_win_rate": 60,
                "estimated_win_rate_reasoning": "t",
                "key_factors": [],
                "watch_points": [],
                "risk_assessment": "t",
                "invalidation_condition": "t",
            },
            "diagnosis_summary": {
                "cycle_position": "normal_channel",
                "direction": "bearish",
                "key_signals": [],
            },
            "bar_analysis": {
                "always_in": "short",
                "last_closed_bar": "K1",
                "bar_type": "trend_bear",
                "signal_bar": {"bar": "K2", "quality": "strong", "pattern": "L1", "reason": "t"},
                "entry_bar": {
                    "strength": "pending",
                    "follow_through": False,
                    "still_valid": True,
                    "freshness": "limit_order_pending",
                },
            },
            "decision_trace": [
                {"node_id": "10.3", "question": "交易者方程是否通过？", "answer": "是", "reason": "RR>1", "bar_range": "K2-K1"},
                {"node_id": "11.4", "question": "突破入场？", "answer": "是", "reason": "空头延续", "bar_range": "K2-K1"},
            ],
            "terminal": {"node_id": "11.4", "outcome": "breakout_entry", "label": "突破空"},
        }
        out_trade = StageAdjudicator().adjudicate(
            json.dumps(payload_trade, ensure_ascii=False),
            Stage2Request(
                decision_stance="extreme_aggressive",
                kline_frame=frame,
                include_next_bar_prediction=False,
            ),
        )
        assert isinstance(out_trade, StageAccepted), out_trade
        assert out_trade.payload["decision"]["order_type"] == "突破单"
        assert out_trade.payload["decision"]["order_direction"] == "做空"
        assert out_trade.payload["terminal"]["outcome"] == "trade"
        assert out_trade.payload["bar_analysis"]["entry_bar"]["freshness"] == "pending"

    def test_truncates_verbose_decision_reasoning_and_repairs_next_bar_variants(self) -> None:
        # Shorthand 阴线 + singular probability + verbose reasoning > 280 chars
        payload = _valid_stage2_no_order(
            next_bar_prediction={
                "direction": "阴线",
                "probability": 60,
                "reasoning": "x" * 2000,
            }
        )
        payload["decision"]["reasoning"] = "长" * 400
        out = StageAdjudicator().adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(include_next_bar_prediction=True),
        )
        assert isinstance(out, StageAccepted), out
        assert len(out.payload["decision"]["reasoning"]) == 280
        assert out.payload["decision"]["reasoning"].endswith("…")
        nb = out.payload["next_bar_prediction"]
        assert nb["direction"] == "bearish"
        assert nb["probabilities"]["bearish"] == 60
        assert sum(nb["probabilities"].values()) == 100
        assert len(nb["reasoning"]) == 1500
        assert nb["reasoning"].endswith("…")

        # Alien next_bar_prediction discarded and re-synthesized; unpredictable=True nulls fields
        payload_alien = _valid_stage2_no_order(
            next_bar_prediction={"totally_alien_key": "weird"}
        )
        out_alien = StageAdjudicator().adjudicate(
            json.dumps(payload_alien, ensure_ascii=False),
            Stage2Request(include_next_bar_prediction=True),
        )
        assert isinstance(out_alien, StageAccepted), out_alien
        assert out_alien.payload["next_bar_prediction"]["direction"] == "bullish"

        payload_unpred = _valid_stage2_no_order(
            next_bar_prediction={
                "direction": "bullish",
                "probabilities": {"bullish": 60, "bearish": 30, "neutral": 10},
                "reasoning": "数据不足，无法预测",
                "unpredictable": True,
                "features_used": ["stage1_diagnosis"],
            }
        )
        out_unpred = StageAdjudicator().adjudicate(
            json.dumps(payload_unpred, ensure_ascii=False),
            Stage2Request(include_next_bar_prediction=True),
        )
        assert isinstance(out_unpred, StageAccepted), out_unpred
        assert out_unpred.payload["next_bar_prediction"]["direction"] is None
        assert out_unpred.payload["next_bar_prediction"]["probabilities"] is None

        # Tied probabilities: respects model choice if tied, else literal order bullish > bearish > neutral
        payload_tie = _valid_stage2_no_order(
            next_bar_prediction={
                "direction": "neutral",
                "probabilities": {"bullish": 40, "bearish": 40, "neutral": 20},
                "reasoning": "平局测试",
                "unpredictable": False,
                "features_used": ["stage1_diagnosis"],
            }
        )
        out_tie = StageAdjudicator().adjudicate(
            json.dumps(payload_tie, ensure_ascii=False),
            Stage2Request(include_next_bar_prediction=True),
        )
        assert isinstance(out_tie, StageAccepted), out_tie
        assert out_tie.payload["next_bar_prediction"]["direction"] == "bullish"

    def test_normalizes_decision_trace_answers_bar_ranges_and_canonical_questions(self) -> None:
        payload = _valid_stage2_no_order(
            decision_trace=[
                {
                    "node_id": "4.2",
                    "question": "通道方向是否为下跌？",
                    "answer": "下跌",
                    "reason": "LL+LH",
                    "bar_range": "K1-K4",
                },
                {
                    "node_id": "6.2",
                    "question": "区间类型？",
                    "answer": "趋势型交易区间",
                    "reason": "EMA下倾",
                    "bar_range": "K25-K1",
                },
                {
                    "node_id": "6.3",
                    "question": "当前价格是否在区间边界？",
                    "answer": "是，在下边界",
                    "reason": "K10后近下边界",
                    "bar_range": "K5-K1",
                },
                {
                    "node_id": "9.2",
                    "question": "信号方向？",
                    "answer": "部分",
                    "reason": "方向部分一致",
                    "bar_range": "K1",
                },
                {
                    "node_id": "9.5",
                    "question": "是否有跟随？",
                    "answer": "待定",
                    "reason": "尚需确认",
                    "bar_range": "K1",
                },
                {
                    "node_id": "10.1",
                    "question": "是否能明确止损？",
                    "answer": "不适用",
                    "reason": "无交易计划",
                    "skipped": True,
                    "bar_range": None,
                },
                {
                    "node_id": "14",
                    "question": "禁止行为清单扫描",
                    "answer": "无交易计划，不存在触犯",
                    "reason": "未触发入场",
                    "skipped": True,
                    "bar_range": "全局",
                },
            ],
            terminal={"node_id": "9.5", "outcome": "wait", "label": "等待"},
        )
        outcome = StageAdjudicator(
            ValidationSettings(normalization_mode="lenient")
        ).adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(include_next_bar_prediction=False),
        )
        assert isinstance(outcome, StageAccepted), outcome
        by_id = {t["node_id"]: t for t in outcome.payload["decision_trace"]}
        assert by_id["4.2"]["question"] == "通道方向是上涨还是下跌？"
        assert by_id["4.2"]["answer"] == "是"
        assert by_id["4.2"]["branch"] == "bearish"
        assert by_id["4.2"]["bar_range"] == "K4-K1"
        assert by_id["6.2"]["branch"] == "trending_tr"
        assert by_id["6.3"]["branch"] == "lower"
        assert by_id["6.3"]["bar_range"] == "K10-K1"  # expanded for K10 in reason
        assert by_id["9.2"]["answer"] == "中性"
        assert by_id["9.5"]["answer"] == "等待"
        assert by_id["10.1"]["bar_range"] == "不适用"
        assert "14.1" in by_id
        assert by_id["14.1"]["answer"] == "否"


def _trade_frame() -> KlineFrame:
    return KlineFrame(
        symbol="XAUUSD",
        timeframe="5m",
        bars=(
            KlineBar(seq=1, ts_open=1.0, open=101.0, high=104.0, low=100.0, close=103.0, volume=1, closed=True),
            KlineBar(seq=2, ts_open=0.0, open=100.0, high=102.0, low=98.0, close=101.0, volume=1, closed=True),
        ),
        indicators=IndicatorBundle(ema20=(100.0, 100.0), atr14=(2.0, 2.0)),
        snapshot_ts_local_ms=10_000_000,
    )


def _valid_stage2_trade(**decision_overrides: Any) -> dict[str, Any]:
    decision: dict[str, Any] = {
        "order_type": "突破单",
        "order_direction": "做多",
        "entry_price": 103.0,
        "take_profit_price": 107.0,
        "take_profit_price_2": 112.0,
        "stop_loss_price": 100.0,
        "reasoning": "顺势H1突破做多",
        "diagnosis_confidence": 65,
        "diagnosis_confidence_reasoning": "与阶段一一致",
        "trade_confidence": 60,
        "trade_confidence_reasoning": "结构完整",
        "estimated_win_rate": 60,
        "estimated_win_rate_reasoning": "顺势突破",
        "key_factors": ["H1"],
        "watch_points": ["K1高点"],
        "risk_assessment": "止损清晰",
        "invalidation_condition": "跌破K2低点",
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
            "key_signals": ["H1"],
        },
        "bar_analysis": {
            "always_in": "long",
            "last_closed_bar": "K1",
            "bar_type": "trend_bull",
            "signal_bar": {
                "bar": "K2",
                "quality": "strong",
                "pattern": "H1",
                "reason": "阳线信号棒",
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
                "node_id": "9.0",
                "question": "当前是否存在合格的入场信号棒？",
                "answer": "是",
                "reason": "K2阳线信号棒合格",
                "bar_range": "K2",
            },
            {
                "node_id": "10.1",
                "question": "是否能明确止损？",
                "answer": "是",
                "reason": "止损设于100.0",
                "bar_range": "K2-K1",
            },
            {
                "node_id": "10.2",
                "question": "止损是否过大？",
                "answer": "否",
                "reason": "风险3点适中",
                "bar_range": "K2-K1",
            },
            {
                "node_id": "10.3",
                "question": "交易者方程是否通过？",
                "answer": "是",
                "reason": "entry=103.0 stop=100.0 tp=107.0 RR=1.33 胜率60%通过",
                "bar_range": "K2-K1",
            },
            {
                "node_id": "11.1",
                "question": "是否属于强趋势？",
                "answer": "是",
                "reason": "趋势通道突破",
                "bar_range": "K2-K1",
            },
        ],
        "terminal": {"node_id": "11.1", "outcome": "trade", "label": "突破做多"},
        "next_cycle_prediction": {
            "cycle": "normal_channel",
            "direction": "bullish",
            "probabilities": {
                "spike": 5,
                "micro_channel": 5,
                "tight_channel": 10,
                "normal_channel": 40,
                "broad_channel": 15,
                "trending_tr": 10,
                "trading_range": 10,
                "extreme_tr": 5,
            },
            "reasoning": "通道延续概率最高。",
            "unpredictable": False,
            "features_used": ["stage1_diagnosis"],
        },
    }


class TestSlice4TradeNormalizationAndInvariants:
    """Trade-metrics coercion, planned-limit upgrade ordering, node 2.3 auto-inject, continuity."""

    def test_accepts_grounded_breakout_trade_and_snaps_entry_above_basis_high(self) -> None:
        payload = _valid_stage2_trade(entry_price=101.5)  # inside K2 high=102.0
        outcome = StageAdjudicator().adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(
                decision_stance="aggressive",
                kline_frame=_trade_frame(),
                include_next_bar_prediction=False,
            ),
        )
        assert isinstance(outcome, StageAccepted), outcome
        assert outcome.payload["decision"]["order_type"] == "突破单"
        assert outcome.payload["decision"]["entry_price"] > 102.0

    def test_coerces_bad_rr_after_breakout_snap_to_no_order_and_updates_10_3(self) -> None:
        frame = KlineFrame(
            symbol="XAUUSD",
            timeframe="1h",
            bars=(
                KlineBar(seq=1, ts_open=1.0, open=10.80, high=10.83, low=10.66, close=10.72, volume=1, closed=True),
                KlineBar(seq=2, ts_open=0.0, open=10.71, high=10.71, low=10.67, close=10.68, volume=1, closed=True),
            ),
            indicators=IndicatorBundle(ema20=(10.86, 10.86), atr14=(0.08, 0.08)),
            snapshot_ts_local_ms=1,
        )
        payload = _valid_stage2_trade(
            order_direction="做空",
            order_type="突破单",
            entry_price=10.72,
            entry_basis_bar="K2",
            entry_basis_extreme="low",
            entry_rule="K2 low - 1 tick",
            take_profit_price=10.50,
            take_profit_price_2=10.30,
            stop_loss_price=10.84,
            estimated_win_rate=50,
        )
        outcome = StageAdjudicator().adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(
                decision_stance="extreme_aggressive",
                kline_frame=frame,
                include_next_bar_prediction=False,
            ),
        )
        assert isinstance(outcome, StageAccepted), outcome
        assert outcome.payload["decision"]["order_type"] == "不下单"
        assert outcome.payload["decision"]["entry_price"] is None
        node_103 = next(n for n in outcome.payload["decision_trace"] if n["node_id"] == "10.3")
        assert node_103["answer"] == "否"
        assert outcome.payload["terminal"]["node_id"] == "10.3"
        assert outcome.payload["terminal"]["outcome"] == "reject"

    def test_coerces_10_3_no_and_lite_contract_marker_never_bypasses_metrics(self) -> None:
        # 10.3=否 + §14=是 with leftover prices -> coerced to 不下单, terminal=10.3
        payload_103 = _valid_stage2_trade()
        payload_103["decision_trace"] = [
            {
                "node_id": "10.3",
                "question": "交易者方程是否通过？",
                "answer": "否",
                "reason": "RR 0.86:1，方程不通过",
                "bar_range": "K1",
            },
            {
                "node_id": "14.0",
                "question": "是否违反禁止行为清单？",
                "answer": "是",
                "reason": "方程不通过仍强行交易",
                "bar_range": "不适用",
            },
        ]
        payload_103["terminal"] = {"node_id": "14.0", "outcome": "reject", "label": "禁止行为"}
        out_103 = StageAdjudicator().adjudicate(
            json.dumps(payload_103, ensure_ascii=False),
            Stage2Request(include_next_bar_prediction=False),
        )
        assert isinstance(out_103, StageAccepted), out_103
        assert out_103.payload["decision"]["order_type"] == "不下单"
        assert out_103.payload["decision"]["entry_price"] is None
        assert out_103.payload["terminal"]["node_id"] == "10.3"

        # analysis_contract='lite_contract' does not bypass trade metrics
        payload_lite = _valid_stage2_trade(
            order_type="限价单",
            entry_price=4048.7,
            stop_loss_price=4045.4,
            take_profit_price=4050.0,  # sub-1R
            take_profit_price_2=4055.0,
            estimated_win_rate=None,
            entry_basis_bar=None,
            entry_basis_extreme=None,
            entry_rule=None,
        )
        payload_lite["analysis_contract"] = "lite_contract"
        out_lite = StageAdjudicator().adjudicate(
            json.dumps(payload_lite, ensure_ascii=False),
            Stage2Request(include_next_bar_prediction=False),
        )
        assert isinstance(out_lite, StageAccepted), out_lite
        assert out_lite.payload["decision"]["order_type"] == "不下单"
        assert out_lite.payload["terminal"]["outcome"] == "reject"

    def test_repairs_trade_terminal_14_and_denial_phrase_section14_does_not_cancel(self) -> None:
        payload = _valid_stage2_trade(
            order_type="限价单",
            order_direction="做空",
            entry_price=100.0,
            take_profit_price=90.0,
            take_profit_price_2=84.0,
            stop_loss_price=107.0,
            estimated_win_rate=55,
            entry_basis_bar=None,
            entry_basis_extreme=None,
            entry_rule=None,
        )
        payload["bar_analysis"] = {
            "always_in": "short",
            "last_closed_bar": "K1",
            "bar_type": "doji",
            "signal_bar": {"bar": None, "quality": "invalid", "pattern": "none", "reason": "计划型限价"},
            "entry_bar": {"bar": None, "strength": "not_triggered", "follow_through": "pending", "freshness": "pending"},
        }
        payload["decision_trace"].append(
            {
                "node_id": "14.1",
                "question": "是否触犯禁止行为？",
                "answer": "是",  # AI misuse, but reason explicitly denies violation
                "reason": "扫描完成，未触犯任何禁止项",
                "bar_range": "K2-K1",
            }
        )
        payload["terminal"] = {"node_id": "14.1", "outcome": "trade", "label": "限价做空"}
        out = StageAdjudicator().adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(include_next_bar_prediction=False),
        )
        assert isinstance(out, StageAccepted), out
        assert out.payload["decision"]["order_type"] == "限价单"
        assert out.payload["terminal"]["node_id"] == "11.1"
        assert out.payload["terminal"]["outcome"] == "trade"

    def test_planned_limit_trace_upgrades_run_strictly_before_trade_metrics_coercion(self) -> None:
        """Even when trade metrics coerce a planned limit to 不下单, §9.0P & §9.0 already upgraded."""
        payload = _valid_stage2_trade(
            order_type="限价单",
            order_direction="做空",
            entry_price=104.5,
            take_profit_price=104.0,  # sub-1R -> trade_metrics will coerce to 不下单
            take_profit_price_2=103.0,
            stop_loss_price=106.0,
            estimated_win_rate=50,
            entry_basis_bar=None,
            entry_basis_extreme=None,
            entry_rule="区间上边界挂空",
        )
        payload["bar_analysis"] = {
            "always_in": "short",
            "last_closed_bar": "K1",
            "bar_type": "doji",
            "signal_bar": {
                "bar": None,
                "quality": "invalid",
                "pattern": "tr_boundary",
                "reason": "计划型限价单",
            },
            "entry_bar": {
                "bar": None,
                "strength": "not_triggered",
                "follow_through": "pending",
                "still_valid": True,
                "freshness": "pending",
            },
        }
        payload["decision_trace"] = [
            {
                "node_id": "9.0",
                "question": "信号棒是否合格？",
                "answer": "否",
                "reason": "尚无独立信号棒",
                "bar_range": "K2-K1",
            },
            {
                "node_id": "10.3",
                "question": "交易者方程是否通过？",
                "answer": "是",
                "reason": "104.5/106/104",
                "bar_range": "K2-K1",
            },
        ]
        payload["terminal"] = {"node_id": "10.3", "outcome": "trade", "label": "限价空"}

        outcome = StageAdjudicator().adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(decision_stance="balanced", include_next_bar_prediction=False),
        )
        assert isinstance(outcome, StageAccepted), outcome
        # Trade metrics coerced the order to 不下单...
        assert outcome.payload["decision"]["order_type"] == "不下单"
        # ...AND planned-limit upgrades had ALREADY run before coercion!
        by_id = {n["node_id"]: n for n in outcome.payload["decision_trace"]}
        assert "9.0P" in by_id
        assert by_id["9.0P"]["answer"] == "是"
        assert by_id["9.0"]["answer"] == "是"

    def test_accepts_planned_limit_variants_and_fixes_market_order_and_signal_bar_chain(self) -> None:
        # Pending limit without signal bar (invalid + tr_boundary)
        payload_pl = _valid_stage2_trade(
            order_type="限价单",
            order_direction="做空",
            entry_price=105.0,
            take_profit_price=101.0,
            take_profit_price_2=98.0,
            stop_loss_price=108.0,
            estimated_win_rate=55,
            entry_basis_bar=None,
            entry_basis_extreme=None,
            entry_rule="区间上边界反弹挂空",
        )
        payload_pl["bar_analysis"] = {
            "always_in": "short",
            "last_closed_bar": "K1",
            "bar_type": "trend_bear",
            "signal_bar": {"bar": None, "quality": "invalid", "pattern": "tr_boundary", "reason": "计划型限价"},
            "entry_bar": {"bar": None, "strength": "not_triggered", "follow_through": "pending", "still_valid": True, "freshness": "pending"},
        }
        payload_pl["decision_trace"][0] = {
            "node_id": "9.0",
            "question": "当前是否存在合格的入场信号棒？",
            "answer": "否",
            "reason": "无合格信号棒，走背景限价路径",
            "bar_range": "K2-K1",
        }
        out_pl = StageAdjudicator().adjudicate(
            json.dumps(payload_pl, ensure_ascii=False),
            Stage2Request(decision_stance="balanced", kline_frame=_trade_frame(), include_next_bar_prediction=False),
        )
        assert isinstance(out_pl, StageAccepted), out_pl
        assert out_pl.payload["decision"]["order_type"] == "限价单"

        # Market order with pending entry_bar auto-fills entry_bar.bar = K1
        payload_mkt = _valid_stage2_trade(
            order_type="市价单",
            entry_price=103.0,
            take_profit_price=107.0,
            take_profit_price_2=112.0,
            stop_loss_price=100.0,
            entry_basis_bar=None,
            entry_basis_extreme=None,
            entry_rule=None,
        )
        payload_mkt["bar_analysis"]["entry_bar"] = {
            "bar": None,
            "strength": "not_triggered",
            "follow_through": "pending",
            "still_valid": True,
            "freshness": "pending",
        }
        out_mkt = StageAdjudicator().adjudicate(
            json.dumps(payload_mkt, ensure_ascii=False),
            Stage2Request(decision_stance="aggressive", kline_frame=_trade_frame(), include_next_bar_prediction=False),
        )
        assert isinstance(out_mkt, StageAccepted), out_mkt
        assert out_mkt.payload["bar_analysis"]["entry_bar"]["bar"] == "K1"

        # Signal bar same seq as entry bar bumped older (K1 -> K2)
        payload_bump = _valid_stage2_trade(
            order_type="突破单",
            order_direction="做多",
            entry_price=103.0,
            take_profit_price=107.0,
            take_profit_price_2=112.0,
            stop_loss_price=100.0,
            entry_basis_bar="K2",
            entry_basis_extreme="high",
            entry_rule="K2 high + 1 tick",
        )
        payload_bump["bar_analysis"]["signal_bar"]["bar"] = "K1"
        payload_bump["bar_analysis"]["entry_bar"]["bar"] = "K1"
        out_bump = StageAdjudicator().adjudicate(
            json.dumps(payload_bump, ensure_ascii=False),
            Stage2Request(decision_stance="aggressive", kline_frame=_trade_frame(), include_next_bar_prediction=False),
        )
        assert isinstance(out_bump, StageAccepted), out_bump
        assert out_bump.payload["bar_analysis"]["signal_bar"]["bar"] == "K2"

        # Stale entry bar normalized to pending in lenient mode
        payload_stale = _valid_stage2_trade()
        payload_stale["bar_analysis"]["entry_bar"]["freshness"] = "stale"
        out_stale = StageAdjudicator(ValidationSettings(normalization_mode="lenient")).adjudicate(
            json.dumps(payload_stale, ensure_ascii=False),
            Stage2Request(decision_stance="aggressive", kline_frame=_trade_frame(), include_next_bar_prediction=False),
        )
        assert isinstance(out_stale, StageAccepted), out_stale
        assert out_stale.payload["bar_analysis"]["entry_bar"]["freshness"] == "pending"

    def test_auto_injects_direction_override_node_23_during_normalization(self) -> None:
        """Node 2.3 auto-injection happens in Normalize even when coherence checks are off/on."""
        stage1 = {
            "cycle_position": "normal_channel",
            "direction": "bullish",
            "key_signals": [],
        }
        payload = _valid_stage2_trade(
            order_type="限价单",
            order_direction="做空",
            entry_price=105.0,
            take_profit_price=100.0,
            take_profit_price_2=96.0,
            stop_loss_price=108.0,
            estimated_win_rate=55,
            entry_basis_bar=None,
            entry_basis_extreme=None,
            entry_rule=None,
        )
        payload["diagnosis_summary"]["direction"] = "bullish"
        payload["bar_analysis"]["entry_bar"] = {
            "bar": None,
            "strength": "not_triggered",
            "follow_through": "pending",
            "still_valid": True,
            "freshness": "pending",
        }
        outcome = StageAdjudicator(
            ValidationSettings(
                normalization_mode="lenient",
                stage2_coherence_checks=True,
                trace_semantic_checks=True,
            )
        ).adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(
                stage1_diagnosis=stage1,
                kline_frame=_trade_frame(),
                decision_stance="aggressive",
                include_next_bar_prediction=False,
            ),
        )
        assert isinstance(outcome, StageAccepted), outcome
        trace = outcome.payload["decision_trace"]
        assert trace[0]["node_id"] == "2.3"
        assert trace[0]["branch"] == "bearish"
        assert trace[0]["_auto_injected"] is True
        assert "injected_direction_override_node_23" in outcome.repairs

    def test_next_cycle_prediction_does_not_hard_block_opposite_order(self) -> None:
        payload = _valid_stage2_trade(
            order_type="限价单",
            order_direction="做多",
            entry_price=101.0,
            take_profit_price=105.0,
            take_profit_price_2=109.0,
            stop_loss_price=98.0,
            estimated_win_rate=55,
            entry_basis_bar=None,
            entry_basis_extreme=None,
            entry_rule=None,
        )
        payload["bar_analysis"]["entry_bar"] = {
            "bar": None,
            "strength": "not_triggered",
            "follow_through": "pending",
            "still_valid": True,
            "freshness": "pending",
        }
        payload["next_cycle_prediction"]["direction"] = "bearish"
        outcome = StageAdjudicator().adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(decision_stance="aggressive", include_next_bar_prediction=False),
        )
        assert isinstance(outcome, StageAccepted), outcome
        assert outcome.payload["decision"]["order_type"] == "限价单"
        assert outcome.payload["decision"]["order_direction"] == "做多"

    def test_continuity_guard_blocks_same_structure_flip_within_cooldown_and_caps_reasoning(self) -> None:
        """Continuity guard runs inside Normalize and reasoning remains <= 280 chars."""
        frame = _trade_frame()
        prev_record = {
            "symbol": "XAUUSD",
            "timeframe": "5m",
            "record_time": "1970-01-01T02:46:40+00:00",  # close to snapshot_ts_local_ms=10_000_000
            "stage2_decision": {
                "order_type": "限价单",
                "order_direction": "做空",
                "entry_price": 101.0,
                "stop_loss_price": 106.0,
                "take_profit_price": 97.0,
            },
        }
        stage1 = {
            "cycle_position": "trading_range",
            "direction": "neutral",
            "gate_trace": [
                {"node_id": "2.4", "answer": "否", "branch": None, "reason": "非Always In", "bar_range": "K2-K1"}
            ],
        }
        payload = _valid_stage2_trade(
            order_type="限价单",
            order_direction="做多",
            entry_price=101.0,
            take_profit_price=105.0,
            take_profit_price_2=109.0,
            stop_loss_price=98.0,
            estimated_win_rate=55,
            entry_basis_bar=None,
            entry_basis_extreme=None,
            entry_rule=None,
            reasoning="原计划推理" * 50,
        )
        payload["bar_analysis"]["entry_bar"] = {
            "bar": None,
            "strength": "not_triggered",
            "follow_through": "pending",
            "still_valid": True,
            "freshness": "pending",
        }
        outcome = StageAdjudicator().adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(
                stage1_diagnosis=stage1,
                kline_frame=frame,
                decision_stance="aggressive",
                include_next_bar_prediction=False,
                previous_record=prev_record,
                structure_flip_cooldown_bars=3,
            ),
        )
        assert isinstance(outcome, StageAccepted), outcome
        assert outcome.payload["decision"]["order_type"] == "不下单"
        assert outcome.payload["terminal"]["node_id"] == "continuity"
        assert len(outcome.payload["decision"]["reasoning"]) <= 280


class TestSlice5ReadOnlyRulesAndStructuredDiagnostics:
    """Strictly read-only Stage 2 rules, accurate retryability, zero string-prefix encoding."""

    def test_missing_required_fields_rejected_as_category_b_format_retryable(self) -> None:
        raw = json.dumps({"decision": {"order_type": "不下单"}}, ensure_ascii=False)
        outcome = StageAdjudicator().adjudicate(
            raw,
            Stage2Request(include_next_bar_prediction=False),
        )
        assert isinstance(outcome, StageRejected)
        assert outcome.category == "b"
        assert outcome.partial_record_reason == "stage2_b"
        assert all(d.missing and d.kind == "missing_field" and d.retryability == "format" for d in outcome.diagnostics)
        missing_names = {d.field_path for d in outcome.diagnostics}
        assert "decision_trace" in missing_names
        assert "terminal" in missing_names
        assert "next_bar_prediction" not in missing_names

    def test_signal_chain_rejects_strong_signal_without_bar_and_bad_freshness(self) -> None:
        payload = _valid_stage2_trade()
        payload["bar_analysis"]["signal_bar"]["bar"] = None
        payload["bar_analysis"]["signal_bar"]["quality"] = "strong"
        payload["bar_analysis"]["entry_bar"] = {
            "bar": None,
            "strength": "not_triggered",
            "follow_through": "pending",
            "still_valid": True,
            "freshness": "pending",
        }
        outcome = StageAdjudicator().adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(
                decision_stance="aggressive",
                kline_frame=_trade_frame(),
                include_next_bar_prediction=False,
            ),
        )
        assert isinstance(outcome, StageRejected)
        assert outcome.category == "c"
        sig_diags = [d for d in outcome.diagnostics if d.kind == "signal_chain"]
        assert sig_diags
        assert all(d.retryability == "semantic" for d in sig_diags)
        assert all(not d.detail.startswith("signal_chain:") for d in sig_diags)
        exc = outcome.to_record_exception()
        assert any("signal_chain:" in tok for tok in exc["invalid_fields"])

    def test_signal_chain_strict_mode_checks_weak_signal_and_no_follow_through(self) -> None:
        payload = _valid_stage2_trade(trade_confidence=60)
        payload["decision"]["reasoning"] = "做多"
        payload["decision"]["trade_confidence_reasoning"] = "有信心"
        payload["decision"]["risk_assessment"] = "正常"
        payload["decision_trace"] = [
            {
                "node_id": "9.0",
                "question": "当前是否存在合格的入场信号棒？",
                "answer": "是",
                "reason": "K2存在信号棒",
                "bar_range": "K2",
            },
            {
                "node_id": "10.3",
                "question": "交易者方程是否通过？",
                "answer": "是",
                "reason": "103/100/107 通过",
                "bar_range": "K2-K1",
            },
        ]
        payload["bar_analysis"]["signal_bar"]["quality"] = "weak"
        payload["bar_analysis"]["entry_bar"]["follow_through"] = False

        outcome = StageAdjudicator(
            ValidationSettings(normalization_mode="strict")
        ).adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(
                decision_stance="aggressive",
                kline_frame=None,
                include_next_bar_prediction=False,
            ),
        )
        assert isinstance(outcome, StageRejected)
        sig_details = [d.detail for d in outcome.diagnostics if d.kind == "signal_chain"]
        assert any("explicit §9 reasoning" in msg for msg in sig_details)
        assert any("follow_through=false/failed" in msg for msg in sig_details)

    def test_trade_metrics_failure_emits_never_retryability(self) -> None:
        """Breakout without basis coerces to limit after step-12 metrics, then Phase-3 catches stale K1 limit."""
        # K1 close=103.0, high=104.0, low=100.0; buy limit at 105.0 is above market (stale!)
        payload = _valid_stage2_trade(
            order_type="突破单",
            order_direction="做多",
            entry_price=105.0,
            take_profit_price=109.0,
            take_profit_price_2=113.0,
            stop_loss_price=102.0,
            estimated_win_rate=60,
            entry_basis_bar=None,  # triggers breakout -> 限价单 coercion after step 12
            entry_basis_extreme=None,
            entry_rule=None,
        )
        outcome = StageAdjudicator().adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(
                decision_stance="aggressive",
                kline_frame=_trade_frame(),
                include_next_bar_prediction=False,
            ),
        )
        assert isinstance(outcome, StageRejected)
        assert outcome.category == "c"
        tm_diags = [d for d in outcome.diagnostics if d.kind == "trade_metrics"]
        assert tm_diags, f"Expected trade_metrics diagnostic, got {outcome.diagnostics}"
        assert all(d.retryability == "never" for d in tm_diags)
        assert all(not d.detail.startswith("metrics:") for d in tm_diags)

    def test_section14_violation_with_trade_terminal_emits_never_retryability(self) -> None:
        payload = _valid_stage2_trade()
        payload["decision_trace"].append(
            {
                "node_id": "14.1",
                "question": "是否触犯禁止行为？",
                "answer": "是",
                "reason": "触犯第2条禁止项：在区间中部追单",
                "bar_range": "K2-K1",
            }
        )
        outcome = StageAdjudicator(
            ValidationSettings(stage2_coherence_checks=True)
        ).adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(
                decision_stance="aggressive",
                include_next_bar_prediction=False,
            ),
        )
        assert isinstance(outcome, StageRejected)
        assert outcome.category == "c"
        trace_diags = [d for d in outcome.diagnostics if d.kind == "trace_structure"]
        assert trace_diags
        assert any(d.retryability == "never" for d in trace_diags)
        assert all(not d.detail.startswith("trace:") for d in trace_diags)

    def test_order_direction_conflict_emits_never_retryability_when_existing_23_disagrees(self) -> None:
        """When trace already has node 2.3 confirming bullish, short order conflicts -> retryability='never'."""
        stage1 = {
            "cycle_position": "normal_channel",
            "direction": "bullish",
            "key_signals": [],
        }
        payload = _valid_stage2_trade(
            order_type="限价单",
            order_direction="做空",
            entry_price=105.0,
            take_profit_price=100.0,
            take_profit_price_2=96.0,
            stop_loss_price=108.0,
            estimated_win_rate=55,
            entry_basis_bar=None,
            entry_basis_extreme=None,
            entry_rule=None,
        )
        payload["bar_analysis"]["entry_bar"] = {
            "bar": None,
            "strength": "not_triggered",
            "follow_through": "pending",
            "still_valid": True,
            "freshness": "pending",
        }
        payload["decision_trace"].insert(
            0,
            {
                "node_id": "2.3",
                "question": "方向是否清晰？",
                "answer": "是",
                "branch": "bullish",
                "reason": "多头结构延续",
                "bar_range": "K2-K1",
            },
        )
        outcome = StageAdjudicator(
            ValidationSettings(stage2_coherence_checks=True)
        ).adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(
                stage1_diagnosis=stage1,
                kline_frame=_trade_frame(),
                decision_stance="aggressive",
                include_next_bar_prediction=False,
            ),
        )
        assert isinstance(outcome, StageRejected)
        assert outcome.category == "c"
        conflict_diags = [
            d
            for d in outcome.diagnostics
            if d.kind == "stage2_coherence" and d.field_path == "decision.order_direction"
        ]
        assert conflict_diags, f"Expected order_direction conflict, got {outcome.diagnostics}"
        assert all(d.retryability == "never" for d in conflict_diags)
        assert all(not d.detail.startswith("s2:") for d in conflict_diags)

    def test_coherence_flags_undocumented_cycle_position_change_with_feedback_target(self) -> None:
        stage1 = {"cycle_position": "normal_channel", "direction": "bullish", "key_signals": []}
        payload = _valid_stage2_no_order()
        payload["diagnosis_summary"]["cycle_position"] = "trading_range"

        outcome = StageAdjudicator(
            ValidationSettings(stage2_coherence_checks=True)
        ).adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(
                stage1_diagnosis=stage1,
                kline_frame=_trade_frame(),
                include_next_bar_prediction=False,
            ),
        )
        assert isinstance(outcome, StageRejected)
        cyc_diags = [
            d
            for d in outcome.diagnostics
            if d.kind == "stage2_coherence"
            and d.field_path == "diagnosis_summary.cycle_position"
        ]
        assert cyc_diags
        assert cyc_diags[0].retryability == "semantic"
        assert cyc_diags[0].feedback_target == "diagnosis_summary.cycle_position"
        assert not cyc_diags[0].detail.startswith("s2:")

    def test_trace_semantic_checks_catch_missing_10_3_numeric_and_duplicate_reasons(self) -> None:
        payload = _valid_stage2_trade()
        payload["decision_trace"] = [
            {
                "node_id": "9.0",
                "question": "当前是否存在合格的入场信号棒？",
                "answer": "是",
                "reason": "重复理由说明文本",
                "bar_range": "K2",
            },
            {
                "node_id": "10.1",
                "question": "是否能明确止损？",
                "answer": "是",
                "reason": "重复理由说明文本",
                "bar_range": "K2-K1",
            },
            {
                "node_id": "10.2",
                "question": "止损是否过大？",
                "answer": "否",
                "reason": "止损距离合理",
                "bar_range": "K2-K1",
            },
            {
                "node_id": "10.3",
                "question": "交易者方程是否通过？",
                "answer": "是",
                "reason": "结构良好因此通过",  # no numeric value!
                "bar_range": "K2-K1",
            },
        ]
        outcome = StageAdjudicator(
            ValidationSettings(trace_semantic_checks=True)
        ).adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(
                decision_stance="aggressive",
                kline_frame=_trade_frame(),
                include_next_bar_prediction=False,
            ),
        )
        assert isinstance(outcome, StageRejected)
        ts_diags = [d for d in outcome.diagnostics if d.kind == "trace_semantic"]
        assert ts_diags
        assert all(not d.detail.startswith("trace_semantic:") for d in ts_diags)
        details = [d.detail for d in ts_diags]
        assert any("duplicate reason" in m for m in details)
        assert any("numeric entry/stop/target" in m for m in details)

    def test_schema_diagnostics_carry_hint_key_and_allowed_values(self) -> None:
        payload = _valid_stage2_no_order()
        payload["decision_trace"][0]["answer"] = "乱写的答案"
        outcome = StageAdjudicator(
            ValidationSettings(normalization_mode="strict")
        ).adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(include_next_bar_prediction=False),
        )
        assert isinstance(outcome, StageRejected)
        assert outcome.category == "c"
        ans_diags = [
            d
            for d in outcome.diagnostics
            if d.kind == "schema" and d.field_path == "decision_trace.0.answer"
        ]
        assert ans_diags
        assert ans_diags[0].retryability == "format"
        assert ans_diags[0].hint_key == "decision_trace_answer"
        assert "是" in ans_diags[0].allowed_values
        assert "否" in ans_diags[0].allowed_values

    def test_no_order_with_reject_when_no_entry_plan_flagged_by_trace_consistency(self) -> None:
        payload = _valid_stage2_no_order(
            decision_trace=[
                {
                    "node_id": "9.0",
                    "question": "当前是否存在合格的入场信号棒？",
                    "answer": "否",
                    "reason": "无有效信号棒",
                    "bar_range": "K2-K1",
                }
            ],
            terminal={"node_id": "9.0", "outcome": "reject", "label": "拒绝"},
        )
        outcome = StageAdjudicator(
            ValidationSettings(stage2_coherence_checks=True)
        ).adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(include_next_bar_prediction=False),
        )
        assert isinstance(outcome, StageRejected)
        assert any(
            d.kind == "trace_structure" and "should be 'wait'" in d.detail
            for d in outcome.diagnostics
        )

    def test_stage2_adjudication_is_non_mutating_and_marks_never_retryable_violations(
        self,
    ) -> None:
        """Verify Stage 2 adjudication never mutates caller inputs and marks §14/direction conflicts as never."""
        stage1 = {"cycle_position": "normal_channel", "direction": "bullish"}
        stage1_before = copy.deepcopy(stage1)

        adj = StageAdjudicator(
            ValidationSettings(
                stage2_coherence_checks=True,
                trace_semantic_checks=True,
            )
        )

        # 1. Genuine §14 violation paired with terminal.outcome="trade" -> never retryable
        s14_payload = _valid_stage2_trade(
            order_type="限价单",
            order_direction="做多",
            entry_price=99.0,
            take_profit_price=105.0,
            take_profit_price_2=108.0,
            stop_loss_price=96.0,
            estimated_win_rate=55,
            entry_basis_bar=None,
            entry_basis_extreme=None,
            entry_rule=None,
        )
        s14_payload["decision_trace"].append(
            {
                "node_id": "14.1",
                "question": "是否触发禁止行为清单？",
                "answer": "是",
                "reason": "明确触发禁止交易条件",
                "bar_range": "K2-K1",
            }
        )
        out_s14 = adj.adjudicate(
            json.dumps(s14_payload, ensure_ascii=False),
            Stage2Request(
                stage1_diagnosis=stage1,
                kline_frame=_trade_frame(),
                decision_stance="aggressive",
                include_next_bar_prediction=False,
            ),
        )
        assert stage1 == stage1_before
        assert isinstance(out_s14, StageRejected)
        assert any(
            d.kind == "trace_structure" and d.retryability == "never"
            for d in out_s14.diagnostics
        )

        # 2. Order direction conflict with existing node 2.3 confirming Stage 1 bullish -> never retryable
        dir_payload = _valid_stage2_trade(
            order_type="限价单",
            order_direction="做空",
            entry_price=105.0,
            take_profit_price=100.0,
            take_profit_price_2=95.0,
            stop_loss_price=109.0,
            estimated_win_rate=60,
            entry_basis_bar=None,
            entry_basis_extreme=None,
            entry_rule=None,
        )
        dir_payload["bar_analysis"]["entry_bar"] = {
            "bar": None,
            "strength": "not_triggered",
            "follow_through": "pending",
            "still_valid": True,
            "freshness": "pending",
        }
        dir_payload["decision_trace"].insert(
            0,
            {
                "node_id": "2.3",
                "question": "方向是否清晰？",
                "answer": "是",
                "branch": "bullish",
                "reason": "维持阶段一多头方向",
                "bar_range": "K2-K1",
            },
        )
        out_dir = adj.adjudicate(
            json.dumps(dir_payload, ensure_ascii=False),
            Stage2Request(
                stage1_diagnosis=stage1,
                kline_frame=_trade_frame(),
                decision_stance="aggressive",
                include_next_bar_prediction=False,
            ),
        )
        assert stage1 == stage1_before
        assert isinstance(out_dir, StageRejected)
        assert any(
            d.kind == "stage2_coherence"
            and d.field_path == "decision.order_direction"
            and d.retryability == "never"
            for d in out_dir.diagnostics
        )

    def test_next_bar_legacy_migrations_cycle_keys_scenarios_and_tolerance(self) -> None:
        # Cycle keys mistakenly put in next_bar_prediction.probabilities -> replaced cleanly
        payload_cycle_keys = _valid_stage2_no_order(
            next_bar_prediction={
                "direction": "bearish",
                "probabilities": {
                    "spike": 10,
                    "broad_channel": 40,
                    "trading_range": 50,
                },
                "reasoning": "模型把周期概率写进了下根K线",
                "unpredictable": False,
                "features_used": ["stage1_diagnosis"],
            }
        )
        out_ck = StageAdjudicator().adjudicate(
            json.dumps(payload_cycle_keys, ensure_ascii=False),
            Stage2Request(include_next_bar_prediction=True),
        )
        assert isinstance(out_ck, StageAccepted), out_ck
        assert set(out_ck.payload["next_bar_prediction"]["probabilities"].keys()) == {
            "bullish",
            "bearish",
            "neutral",
        }
        assert out_ck.payload["next_bar_prediction"]["direction"] == "bearish"

        # Scenarios dict + legacy flat probabilities + analysis->reasoning + sum tolerance 99/101
        payload_flat = _valid_stage2_no_order(
            next_bar_prediction={
                "direction": "bullish",
                "bullish_probability": 50,
                "bearish_probability": 30,
                "neutral_probability": 19,  # sum=99 allowed
                "analysis": "从旧版 analysis 字段迁移",
                "unpredictable": False,
                "features_used": ["stage1_diagnosis"],
            }
        )
        out_flat = StageAdjudicator().adjudicate(
            json.dumps(payload_flat, ensure_ascii=False),
            Stage2Request(include_next_bar_prediction=True),
        )
        assert isinstance(out_flat, StageAccepted), out_flat
        nb = out_flat.payload["next_bar_prediction"]
        assert nb["probabilities"] == {"bullish": 50, "bearish": 30, "neutral": 19}
        assert nb["reasoning"] == "从旧版 analysis 字段迁移"

        payload_scenarios = _valid_stage2_no_order(
            next_bar_prediction={
                "direction": "bearish",
                "scenarios": {
                    "bullish": {"probability": 25},
                    "bearish": {"probability": 55},
                    "neutral": {"probability": 21},  # sum=101 allowed
                },
                "reasoning": "从 scenarios 提取",
                "unpredictable": False,
                "features_used": ["stage1_diagnosis"],
            }
        )
        out_sc = StageAdjudicator().adjudicate(
            json.dumps(payload_scenarios, ensure_ascii=False),
            Stage2Request(include_next_bar_prediction=True),
        )
        assert isinstance(out_sc, StageAccepted), out_sc
        assert out_sc.payload["next_bar_prediction"]["probabilities"]["bearish"] == 55

    def test_coherence_bar_range_out_of_frame_and_duplicate_bar_ranges_and_shortcircuit(self) -> None:
        stage1 = {"cycle_position": "normal_channel", "direction": "bullish", "key_signals": []}
        # Out-of-frame K999 on a 60-bar frame must be rejected when stage2_coherence_checks=True
        bars_60 = tuple(
            KlineBar(
                seq=i + 1,
                ts_open=1_000_000.0 - i * 300_000.0,
                open=100.0,
                high=102.0,
                low=99.0,
                close=101.0,
                volume=10.0,
                closed=True,
            )
            for i in range(60)
        )
        frame_60 = KlineFrame(
            symbol="XAUUSD",
            timeframe="5m",
            bars=bars_60,
            indicators=IndicatorBundle(ema20=tuple([100.0] * 60), atr14=tuple([2.0] * 60)),
            snapshot_ts_local_ms=10_000_000,
        )
        out_of_frame_payload = _valid_stage2_no_order(
            decision_trace=[
                {
                    "node_id": "9.0",
                    "question": "当前是否存在合格的入场信号棒？",
                    "answer": "否",
                    "reason": "未见有效信号棒",
                    "bar_range": "K999",
                },
            ]
        )
        out_oof = StageAdjudicator(
            ValidationSettings(stage2_coherence_checks=True)
        ).adjudicate(
            json.dumps(out_of_frame_payload, ensure_ascii=False),
            Stage2Request(
                stage1_diagnosis=stage1,
                kline_frame=frame_60,
                include_next_bar_prediction=False,
            ),
        )
        assert isinstance(out_oof, StageRejected)
        assert "0 schema error(s)" not in out_oof.user_message
        assert "validation error(s)" in out_oof.user_message
        assert any(
            d.kind == "stage2_coherence"
            and "K999" in d.detail
            and "K1..K60" in d.detail
            for d in out_oof.diagnostics
        )

        # 5 identical bar_ranges
        payload = _valid_stage2_no_order(
            decision_trace=[
                {"node_id": "4.2", "question": "通道方向是上涨还是下跌？", "answer": "是", "reason": "多头1", "bar_range": "K2-K1"},
                {"node_id": "6.1", "question": "区间？", "answer": "否", "reason": "多头2", "bar_range": "K2-K1"},
                {"node_id": "9.0", "question": "信号棒？", "answer": "否", "reason": "多头3", "bar_range": "K2-K1"},
                {"node_id": "10.1", "question": "止损？", "answer": "否", "reason": "多头4", "bar_range": "K2-K1"},
                {"node_id": "10.2", "question": "止损过大？", "answer": "否", "reason": "多头5", "bar_range": "K2-K1"},
            ]
        )
        out_dup = StageAdjudicator(
            ValidationSettings(stage2_coherence_checks=True)
        ).adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(
                stage1_diagnosis=stage1,
                kline_frame=_trade_frame(),
                include_next_bar_prediction=False,
            ),
        )
        assert isinstance(out_dup, StageRejected)
        assert any(
            d.kind == "stage2_coherence" and "identical bar_range" in d.detail
            for d in out_dup.diagnostics
        )

        # gate_shortcircuited=True bypasses trace_consistency & coherence even with empty decision_trace
        shortcircuit_payload = _valid_stage2_no_order(
            decision_trace=[],
            gate_shortcircuited=True,
        )
        out_sc = StageAdjudicator(
            ValidationSettings(stage2_coherence_checks=True)
        ).adjudicate(
            json.dumps(shortcircuit_payload, ensure_ascii=False),
            Stage2Request(
                stage1_diagnosis=stage1,
                kline_frame=_trade_frame(),
                include_next_bar_prediction=False,
            ),
        )
        assert isinstance(out_sc, StageAccepted), out_sc

    def test_no_order_invariant_and_breakout_basis_and_trace_10_3_empty_reason(self) -> None:
        # Trade order missing take_profit_price_2 -> no_order_invariant diagnostic
        payload_missing_tp2 = _valid_stage2_trade(
            take_profit_price_2=None,
            entry_price=None,
        )
        out_inv = StageAdjudicator().adjudicate(
            json.dumps(payload_missing_tp2, ensure_ascii=False),
            Stage2Request(include_next_bar_prediction=False),
        )
        assert isinstance(out_inv, StageRejected)
        assert any(
            d.kind == "no_order_invariant" and d.field_path == "entry_price"
            for d in out_inv.diagnostics
        )

        # Breakout order missing entry_rule -> breakout_basis diagnostic
        payload_no_rule = _valid_stage2_trade(entry_rule=None)
        out_rule = StageAdjudicator().adjudicate(
            json.dumps(payload_no_rule, ensure_ascii=False),
            Stage2Request(
                decision_stance="aggressive",
                kline_frame=_trade_frame(),
                include_next_bar_prediction=False,
            ),
        )
        assert isinstance(out_rule, StageRejected)
        assert any(
            d.kind == "breakout_basis" and d.field_path == "decision.entry_rule"
            for d in out_rule.diagnostics
        )

        # Empty reason on 10.3 caught by trace_semantic_checks (strictly non-empty/non-boilerplate)
        payload_empty_103 = _valid_stage2_no_order(
            decision_trace=[
                {
                    "node_id": "10.3",
                    "question": "交易者方程是否通过？",
                    "answer": "否",
                    "reason": "   ",
                    "bar_range": "K1",
                }
            ],
            terminal={"node_id": "10.3", "outcome": "wait", "label": "等待"},
        )
        out_103 = StageAdjudicator(
            ValidationSettings(trace_semantic_checks=True)
        ).adjudicate(
            json.dumps(payload_empty_103, ensure_ascii=False),
            Stage2Request(include_next_bar_prediction=False),
        )
        assert isinstance(out_103, StageRejected)
        assert any(
            d.kind == "trace_semantic"
            and ("10.3" in d.detail or "boilerplate" in d.detail or "non-empty" in d.detail)
            for d in out_103.diagnostics
        )

    def test_lenient_expired_pending_freshness_action_outcome_and_trace_bar_range_expansion(
        self,
    ) -> None:
        # Expired freshness on a pending limit entry normalizes to pending; terminal outcome "action" -> "trade";
        # §9.4 citing an older K bar expands bar_range and §9.7 pending bar_range infers K{n} from reason.
        payload = _valid_stage2_trade(
            order_type="限价单",
            order_direction="做空",
            entry_price=103.5,
            take_profit_price=100.5,
            take_profit_price_2=97.0,
            stop_loss_price=105.5,
            estimated_win_rate=55,
            entry_basis_bar=None,
            entry_basis_extreme=None,
            entry_rule=None,
        )
        payload["diagnosis_summary"]["direction"] = "bearish"
        payload["bar_analysis"]["always_in"] = "short"
        payload["bar_analysis"]["entry_bar"] = {
            "bar": None,
            "strength": "not_triggered",
            "follow_through": "pending",
            "still_valid": True,
            "freshness": "expired",
        }
        payload["decision_trace"] = [
            {
                "node_id": "9.4",
                "question": "是否二次入场？",
                "answer": "是",
                "reason": "K4之后形成二次做空信号",
                "bar_range": "K2",
            },
            {
                "node_id": "9.7",
                "question": "入场棒是否仍有效？",
                "answer": "待确认",
                "reason": "挂单等待价格触及K2上沿",
                "bar_range": "pending",
            },
            {
                "node_id": "10.3",
                "question": "交易者方程是否通过？",
                "answer": "是",
                "reason": "盈亏比 1.5:1，胜率 55%，方程为正",
                "bar_range": "K2-K1",
            },
            {
                "node_id": "11.1",
                "question": "趋势？",
                "answer": "是",
                "reason": "空头通道延续",
                "bar_range": "K2-K1",
            },
        ]
        payload["terminal"] = {"node_id": "11.1", "outcome": "action", "label": "限价做空"}

        out = StageAdjudicator(ValidationSettings(normalization_mode="lenient")).adjudicate(
            json.dumps(payload, ensure_ascii=False),
            Stage2Request(
                decision_stance="aggressive",
                kline_frame=_trade_frame(),
                include_next_bar_prediction=False,
            ),
        )
        assert isinstance(out, StageAccepted), out
        assert out.payload["bar_analysis"]["entry_bar"]["freshness"] == "pending"
        assert out.payload["terminal"]["outcome"] == "trade"
        by_id = {t["node_id"]: t for t in out.payload["decision_trace"]}
        assert by_id["9.4"]["bar_range"] == "K4-K2"
        assert by_id["9.7"]["bar_range"] == "K2"

    def test_stage2_modules_are_provider_blind(self) -> None:
        import ast
        from pathlib import Path

        adj_dir = Path(__file__).resolve().parents[2] / "pa_agent" / "ai" / "adjudicator"
        for name in ("_stage2.py", "_stage2_norm.py", "_stage2_rules.py"):
            source = (adj_dir / name).read_text(encoding="utf-8")
            assert "AIProviderSettings" not in source
            tree = ast.parse(source)
            imported: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.update(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module)
                    for alias in node.names:
                        imported.add(f"{node.module}.{alias.name}")
            for mod in imported:
                assert mod != "pa_agent.ai.provider" and not mod.startswith(
                    "pa_agent.ai.provider."
                ), f"{name} must not import {mod}"



