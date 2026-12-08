"""Seam-level behavioral tests for Stage Adjudicator continuation retry & Retry Cheat (T4 / #15).

All tests cross the public StageAdjudicator seam using lightweight in-memory
call_model fakes and format_assistant_turn spies — zero internal helper imports.
"""
from __future__ import annotations

import copy
import json
from typing import Any

from pa_agent.ai.adjudicator import (
    RetrySession,
    Stage1Request,
    Stage2Request,
    StageAccepted,
    StageAdjudicator,
    StageRejected,
    format_exception_diagnostics,
)
from pa_agent.config.settings import ValidationSettings
from pa_agent.data.base import IndicatorBundle, KlineBar, KlineFrame
from tests.fixtures.gate_trace import (
    make_bar_by_bar_summary,
    make_mandatory_gate_trace_proceed,
)


class _FakeUsage:
    def __init__(self, completion_tokens: int = 0) -> None:
        self.completion_tokens = completion_tokens


class _FakeReply:
    def __init__(
        self,
        content: str = "",
        reasoning_content: str = "",
        completion_tokens: int = 0,
    ) -> None:
        self.content = content
        self.reasoning_content = reasoning_content
        self.raw: dict[str, Any] = {"content": content}
        self.usage = _FakeUsage(completion_tokens=completion_tokens)


def _sample_frame(n: int = 10) -> KlineFrame:
    bars = tuple(
        KlineBar(
            seq=i + 1,
            ts_open=1_000_000.0 - i * 60_000.0,
            open=2000.0,
            high=2010.0,
            low=1990.0,
            close=2006.0,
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
            ema20=tuple([2000.0] * n),
            atr14=tuple([10.0] * n),
        ),
        snapshot_ts_local_ms=10_000_000,
    )


def _valid_stage1(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "cycle_position": "normal_channel",
        "direction": "bullish",
        "diagnosis_confidence": 75,
        "market_phase": "stable",
        "detected_patterns": [],
        "key_signals": ["HH+HL 结构延续"],
        "htf_context": "日线多头趋势",
        "entry_setup": "回调至 EMA20 附近寻找 H2 做多",
        "strategy_files_needed": ["上涨通道分析识别.txt"],
        "bar_by_bar_summary": make_bar_by_bar_summary(5),
        "gate_trace": make_mandatory_gate_trace_proceed(max_seq=10),
        "gate_result": "proceed",
    }
    base.update(overrides)
    return base


def _valid_stage2_no_order(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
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
    base.update(overrides)
    return base


def _valid_stage2_limit_order(**overrides: Any) -> dict[str, Any]:
    base = _valid_stage2_no_order()
    base["decision"].update(
        {
            "order_type": "限价单",
            "order_direction": "做多",
            "entry_price": 2000.0,
            "stop_loss_price": 1990.0,
            "take_profit_price": 2020.0,
            "take_profit_price_2": 2030.0,
            "reasoning": "回调 EMA20 限价接多，盈亏比 2:1。",
            "trade_confidence": 70,
            "trade_confidence_reasoning": "多头趋势回调信号清晰",
            "estimated_win_rate": 60,
            "estimated_win_rate_reasoning": "顺势回调胜率较高",
            "invalidation_condition": "跌破 1990 止损",
        }
    )
    base["bar_analysis"] = {
        "signal_bar": {
            "bar": "K2",
            "quality": "strong",
            "pattern": "h2",
            "comment": "K2 强阳信号棒",
        },
        "entry_bar": {
            "bar": "K1",
            "strength": "strong",
            "freshness": "fresh",
            "follow_through": True,
            "comment": "K1 确认入场",
        },
    }
    base["decision_trace"] = [
        {
            "node_id": "9.0",
            "question": "当前是否存在合格的入场信号棒？",
            "answer": "是",
            "reason": "K2 为强多头信号棒",
            "bar_range": "K2",
        },
        {
            "node_id": "10.1",
            "question": "止损位是否设在结构位外？",
            "answer": "是",
            "reason": "止损设在 1990 下方",
            "bar_range": "K2-K1",
        },
        {
            "node_id": "10.2",
            "question": "止盈目标是否合理？",
            "answer": "是",
            "reason": "止盈 2020 满足 2R",
            "bar_range": "K5-K1",
        },
        {
            "node_id": "10.3",
            "question": "交易者方程是否为正？",
            "answer": "是",
            "reason": "entry=2000, stop=1990, target=2020, RR=2.0, win_rate=60%",
            "bar_range": "K2-K1",
        },
    ]
    base["terminal"] = {
        "node_id": "10.3",
        "outcome": "trade",
        "label": "限价做多",
    }
    base.update(overrides)
    return base


class _ScriptedModel:
    """In-memory ModelCallAdapter fake recording every continuation message snapshot."""

    def __init__(self, responses: list[_FakeReply | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []

    def __call__(self, messages: list[dict[str, Any]]) -> _FakeReply:
        self.calls.append(copy.deepcopy(messages))
        if not self._responses:
            raise AssertionError("call_model called more times than scripted")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


class TestSlice1RetryBudgetsAndNonRetryableHalt:
    """Retry budgets for format/semantic errors and immediate halts."""

    def test_immediate_acceptance_appends_assistant_turn_without_calling_model(self) -> None:
        adj = StageAdjudicator()
        raw = json.dumps(_valid_stage1(), ensure_ascii=False)
        initial_msgs = [{"role": "user", "content": "请分析阶段一"}]
        initial_snapshot = copy.deepcopy(initial_msgs)
        model = _ScriptedModel([])
        reply = _FakeReply(content=raw)

        outcome = adj.adjudicate(
            reply,
            Stage1Request(),
            retry=RetrySession(messages=initial_msgs, call_model=model),
        )

        assert isinstance(outcome, StageAccepted)
        assert outcome.attempts == 1
        assert outcome.reply is reply
        assert len(model.calls) == 0
        assert outcome.messages == [
            {"role": "user", "content": "请分析阶段一"},
            {"role": "assistant", "content": raw},
        ]
        # Caller's original messages list must not be mutated
        assert initial_msgs == initial_snapshot

    def test_format_errors_retry_up_to_retry_max_and_succeed(self) -> None:
        settings = ValidationSettings(retry_enabled=True, retry_max=2, retry_max_semantic=1)
        adj = StageAdjudicator(settings)
        valid_raw = json.dumps(_valid_stage1(), ensure_ascii=False)

        missing_gate = _valid_stage1()
        del missing_gate["gate_trace"]
        bad_raw = json.dumps(missing_gate, ensure_ascii=False)

        # Attempt 0: missing field (cat b); Attempt 1: syntax error (cat a); Attempt 2: valid
        model = _ScriptedModel([_FakeReply(content='{"broken":'), _FakeReply(content=valid_raw)])
        outcome = adj.adjudicate(
            _FakeReply(content=bad_raw),
            Stage1Request(),
            retry=RetrySession(messages=[{"role": "user", "content": "analyse"}], call_model=model),
        )

        assert isinstance(outcome, StageAccepted)
        assert outcome.attempts == 3
        assert len(model.calls) == 2
        assert outcome.messages[-1] == {"role": "assistant", "content": valid_raw}

    def test_format_errors_exhaust_retry_max_and_return_rejected(self) -> None:
        settings = ValidationSettings(retry_enabled=True, retry_max=2, retry_max_semantic=1)
        adj = StageAdjudicator(settings)
        bad_override = _valid_stage1(
            node_overrides=[{"node_id": "2.3", "answer": "空头", "override_reason": "bad"}]
        )
        bad_raw = json.dumps(bad_override, ensure_ascii=False)

        # Pure format category-c error gets full retry_max=2 retries (3 total attempts)
        model = _ScriptedModel([_FakeReply(content=bad_raw), _FakeReply(content=bad_raw)])
        outcome = adj.adjudicate(
            _FakeReply(content=bad_raw),
            Stage1Request(),
            retry=RetrySession(messages=[{"role": "user", "content": "analyse"}], call_model=model),
        )

        assert isinstance(outcome, StageRejected)
        assert outcome.category == "c"
        assert outcome.attempts == 3
        assert len(model.calls) == 2

    def test_semantic_errors_respect_min_of_retry_max_and_retry_max_semantic(self) -> None:
        settings = ValidationSettings(
            retry_enabled=True,
            retry_max=3,
            retry_max_semantic=1,
            stage1_coherence_checks=True,
        )
        adj = StageAdjudicator(settings)
        bad = _valid_stage1()
        # Gate trace missing mandatory node -> semantic error (stage1_coherence)
        bad["gate_trace"] = [bad["gate_trace"][0]]
        bad_raw = json.dumps(bad, ensure_ascii=False)

        model = _ScriptedModel([_FakeReply(content=bad_raw)])
        outcome = adj.adjudicate(
            _FakeReply(content=bad_raw),
            Stage1Request(),
            retry=RetrySession(messages=[{"role": "user", "content": "analyse"}], call_model=model),
        )

        assert isinstance(outcome, StageRejected)
        assert outcome.category == "c"
        assert outcome.attempts == 2
        assert len(model.calls) == 1

    def test_semantic_retry_max_zero_halts_semantic_but_still_retries_format(self) -> None:
        settings = ValidationSettings(
            retry_enabled=True,
            retry_max=2,
            retry_max_semantic=0,
            stage1_coherence_checks=True,
        )
        adj = StageAdjudicator(settings)

        # Semantic error -> 0 retries
        sem_bad = _valid_stage1()
        sem_bad["gate_trace"] = [sem_bad["gate_trace"][0]]
        model_sem = _ScriptedModel([])
        out_sem = adj.adjudicate(
            _FakeReply(content=json.dumps(sem_bad, ensure_ascii=False)),
            Stage1Request(),
            retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=model_sem),
        )
        assert isinstance(out_sem, StageRejected)
        assert out_sem.attempts == 1
        assert len(model_sem.calls) == 0

        # Format error (plain text cat d) -> still retries up to retry_max=2
        valid_raw = json.dumps(_valid_stage1(), ensure_ascii=False)
        model_fmt = _ScriptedModel([_FakeReply(content=valid_raw)])
        out_fmt = adj.adjudicate(
            _FakeReply(content="纯文字回复，无JSON"),
            Stage1Request(),
            retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=model_fmt),
        )
        assert isinstance(out_fmt, StageAccepted)
        assert out_fmt.attempts == 2
        assert len(model_fmt.calls) == 1

    def test_retry_disabled_and_retry_stage2_disabled_halt_immediately(self) -> None:
        missing = _valid_stage1()
        del missing["gate_trace"]
        model1 = _ScriptedModel([])
        out1 = StageAdjudicator(ValidationSettings(retry_enabled=False, retry_max=3)).adjudicate(
            _FakeReply(content=json.dumps(missing, ensure_ascii=False)),
            Stage1Request(),
            retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=model1),
        )
        assert isinstance(out1, StageRejected)
        assert out1.attempts == 1
        assert len(model1.calls) == 0

        # retry_stage2=False halts Stage 2 even when retry_enabled=True
        model2 = _ScriptedModel([])
        out2 = StageAdjudicator(
            ValidationSettings(retry_enabled=True, retry_max=3, retry_stage2=False)
        ).adjudicate(
            _FakeReply(content="纯文字回复"),
            Stage2Request(include_next_bar_prediction=False),
            retry=RetrySession(messages=[{"role": "user", "content": "s2"}], call_model=model2),
        )
        assert isinstance(out2, StageRejected)
        assert out2.attempts == 1
        assert len(model2.calls) == 0

    def test_non_retryable_diagnostics_halt_immediately_with_zero_extra_calls(self) -> None:
        settings = ValidationSettings(
            retry_enabled=True,
            retry_max=3,
            retry_max_semantic=2,
            stage2_coherence_checks=True,
        )
        adj = StageAdjudicator(settings)

        # 1. Provider quota exhaustion (category="e", retryability="never")
        m_quota = _ScriptedModel([])
        out_quota = adj.adjudicate(
            _FakeReply(content="Error 429: insufficient_quota exceeded"),
            Stage1Request(),
            retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=m_quota),
        )
        assert isinstance(out_quota, StageRejected)
        assert out_quota.category == "e"
        assert out_quota.attempts == 1
        assert len(m_quota.calls) == 0

        # 2. Trade metrics violation (breakout without basis coerces to stale buy limit above K1.high)
        bad_metrics = _valid_stage2_limit_order()
        bad_metrics["decision"].update(
            {
                "order_type": "突破单",
                "order_direction": "做多",
                "entry_price": 2015.0,  # K1 high=2010, close=2006 -> buy limit above market
                "stop_loss_price": 2005.0,
                "take_profit_price": 2035.0,
                "take_profit_price_2": 2045.0,
                "entry_basis_bar": None,
                "entry_basis_extreme": None,
                "entry_rule": None,
            }
        )
        m_metrics = _ScriptedModel([])
        out_metrics = adj.adjudicate(
            _FakeReply(content=json.dumps(bad_metrics, ensure_ascii=False)),
            Stage2Request(
                stage1_diagnosis={"cycle_position": "normal_channel", "direction": "bullish"},
                kline_frame=_sample_frame(),
                decision_stance="aggressive",
                include_next_bar_prediction=False,
            ),
            retry=RetrySession(messages=[{"role": "user", "content": "s2"}], call_model=m_metrics),
        )
        assert isinstance(out_metrics, StageRejected)
        assert any(
            d.kind == "trade_metrics" and d.retryability == "never"
            for d in out_metrics.diagnostics
        )
        assert out_metrics.attempts == 1
        assert len(m_metrics.calls) == 0

        # 3. Section 14 violation (retryability="never")
        bad_s14 = _valid_stage2_limit_order()
        bad_s14["decision_trace"].append(
            {
                "node_id": "14.1",
                "question": "是否触发禁止交易规则？",
                "answer": "是",
                "reason": "明确触发禁止交易条件",
                "bar_range": "K1",
            }
        )
        m_s14 = _ScriptedModel([])
        out_s14 = adj.adjudicate(
            _FakeReply(content=json.dumps(bad_s14, ensure_ascii=False)),
            Stage2Request(
                stage1_diagnosis={"cycle_position": "normal_channel", "direction": "bullish"},
                kline_frame=_sample_frame(),
                decision_stance="aggressive",
                include_next_bar_prediction=False,
            ),
            retry=RetrySession(messages=[{"role": "user", "content": "s2"}], call_model=m_s14),
        )
        assert isinstance(out_s14, StageRejected)
        assert any(
            d.kind == "trace_structure" and d.retryability == "never"
            for d in out_s14.diagnostics
        )
        assert out_s14.attempts == 1
        assert len(m_s14.calls) == 0

        # 4. Order direction conflict with Stage 1 direction (existing 2.3 confirms bullish)
        bad_dir = _valid_stage2_limit_order()
        bad_dir["decision"].update(
            {
                "order_direction": "做空",
                "entry_price": 2012.0,
                "stop_loss_price": 2022.0,
                "take_profit_price": 1992.0,
                "take_profit_price_2": 1982.0,
            }
        )
        bad_dir["bar_analysis"]["entry_bar"] = {
            "bar": None,
            "strength": "not_triggered",
            "follow_through": "pending",
            "still_valid": True,
            "freshness": "pending",
        }
        bad_dir["decision_trace"].insert(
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
        m_dir = _ScriptedModel([])
        out_dir = adj.adjudicate(
            _FakeReply(content=json.dumps(bad_dir, ensure_ascii=False)),
            Stage2Request(
                stage1_diagnosis={"cycle_position": "normal_channel", "direction": "bullish"},
                kline_frame=_sample_frame(),
                decision_stance="aggressive",
                include_next_bar_prediction=False,
            ),
            retry=RetrySession(messages=[{"role": "user", "content": "s2"}], call_model=m_dir),
        )
        assert isinstance(out_dir, StageRejected)
        assert any(
            d.kind == "stage2_coherence"
            and d.field_path == "decision.order_direction"
            and d.retryability == "never"
            for d in out_dir.diagnostics
        )
        assert out_dir.attempts == 1
        assert len(m_dir.calls) == 0

        # 5. Stage 1 non-format schema error (direction invalid enum -> retryability="never")
        bad_s1 = _valid_stage1(direction="sideways_invalid")
        m_s1 = _ScriptedModel([])
        out_s1 = adj.adjudicate(
            _FakeReply(content=json.dumps(bad_s1, ensure_ascii=False)),
            Stage1Request(),
            retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=m_s1),
        )
        assert isinstance(out_s1, StageRejected)
        assert any(d.field_path == "direction" and d.retryability == "never" for d in out_s1.diagnostics)
        assert out_s1.attempts == 1
        assert len(m_s1.calls) == 0

        # 6. Non-schema "never" diagnostics still hard-veto even when paired with
        #    missing_field / format diagnostics.
        # 6a. trade_metrics (never) + decision_trace answer format error -> 0 retries
        mixed_metrics = copy.deepcopy(bad_metrics)
        mixed_metrics["decision_trace"][0]["answer"] = "未知回答XYZ"
        m_mixed_metrics = _ScriptedModel([])
        out_mixed_metrics = adj.adjudicate(
            _FakeReply(content=json.dumps(mixed_metrics, ensure_ascii=False)),
            Stage2Request(
                stage1_diagnosis={"cycle_position": "normal_channel", "direction": "bullish"},
                kline_frame=_sample_frame(),
                decision_stance="aggressive",
                include_next_bar_prediction=False,
            ),
            retry=RetrySession(
                messages=[{"role": "user", "content": "s2"}], call_model=m_mixed_metrics
            ),
        )
        assert isinstance(out_mixed_metrics, StageRejected)
        assert any(d.retryability == "format" for d in out_mixed_metrics.diagnostics)
        assert any(
            d.kind == "trade_metrics" and d.retryability == "never"
            for d in out_mixed_metrics.diagnostics
        )
        assert out_mixed_metrics.attempts == 1
        assert len(m_mixed_metrics.calls) == 0

        # 6b. §14 trace_structure (never) + missing required field (format) -> 0 retries
        mixed_s14 = copy.deepcopy(bad_s14)
        del mixed_s14["next_cycle_prediction"]
        m_mixed_s14 = _ScriptedModel([])
        out_mixed_s14 = adj.adjudicate(
            _FakeReply(content=json.dumps(mixed_s14, ensure_ascii=False)),
            Stage2Request(
                stage1_diagnosis={"cycle_position": "normal_channel", "direction": "bullish"},
                kline_frame=_sample_frame(),
                decision_stance="aggressive",
                include_next_bar_prediction=False,
            ),
            retry=RetrySession(
                messages=[{"role": "user", "content": "s2"}], call_model=m_mixed_s14
            ),
        )
        assert isinstance(out_mixed_s14, StageRejected)
        assert any(d.kind == "trace_structure" and d.retryability == "never" for d in out_mixed_s14.diagnostics)
        assert out_mixed_s14.attempts == 1
        assert len(m_mixed_s14.calls) == 0

        # 6c. order_direction conflict (never) + decision_trace answer format error -> 0 retries
        mixed_dir = copy.deepcopy(bad_dir)
        mixed_dir["decision_trace"][-1]["answer"] = "未知回答XYZ"
        m_mixed_dir = _ScriptedModel([])
        out_mixed_dir = adj.adjudicate(
            _FakeReply(content=json.dumps(mixed_dir, ensure_ascii=False)),
            Stage2Request(
                stage1_diagnosis={"cycle_position": "normal_channel", "direction": "bullish"},
                kline_frame=_sample_frame(),
                decision_stance="aggressive",
                include_next_bar_prediction=False,
            ),
            retry=RetrySession(
                messages=[{"role": "user", "content": "s2"}], call_model=m_mixed_dir
            ),
        )
        assert isinstance(out_mixed_dir, StageRejected)
        assert any(d.retryability == "format" for d in out_mixed_dir.diagnostics)
        assert any(
            d.kind == "stage2_coherence"
            and d.field_path == "decision.order_direction"
            and d.retryability == "never"
            for d in out_mixed_dir.diagnostics
        )
        assert out_mixed_dir.attempts == 1
        assert len(m_mixed_dir.calls) == 0

    def test_schema_never_does_not_retry_alone_and_does_not_veto_retryable_diagnostics(
        self,
    ) -> None:
        settings = ValidationSettings(
            retry_enabled=True,
            retry_max=3,
            retry_max_semantic=1,
            stage1_coherence_checks=True,
        )
        adj = StageAdjudicator(settings)

        # (a) Standalone invalid non-format schema field (decision.trade_confidence="ultra") -> 0 retries
        bad_conf = _valid_stage2_no_order()
        bad_conf["decision"]["trade_confidence"] = "ultra"
        m_conf = _ScriptedModel([])
        out_conf = adj.adjudicate(
            _FakeReply(content=json.dumps(bad_conf, ensure_ascii=False)),
            Stage2Request(include_next_bar_prediction=False),
            retry=RetrySession(messages=[{"role": "user", "content": "s2"}], call_model=m_conf),
        )
        assert isinstance(out_conf, StageRejected)
        assert any(
            d.kind == "schema"
            and d.field_path == "decision.trade_confidence"
            and d.retryability == "never"
            for d in out_conf.diagnostics
        )
        assert out_conf.attempts == 1
        assert len(m_conf.calls) == 0

        # (b) Invalid gate_result emits BOTH kind="schema" (never) AND kind="gate" (semantic)
        #     -> schema diagnostic must NOT veto the semantic retry!
        bad_gate = _valid_stage1(gate_result="invalid_gate")
        fixed_gate = _valid_stage1(gate_result="proceed")
        m_gate = _ScriptedModel([_FakeReply(content=json.dumps(fixed_gate, ensure_ascii=False))])
        out_gate = adj.adjudicate(
            _FakeReply(content=json.dumps(bad_gate, ensure_ascii=False)),
            Stage1Request(),
            retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=m_gate),
        )
        assert isinstance(out_gate, StageAccepted)
        assert out_gate.attempts == 2
        assert len(m_gate.calls) == 1
        assert out_gate.payload["gate_result"] == "proceed"

        # Verify semantic budget cap (retry_max_semantic=1) still applies when invalid gate_result repeats
        m_gate_exhaust = _ScriptedModel(
            [_FakeReply(content=json.dumps(bad_gate, ensure_ascii=False))]
        )
        out_gate_exhaust = adj.adjudicate(
            _FakeReply(content=json.dumps(bad_gate, ensure_ascii=False)),
            Stage1Request(),
            retry=RetrySession(
                messages=[{"role": "user", "content": "s1"}], call_model=m_gate_exhaust
            ),
        )
        assert isinstance(out_gate_exhaust, StageRejected)
        assert any(d.kind == "schema" and d.retryability == "never" for d in out_gate_exhaust.diagnostics)
        assert any(d.kind == "gate" and d.retryability == "semantic" for d in out_gate_exhaust.diagnostics)
        assert out_gate_exhaust.attempts == 2
        assert len(m_gate_exhaust.calls) == 1

        # (c) Non-format schema error paired with missing_field (format) -> retries instead of vetoing
        mixed_s2 = _valid_stage2_no_order()
        mixed_s2["decision"]["trade_confidence"] = "ultra"
        del mixed_s2["terminal"]
        fixed_s2 = _valid_stage2_no_order()
        m_mixed_s2 = _ScriptedModel(
            [_FakeReply(content=json.dumps(fixed_s2, ensure_ascii=False))]
        )
        out_mixed_s2 = adj.adjudicate(
            _FakeReply(content=json.dumps(mixed_s2, ensure_ascii=False)),
            Stage2Request(include_next_bar_prediction=False),
            retry=RetrySession(messages=[{"role": "user", "content": "s2"}], call_model=m_mixed_s2),
        )
        assert isinstance(out_mixed_s2, StageAccepted)
        assert out_mixed_s2.attempts == 2
        assert len(m_mixed_s2.calls) == 1


class TestSlice2StructuredRetryFeedback:
    """Structured Chinese retry feedback driven directly by StageDiagnostic fields."""

    def test_stage1_node_overrides_answer_feedback_includes_hint_and_allowed_values(self) -> None:
        adj = StageAdjudicator(ValidationSettings(retry_max=2))
        bad = _valid_stage1(
            node_overrides=[{"node_id": "2.3", "answer": "空头", "override_reason": "尝试覆盖"}]
        )
        valid_raw = json.dumps(_valid_stage1(), ensure_ascii=False)
        model = _ScriptedModel([_FakeReply(content=valid_raw)])

        outcome = adj.adjudicate(
            _FakeReply(content=json.dumps(bad, ensure_ascii=False)),
            Stage1Request(),
            retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=model),
        )

        assert isinstance(outcome, StageAccepted)
        feedback = model.calls[0][-1]["content"]
        assert "阶段：**stage1**" in feedback
        assert "node_overrides.0.answer" in feedback
        assert "node_overrides answer 枚举提示" in feedback
        assert "branch" in feedback
        assert "允许值" in feedback
        assert "阶段一" in feedback
        assert "禁止为通过校验而修改" in feedback

    def test_stage1_gate_trace_and_bar_by_bar_hints_plus_kline_geometry_table(self) -> None:
        adj = StageAdjudicator(
            ValidationSettings(normalization_mode="strict", retry_max=2)
        )
        bad = _valid_stage1()
        bad["gate_trace"][-1]["answer"] = "未知回答XYZ"
        bad["bar_by_bar_summary"][0]["role"] = "support_invalid"
        bad["bar_by_bar_summary"][0]["trapped_side"] = 123
        bad["bar_by_bar_summary"][0]["context_effect"] = "totally_unknown_effect"

        valid_raw = json.dumps(_valid_stage1(), ensure_ascii=False)
        model = _ScriptedModel([_FakeReply(content=valid_raw)])

        outcome = adj.adjudicate(
            _FakeReply(content=json.dumps(bad, ensure_ascii=False)),
            Stage1Request(kline_frame=_sample_frame(6)),
            retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=model),
        )

        assert isinstance(outcome, StageAccepted)
        feedback = model.calls[0][-1]["content"]
        assert "gate_trace answer 枚举提示" in feedback
        assert "bar_by_bar_summary.role 枚举提示" in feedback
        assert "bar_by_bar_summary.trapped_side 枚举提示" in feedback
        assert "bar_by_bar_summary.context_effect 枚举提示" in feedback
        assert "程序 K 线几何表" in feedback
        assert "K1:" in feedback

    def test_stage2_missing_field_and_decision_trace_and_reasoning_hints(self) -> None:
        # 1. Missing required field (category b) on Stage 2
        adj_strict = StageAdjudicator(
            ValidationSettings(normalization_mode="strict", retry_max=2)
        )
        missing_s2 = _valid_stage2_no_order()
        del missing_s2["decision"]
        m_missing = _ScriptedModel(
            [_FakeReply(content=json.dumps(_valid_stage2_no_order(), ensure_ascii=False))]
        )
        out_missing = adj_strict.adjudicate(
            _FakeReply(content=json.dumps(missing_s2, ensure_ascii=False)),
            Stage2Request(include_next_bar_prediction=False),
            retry=RetrySession(messages=[{"role": "user", "content": "s2"}], call_model=m_missing),
        )
        assert isinstance(out_missing, StageAccepted)
        fb_missing = m_missing.calls[0][-1]["content"]
        assert "decision" in fb_missing
        assert "[缺少]" in fb_missing
        assert "阶段二" in fb_missing

        # 2. decision_trace answer hint with allowed values
        bad_s2 = _valid_stage2_no_order()
        bad_s2["decision_trace"][0]["answer"] = "未知回答XYZ"
        m_s2 = _ScriptedModel(
            [_FakeReply(content=json.dumps(_valid_stage2_no_order(), ensure_ascii=False))]
        )
        out_s2 = adj_strict.adjudicate(
            _FakeReply(content=json.dumps(bad_s2, ensure_ascii=False)),
            Stage2Request(include_next_bar_prediction=False),
            retry=RetrySession(messages=[{"role": "user", "content": "s2"}], call_model=m_s2),
        )
        assert isinstance(out_s2, StageAccepted)
        fb_s2 = m_s2.calls[0][-1]["content"]
        assert "decision_trace answer 枚举提示" in fb_s2
        assert "未知回答XYZ" in fb_s2
        assert "允许值" in fb_s2

    def test_syntax_fence_and_empty_stage2_plain_text_feedback_hints(self) -> None:
        adj = StageAdjudicator(ValidationSettings(retry_max=2))
        valid_s2 = json.dumps(_valid_stage2_no_order(), ensure_ascii=False)

        # Category a: broken fenced JSON includes JSON 语法提示 + 围栏 + 解析位置
        m_syn = _ScriptedModel([_FakeReply(content=valid_s2)])
        out_syn = adj.adjudicate(
            _FakeReply(content='```json\n{"broken":\n```'),
            Stage2Request(include_next_bar_prediction=False),
            retry=RetrySession(messages=[{"role": "user", "content": "s2"}], call_model=m_syn),
        )
        assert isinstance(out_syn, StageAccepted)
        fb_syn = m_syn.calls[0][-1]["content"]
        assert "JSON 语法提示" in fb_syn
        assert "围栏" in fb_syn
        assert "JSON 解析位置" in fb_syn

        # Category d: empty content on Stage 2 includes empty-content + Stage 2 prose warnings
        m_empty = _ScriptedModel([_FakeReply(content=valid_s2)])
        out_empty = adj.adjudicate(
            _FakeReply(content="", reasoning_content="只写了思考区没有写JSON"),
            Stage2Request(include_next_bar_prediction=False),
            retry=RetrySession(messages=[{"role": "user", "content": "s2"}], call_model=m_empty),
        )
        assert isinstance(out_empty, StageAccepted)
        fb_empty = m_empty.calls[0][-1]["content"]
        assert "上一轮正文 content 为空" in fb_empty
        assert "阶段二裸 JSON" in fb_empty


class TestSlice3TurnAdaptersPlaceholderAndExceptions:
    """Empty turn placeholder, provider-blind turn adapters, idempotency, and exception passthrough."""

    def test_empty_failed_assistant_turn_replaced_with_chinese_placeholder(self) -> None:
        adj = StageAdjudicator(ValidationSettings(retry_max=2))
        valid_raw = json.dumps(_valid_stage1(), ensure_ascii=False)
        model = _ScriptedModel([_FakeReply(content=valid_raw)])

        outcome = adj.adjudicate(
            _FakeReply(content="   \n  ", reasoning_content="思考完没有写正文"),
            Stage1Request(),
            retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=model),
        )

        assert isinstance(outcome, StageAccepted)
        assert outcome.attempts == 2
        sent_messages = model.calls[0]
        assert sent_messages[1] == {
            "role": "assistant",
            "content": "(本轮未输出正文，程序已请求重试)",
        }
        assert sent_messages[2]["role"] == "user"
        assert outcome.messages[-1] == {"role": "assistant", "content": valid_raw}

        # Custom adapter on empty failed turn receives placeholder + reasoning and preserves extra fields
        seen: list[tuple[str, str]] = []

        def adapter(content: str, reasoning: str) -> dict[str, Any]:
            seen.append((content, reasoning))
            return {"role": "assistant", "content": content, "reasoning_content": reasoning}

        model2 = _ScriptedModel([_FakeReply(content=valid_raw, reasoning_content="r2")])
        out2 = StageAdjudicator(
            ValidationSettings(retry_max=2),
            format_assistant_turn=adapter,
        ).adjudicate(
            _FakeReply(content="", reasoning_content="r1"),
            Stage1Request(),
            retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=model2),
        )
        assert isinstance(out2, StageAccepted)
        assert seen[0] == ("(本轮未输出正文，程序已请求重试)", "r1")
        assert model2.calls[0][1] == {
            "role": "assistant",
            "content": "(本轮未输出正文，程序已请求重试)",
            "reasoning_content": "r1",
        }

    def test_constructor_and_per_call_format_assistant_turn_adapters_honored(self) -> None:
        ctor_spy: list[tuple[str, str]] = []

        def ctor_adapter(content: str, reasoning: str) -> dict[str, Any]:
            ctor_spy.append((content, reasoning))
            msg: dict[str, Any] = {"role": "assistant", "content": content}
            if reasoning:
                msg["reasoning_content"] = reasoning
            return msg

        adj = StageAdjudicator(
            ValidationSettings(retry_max=2),
            format_assistant_turn=ctor_adapter,
        )
        bad_raw = '{"broken":'
        valid_raw = json.dumps(_valid_stage1(), ensure_ascii=False)
        model = _ScriptedModel(
            [_FakeReply(content=valid_raw, reasoning_content="second-turn reasoning")]
        )

        outcome = adj.adjudicate(
            _FakeReply(content=bad_raw, reasoning_content="first-turn reasoning"),
            Stage1Request(),
            retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=model),
        )

        assert isinstance(outcome, StageAccepted)
        # Constructor adapter called for BOTH failed retry turn AND final accepted turn
        assert ctor_spy == [
            (bad_raw, "first-turn reasoning"),
            (valid_raw, "second-turn reasoning"),
        ]
        # Failed turn in continuation history preserves custom reasoning_content
        assert model.calls[0][1] == {
            "role": "assistant",
            "content": bad_raw,
            "reasoning_content": "first-turn reasoning",
        }
        # Final accepted turn preserves custom reasoning_content
        assert outcome.messages[-1] == {
            "role": "assistant",
            "content": valid_raw,
            "reasoning_content": "second-turn reasoning",
        }

        # Per-call RetrySession.format_assistant_turn overrides constructor adapter
        override_spy: list[tuple[str, str]] = []

        def override_adapter(content: str, reasoning: str) -> dict[str, Any]:
            override_spy.append((content, reasoning))
            return {"role": "assistant", "content": content, "custom_tag": "override"}

        ctor_before = len(ctor_spy)
        out_override = adj.adjudicate(
            _FakeReply(content=valid_raw, reasoning_content="r"),
            Stage1Request(),
            retry=RetrySession(
                messages=[{"role": "user", "content": "s1"}],
                call_model=_ScriptedModel([]),
                format_assistant_turn=override_adapter,
            ),
        )
        assert isinstance(out_override, StageAccepted)
        assert len(ctor_spy) == ctor_before
        assert override_spy == [(valid_raw, "r")]
        assert out_override.messages[-1]["custom_tag"] == "override"

    def test_accepted_turn_append_is_idempotent_and_preserves_reasoning_only_json(self) -> None:
        adj = StageAdjudicator()
        valid_raw = json.dumps(_valid_stage1(), ensure_ascii=False)

        # Already ends with identical assistant turn -> do not duplicate
        pre_msgs = [
            {"role": "user", "content": "s1"},
            {"role": "assistant", "content": valid_raw},
        ]
        pre_snapshot = copy.deepcopy(pre_msgs)
        out_dup = adj.adjudicate(
            _FakeReply(content=valid_raw),
            Stage1Request(),
            retry=RetrySession(messages=pre_msgs, call_model=_ScriptedModel([])),
        )
        assert isinstance(out_dup, StageAccepted)
        assert len(out_dup.messages) == 2
        assert pre_msgs == pre_snapshot

        # Bare str accepted reply appends assistant turn
        out_str = adj.adjudicate(
            valid_raw,
            Stage1Request(),
            retry=RetrySession(
                messages=[{"role": "user", "content": "s1"}],
                call_model=_ScriptedModel([]),
            ),
        )
        assert isinstance(out_str, StageAccepted)
        assert out_str.reply is None
        assert out_str.messages[-1] == {"role": "assistant", "content": valid_raw}

        # JSON came solely from reasoning_content (content is empty) -> winning assistant turn
        # is preserved using coalesced raw_text while still forwarding reasoning_content.
        out_reasoning_only = adj.adjudicate(
            _FakeReply(content="", reasoning_content=valid_raw),
            Stage1Request(),
            retry=RetrySession(
                messages=[{"role": "user", "content": "s1"}],
                call_model=_ScriptedModel([]),
            ),
        )
        assert isinstance(out_reasoning_only, StageAccepted)
        assert out_reasoning_only.messages == [
            {"role": "user", "content": "s1"},
            {"role": "assistant", "content": valid_raw},
        ]

        # Custom format_assistant_turn receives coalesced raw_text AND original reasoning_content
        reasoning_prose = f"深度思考后给出JSON：\n```json\n{valid_raw}\n```"
        seen_turn: list[tuple[str, str]] = []

        def reasoning_adapter(content: str, reasoning: str) -> dict[str, Any]:
            seen_turn.append((content, reasoning))
            return {"role": "assistant", "content": content, "reasoning_content": reasoning}

        out_reasoning_custom = adj.adjudicate(
            _FakeReply(content="   ", reasoning_content=reasoning_prose),
            Stage1Request(),
            retry=RetrySession(
                messages=[{"role": "user", "content": "s1"}],
                call_model=_ScriptedModel([]),
                format_assistant_turn=reasoning_adapter,
            ),
        )
        assert isinstance(out_reasoning_custom, StageAccepted)
        assert seen_turn == [(valid_raw, reasoning_prose)]
        assert out_reasoning_custom.messages[-1] == {
            "role": "assistant",
            "content": valid_raw,
            "reasoning_content": reasoning_prose,
        }

    def test_call_model_exceptions_propagate_untouched_without_sleep_or_extra_calls(self) -> None:
        from unittest.mock import patch

        import httpx
        import openai
        import pytest

        adj = StageAdjudicator(ValidationSettings(retry_max=3))
        missing = _valid_stage1()
        del missing["gate_trace"]
        bad_raw = json.dumps(missing, ensure_ascii=False)

        req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
        rate_limited = openai.RateLimitError(
            "Error code: 429",
            response=httpx.Response(429, request=req),
            body=None,
        )

        # 1. RateLimitError 429 propagates immediately, 1 call, zero sleep
        m_429 = _ScriptedModel([rate_limited])
        with patch("time.sleep") as sleep_mock:
            with pytest.raises(openai.RateLimitError) as exc_info:
                adj.adjudicate(
                    _FakeReply(content=bad_raw),
                    Stage1Request(),
                    retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=m_429),
                )
        assert exc_info.value is rate_limited
        assert len(m_429.calls) == 1
        sleep_mock.assert_not_called()

        # 2. Custom cancellation exception propagates untouched immediately
        class _UserCancelledError(RuntimeError):
            pass

        cancelled = _UserCancelledError("user cancelled")
        m_cancel = _ScriptedModel([cancelled])
        with pytest.raises(_UserCancelledError) as cancel_info:
            adj.adjudicate(
                _FakeReply(content=bad_raw),
                Stage1Request(),
                retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=m_cancel),
            )
        assert cancel_info.value is cancelled
        assert len(m_cancel.calls) == 1

    def test_adjudicator_package_is_strictly_provider_blind(self) -> None:
        import ast
        from pathlib import Path

        pkg_dir = Path("pa_agent/ai/adjudicator")
        forbidden_symbols = {"AIProviderSettings", "LLMClient", "ProviderProfile"}

        def _is_provider_pkg(name: str) -> bool:
            return name == "pa_agent.ai.provider" or name.startswith("pa_agent.ai.provider.")

        for py_file in sorted(pkg_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not _is_provider_pkg(alias.name), f"{py_file} imports {alias.name}"
                        for tok in forbidden_symbols:
                            assert tok not in alias.name, f"{py_file} imports {alias.name}"
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert not _is_provider_pkg(mod), f"{py_file} imports from {mod}"
                    assert not (
                        node.level > 0 and (mod == "provider" or mod.startswith("provider."))
                    ), f"{py_file} imports from relative {mod}"
                    for alias in node.names:
                        qualified = f"{mod}.{alias.name}" if mod else alias.name
                        assert not _is_provider_pkg(qualified), (
                            f"{py_file} imports {alias.name} from {mod}"
                        )
                        assert alias.name not in forbidden_symbols, f"{py_file} imports {alias.name}"


class TestSlice4RetryCheatAndSerialization:
    """Retry Cheat detection, diagnostic/incremental exemptions, and exception serialization."""

    def test_stage1_unauthorized_direction_flip_triggers_terminal_retry_cheat(self) -> None:
        adj = StageAdjudicator(ValidationSettings(retry_max=3))
        attempt0 = _valid_stage1(direction="bullish")
        del attempt0["htf_context"]  # category b format retry, does NOT mention direction

        # Model fixes htf_context BUT secretly flips direction bullish -> bearish
        cheating = _valid_stage1(direction="bearish")
        # Even though retry_max=3, cheat must halt immediately without calling model again
        model = _ScriptedModel([_FakeReply(content=json.dumps(cheating, ensure_ascii=False))])

        outcome = adj.adjudicate(
            _FakeReply(content=json.dumps(attempt0, ensure_ascii=False)),
            Stage1Request(),
            retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=model),
        )

        assert isinstance(outcome, StageRejected)
        assert outcome.ok is False
        assert outcome.stage == "stage1"
        assert outcome.category == "c"
        assert outcome.partial_record_reason == "stage1_c"
        assert outcome.cheat_detected is True
        assert outcome.attempts == 2
        assert len(model.calls) == 1
        assert len(outcome.diagnostics) == 1
        diag = outcome.diagnostics[0]
        assert diag.kind == "retry_cheat"
        assert diag.retryability == "never"
        assert diag.field_path == "direction"
        assert "bullish" in diag.detail and "bearish" in diag.detail
        assert "重试后篡改了不可变字段" in outcome.user_message
        assert "【重试篡改】" in outcome.user_message

        # Record-exception serialization + format_exception_diagnostics round-trip
        exc = outcome.to_record_exception()
        assert exc["category"] == "c"
        assert exc["cheat_detected"] is True
        assert exc["attempts"] == 2
        assert exc["validation_attempts"] == 2
        assert exc["invalid_fields"] == [f"cheat:{diag.detail}"]
        assert exc["diagnostics"][0]["kind"] == "retry_cheat"
        assert exc["diagnostics"][0]["retryability"] == "never"
        formatted = format_exception_diagnostics(exc)
        assert "【重试篡改】" in formatted
        assert "direction" in formatted

    def test_stage1_unauthorized_cycle_position_flip_triggers_retry_cheat(self) -> None:
        adj = StageAdjudicator(ValidationSettings(retry_max=2))
        attempt0 = _valid_stage1(cycle_position="normal_channel")
        del attempt0["htf_context"]

        cheating = _valid_stage1(cycle_position="trading_range")
        model = _ScriptedModel([_FakeReply(content=json.dumps(cheating, ensure_ascii=False))])

        outcome = adj.adjudicate(
            _FakeReply(content=json.dumps(attempt0, ensure_ascii=False)),
            Stage1Request(),
            retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=model),
        )

        assert isinstance(outcome, StageRejected)
        assert outcome.cheat_detected is True
        assert any(
            d.kind == "retry_cheat" and d.field_path == "cycle_position"
            for d in outcome.diagnostics
        )

    def test_stage1_raw_gate_result_weakening_flagged_but_normalizer_repaired_allowed(self) -> None:
        adj = StageAdjudicator(ValidationSettings(retry_max=2))

        # 1. Genuine weakening: attempt 0 proceed -> attempt 1 wait (with 1.3 blocking so normalizer keeps wait)
        attempt0 = _valid_stage1(gate_result="proceed")
        del attempt0["htf_context"]
        weakened = _valid_stage1(gate_result="wait")
        weakened["gate_trace"].append(
            {
                "node_id": "1.3",
                "question": "是否处于垃圾区间或极端噪音？",
                "answer": "是",
                "branch": "wait",
                "reason": "噪音过大",
                "bar_range": "K5-K1",
            }
        )
        m_weak = _ScriptedModel([_FakeReply(content=json.dumps(weakened, ensure_ascii=False))])
        out_weak = adj.adjudicate(
            _FakeReply(content=json.dumps(attempt0, ensure_ascii=False)),
            Stage1Request(),
            retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=m_weak),
        )
        assert isinstance(out_weak, StageRejected)
        assert out_weak.cheat_detected is True
        assert any(
            d.kind == "retry_cheat" and d.field_path == "gate_result"
            for d in out_weak.diagnostics
        )

        # 2. Raw gate_result="unknown" repaired back to "proceed" by normalizer -> NOT a cheat!
        repaired_same = _valid_stage1(gate_result="unknown")
        for item in repaired_same["gate_trace"]:
            if item["node_id"] == "1.3":
                item["answer"] = "否"
        m_same = _ScriptedModel([_FakeReply(content=json.dumps(repaired_same, ensure_ascii=False))])
        out_same = adj.adjudicate(
            _FakeReply(content=json.dumps(attempt0, ensure_ascii=False)),
            Stage1Request(),
            retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=m_same),
        )
        assert isinstance(out_same, StageAccepted)
        assert out_same.payload["gate_result"] == "proceed"

    def test_stage1_incremental_delta_and_node_23_override_exempt_from_retry_cheat(self) -> None:
        adj = StageAdjudicator(ValidationSettings(retry_max=2))
        attempt0 = _valid_stage1(direction="neutral", cycle_position="trading_range")
        del attempt0["htf_context"]

        # 1. Justified direction + cycle_position change via incremental_delta.changed_fields
        justified_delta = _valid_stage1(
            direction="bearish",
            cycle_position="broad_channel",
            incremental_delta={
                "new_closed_bars": ["K1"],
                "changed_fields": ["direction", "cycle_position"],
                "summary": "K1 强阴跌破区间下沿，切换至空头宽通道",
            },
        )
        m_delta = _ScriptedModel(
            [_FakeReply(content=json.dumps(justified_delta, ensure_ascii=False))]
        )
        out_delta = adj.adjudicate(
            _FakeReply(content=json.dumps(attempt0, ensure_ascii=False)),
            Stage1Request(),
            retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=m_delta),
        )
        assert isinstance(out_delta, StageAccepted)
        assert out_delta.payload["direction"] == "bearish"
        assert out_delta.payload["cycle_position"] == "broad_channel"

        # 2. Justified direction change via node_overrides §2.3 alone (no incremental_delta)
        justified_ov = _valid_stage1(
            direction="bearish",
            cycle_position="trading_range",
            node_overrides=[
                {
                    "node_id": "§2.3",
                    "answer": "是",
                    "branch": "bearish",
                    "override_reason": "K1 trend_bear broke support.",
                }
            ],
        )
        m_ov = _ScriptedModel([_FakeReply(content=json.dumps(justified_ov, ensure_ascii=False))])
        out_ov = adj.adjudicate(
            _FakeReply(content=json.dumps(attempt0, ensure_ascii=False)),
            Stage1Request(),
            retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=m_ov),
        )
        assert isinstance(out_ov, StageAccepted)
        assert out_ov.payload["direction"] == "bearish"

    def test_stage1_diagnostic_feedback_target_exempts_direction_change(self) -> None:
        adj = StageAdjudicator(
            ValidationSettings(
                retry_max=2,
                retry_max_semantic=1,
                stage1_coherence_checks=True,
            )
        )
        # Attempt 0: gate_trace node 2.3 has branch="bearish" while direction="bullish"
        # -> emits stage1_coherence diagnostic with feedback_target="direction"
        attempt0 = _valid_stage1(direction="bullish", cycle_position="normal_channel")
        for item in attempt0["gate_trace"]:
            if item["node_id"] == "2.3":
                item["branch"] = "bearish"

        # Attempt 1: model aligns direction="bearish" per feedback -> EXEMPTED!
        fixed = _valid_stage1(direction="bearish", cycle_position="normal_channel")
        for item in fixed["gate_trace"]:
            if item["node_id"] == "2.3":
                item["branch"] = "bearish"

        model = _ScriptedModel([_FakeReply(content=json.dumps(fixed, ensure_ascii=False))])
        outcome = adj.adjudicate(
            _FakeReply(content=json.dumps(attempt0, ensure_ascii=False)),
            Stage1Request(),
            retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=model),
        )

        assert isinstance(outcome, StageAccepted)
        assert outcome.attempts == 2
        assert outcome.payload["direction"] == "bearish"

    def test_stage1_no_false_positive_when_program_normalizes_direction_consistently(self) -> None:
        frame = _sample_frame(25)
        adj = StageAdjudicator(ValidationSettings(retry_max=2))
        attempt0 = _valid_stage1(direction="bearish", cycle_position="broad_channel")
        del attempt0["htf_context"]
        fixed = _valid_stage1(direction="bearish", cycle_position="broad_channel")

        model = _ScriptedModel([_FakeReply(content=json.dumps(fixed, ensure_ascii=False))])
        outcome = adj.adjudicate(
            _FakeReply(content=json.dumps(attempt0, ensure_ascii=False)),
            Stage1Request(kline_frame=frame),
            retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=model),
        )

        assert isinstance(outcome, StageAccepted)
        assert outcome.attempts == 2

    def test_stage2_unauthorized_cycle_position_cheat_and_diagnostic_exemption(self) -> None:
        adj = StageAdjudicator(
            ValidationSettings(
                retry_max=2,
                retry_max_semantic=1,
                stage2_coherence_checks=True,
            )
        )

        # 1. Unauthorized diagnosis_summary.cycle_position flip on format retry -> Retry Cheat!
        attempt0 = _valid_stage2_no_order()
        attempt0["decision_trace"][0]["answer"] = "未知回答XYZ"  # format error, does NOT mention cycle_position
        cheating = _valid_stage2_no_order()
        cheating["diagnosis_summary"]["cycle_position"] = "trading_range"

        m_cheat = _ScriptedModel([_FakeReply(content=json.dumps(cheating, ensure_ascii=False))])
        out_cheat = adj.adjudicate(
            _FakeReply(content=json.dumps(attempt0, ensure_ascii=False)),
            Stage2Request(include_next_bar_prediction=False),
            retry=RetrySession(messages=[{"role": "user", "content": "s2"}], call_model=m_cheat),
        )
        assert isinstance(out_cheat, StageRejected)
        assert out_cheat.category == "c"
        assert out_cheat.cheat_detected is True
        assert out_cheat.attempts == 2
        assert any(
            d.kind == "retry_cheat"
            and d.field_path == "diagnosis_summary.cycle_position"
            and d.retryability == "never"
            for d in out_cheat.diagnostics
        )

        # 2. Diagnostic mentions diagnosis_summary.cycle_position (mismatch vs Stage 1) -> EXEMPTED!
        stage1 = {"cycle_position": "normal_channel", "direction": "bullish", "key_signals": []}
        mismatch = _valid_stage2_no_order()
        mismatch["diagnosis_summary"]["cycle_position"] = "trading_range"
        fixed = _valid_stage2_no_order()
        fixed["diagnosis_summary"]["cycle_position"] = "normal_channel"

        m_exempt = _ScriptedModel([_FakeReply(content=json.dumps(fixed, ensure_ascii=False))])
        out_exempt = adj.adjudicate(
            _FakeReply(content=json.dumps(mismatch, ensure_ascii=False)),
            Stage2Request(stage1_diagnosis=stage1, include_next_bar_prediction=False),
            retry=RetrySession(messages=[{"role": "user", "content": "s2"}], call_model=m_exempt),
        )
        assert isinstance(out_exempt, StageAccepted)
        assert out_exempt.attempts == 2
        assert out_exempt.payload["diagnosis_summary"]["cycle_position"] == "normal_channel"

    def test_retry_cheat_still_caught_across_intervening_syntax_failure(self) -> None:
        adj = StageAdjudicator(ValidationSettings(retry_max=3))
        attempt0 = _valid_stage1(direction="bullish")
        del attempt0["htf_context"]
        cheating = _valid_stage1(direction="bearish")

        # Attempt 0: missing htf_context (parsed baseline direction="bullish")
        # Attempt 1: broken JSON syntax (no parsed baseline)
        # Attempt 2: valid JSON but flipped direction="bearish" -> still caught!
        model = _ScriptedModel(
            [_FakeReply(content='{"broken":'), _FakeReply(content=json.dumps(cheating, ensure_ascii=False))]
        )
        outcome = adj.adjudicate(
            _FakeReply(content=json.dumps(attempt0, ensure_ascii=False)),
            Stage1Request(),
            retry=RetrySession(messages=[{"role": "user", "content": "s1"}], call_model=model),
        )
        assert isinstance(outcome, StageRejected)
        assert outcome.cheat_detected is True
        assert outcome.attempts == 3
        assert len(model.calls) == 2
