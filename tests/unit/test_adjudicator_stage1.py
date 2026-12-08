"""Seam-level behavioral tests for Stage 1 (Market Diagnosis) adjudication (T2 / #13).

All tests cross the public StageAdjudicator.adjudicate(reply, Stage1Request(...)) seam
with zero mocks.
"""
from __future__ import annotations

import copy
import json
from typing import Any

from pa_agent.ai.adjudicator import (
    Stage1Request,
    StageAccepted,
    StageAdjudicator,
    StageRejected,
)
from pa_agent.config.settings import ValidationSettings
from pa_agent.data.base import IndicatorBundle, KlineBar, KlineFrame
from tests.fixtures.gate_trace import (
    make_bar_by_bar_summary,
    make_mandatory_gate_trace_proceed,
)


def _valid_stage1_dict(**overrides: Any) -> dict[str, Any]:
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
        "gate_trace": make_mandatory_gate_trace_proceed(max_seq=20),
        "gate_result": "proceed",
    }
    base.update(overrides)
    return base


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
        self.raw: dict[str, Any] = {}
        self.usage = _FakeUsage(completion_tokens=completion_tokens)


class TestStage1SingleShotBasics:
    """Slice 1: Happy path, syntax/fences/reasoning fallback, schema b/c diagnostics."""

    def test_accepts_valid_stage1_json_string_and_model_reply(self) -> None:
        adj = StageAdjudicator()
        raw_dict = _valid_stage1_dict()
        raw_text = json.dumps(raw_dict, ensure_ascii=False)

        out = adj.adjudicate(raw_text, Stage1Request())
        assert isinstance(out, StageAccepted)
        assert out.ok is True
        assert out.stage == "stage1"
        assert out.attempts == 1
        assert out.messages == []
        assert out.reply is None
        assert out.payload["cycle_position"] == "normal_channel"
        assert out.payload["direction"] == "bullish"
        assert out.payload["gate_result"] == "proceed"

        # Reasoning fallback when content is prose and reasoning holds JSON
        reply = _FakeReply(
            content="以下是阶段一诊断说明（正文非JSON）",
            reasoning_content=f"```json\n{raw_text}\n```",
            completion_tokens=512,
        )
        out_reply = adj.adjudicate(reply, Stage1Request())
        assert isinstance(out_reply, StageAccepted)
        assert out_reply.reply is reply
        assert out_reply.payload["cycle_position"] == "normal_channel"

    def test_rejects_missing_required_fields_as_category_b_format_retryable(self) -> None:
        adj = StageAdjudicator()
        incomplete = _valid_stage1_dict()
        del incomplete["gate_trace"]
        del incomplete["htf_context"]

        out = adj.adjudicate(json.dumps(incomplete, ensure_ascii=False), Stage1Request())
        assert isinstance(out, StageRejected)
        assert out.ok is False
        assert out.stage == "stage1"
        assert out.category == "b"
        assert out.partial_record_reason == "stage1_b"
        assert all(d.kind == "missing_field" and d.missing for d in out.diagnostics)
        assert all(d.retryability == "format" for d in out.diagnostics)
        missing_paths = {d.field_path for d in out.diagnostics}
        assert {"gate_trace", "htf_context"} <= missing_paths
        assert "缺少字段" in out.user_message
        exc = out.to_record_exception()
        assert set(exc["missing_fields"]) >= {"gate_trace", "htf_context"}
        assert exc["invalid_fields"] == []

    def test_rejects_invalid_enum_and_conditional_schema_as_category_c(self) -> None:
        adj = StageAdjudicator()
        bad = _valid_stage1_dict(
            cycle_position="spike",
            spike_stage=None,
            direction="sideways_invalid",
            node_overrides=[
                {
                    "node_id": "2.3",
                    "answer": "空头",
                    "override_reason": "尝试覆盖",
                }
            ],
        )

        out = adj.adjudicate(json.dumps(bad, ensure_ascii=False), Stage1Request())
        assert isinstance(out, StageRejected)
        assert out.category == "c"
        by_path = {d.field_path: d for d in out.diagnostics}

        # Top-level direction enum error carries allowed_values & feedback_target
        assert "direction" in by_path
        dir_diag = by_path["direction"]
        assert dir_diag.kind == "schema"
        assert dir_diag.retryability == "never"
        assert set(dir_diag.allowed_values) == {"bullish", "bearish", "neutral"}
        assert dir_diag.feedback_target == "direction"

        # node_overrides.0.answer is format-retryable with targeted hint_key
        assert "node_overrides.0.answer" in by_path
        ov_diag = by_path["node_overrides.0.answer"]
        assert ov_diag.kind == "schema"
        assert ov_diag.retryability == "format"
        assert ov_diag.hint_key == "stage1_node_overrides_answer"
        assert "是" in ov_diag.allowed_values

        # Conditional schema: spike requires non-null spike_stage
        assert "spike_stage" in by_path

    def test_truncated_stage1_json_repaired_when_enabled_and_rejected_when_disabled(
        self,
    ) -> None:
        base = _valid_stage1_dict()
        del base["gate_trace"]
        del base["gate_result"]
        truncated = json.dumps(base, ensure_ascii=False)[:-1] + ","

        # Enabled (default): Phase 1 injects minimal gate_trace + gate_result="unknown"
        adj_repair = StageAdjudicator(
            ValidationSettings(disable_truncation_repair=False)
        )
        out_ok = adj_repair.adjudicate(truncated, Stage1Request())
        assert isinstance(out_ok, StageAccepted)
        assert out_ok.payload["gate_result"] == "unknown"
        assert "repaired_truncated_json" in out_ok.repairs

        # Disabled: Phase 1 rejects as category a with enriched truncation hint
        adj_strict = StageAdjudicator(
            ValidationSettings(disable_truncation_repair=True)
        )
        reply = _FakeReply(content=truncated, reasoning_content="思考中", completion_tokens=4096)
        out_err = adj_strict.adjudicate(reply, Stage1Request())
        assert isinstance(out_err, StageRejected)
        assert out_err.category == "a"
        assert "被截断" in out_err.user_message
        assert "completion_tokens≈4096" in out_err.user_message

    def test_caller_previous_stage1_is_never_mutated(self) -> None:
        adj = StageAdjudicator()
        prev = {"cycle_position": "trading_range", "direction": "neutral"}
        prev_snapshot = copy.deepcopy(prev)

        out = adj.adjudicate(
            json.dumps(_valid_stage1_dict(), ensure_ascii=False),
            Stage1Request(incremental_new_bar_count=0, previous_stage1=prev),
        )
        assert isinstance(out, StageAccepted)
        assert prev == prev_snapshot
        assert "incremental_delta" not in out.payload


class TestStage1StructurePatternAndRoutingNormalization:
    """Slice 2: Unwrap, misplaced pattern rescue, strategy aliases/routing, hoist, climax_risk."""

    def test_unwraps_nested_stage1_diagnosis_and_preserves_top_level_incremental_delta(
        self,
    ) -> None:
        adj = StageAdjudicator()
        wrapped = {
            "meta": {"version": 1},
            "stage1_diagnosis": _valid_stage1_dict(),
            "incremental_delta": {
                "new_closed_bars": ["K1"],
                "changed_fields": [],
                "summary": "结构延续。",
            },
        }
        out = adj.adjudicate(json.dumps(wrapped, ensure_ascii=False), Stage1Request())
        assert isinstance(out, StageAccepted)
        assert out.payload["cycle_position"] == "normal_channel"
        assert out.payload["incremental_delta"]["new_closed_bars"] == ["K1"]
        assert "stage1_diagnosis" not in out.payload

    def test_rescues_misplaced_triangle_and_wedge_patterns_from_cycle_position(
        self,
    ) -> None:
        adj = StageAdjudicator()

        for triangle in (
            "ascending_triangle",
            "descending_triangle",
            "symmetrical_triangle",
            "expanding_triangle",
        ):
            raw = _valid_stage1_dict(
                cycle_position=triangle,
                direction="bearish",
                detected_patterns=["breakout_failure"],
            )
            del raw["strategy_files_needed"]
            out = adj.adjudicate(json.dumps(raw, ensure_ascii=False), Stage1Request())
            assert isinstance(out, StageAccepted), f"Expected accepted for {triangle}: {out}"
            assert out.payload["cycle_position"] == "trading_range"
            assert triangle in out.payload["detected_patterns"]
            assert "breakout_failure" in out.payload["detected_patterns"]
            assert "文件27-三角形与收敛形态.txt" in out.payload["strategy_files_needed"]

        # Wedge rescues to broad_channel
        wedge_raw = _valid_stage1_dict(cycle_position="wedge", detected_patterns=[])
        out_wedge = adj.adjudicate(json.dumps(wedge_raw, ensure_ascii=False), Stage1Request())
        assert isinstance(out_wedge, StageAccepted)
        assert out_wedge.payload["cycle_position"] == "broad_channel"
        assert "wedge" in out_wedge.payload["detected_patterns"]

        # Unknown non-pattern cycle_position is NOT rescued and fails schema
        unknown_raw = _valid_stage1_dict(cycle_position="totally_bogus_cycle")
        out_bad = adj.adjudicate(json.dumps(unknown_raw, ensure_ascii=False), Stage1Request())
        assert isinstance(out_bad, StageRejected)
        assert out_bad.category == "c"
        assert any(d.field_path == "cycle_position" for d in out_bad.diagnostics)

    def test_maps_recommended_strategy_files_and_strategy_file_aliases(self) -> None:
        adj = StageAdjudicator()

        # recommended_strategy_files -> strategy_files_needed with alias mapping
        rec_raw = _valid_stage1_dict()
        del rec_raw["strategy_files_needed"]
        rec_raw["recommended_strategy_files"] = ["下跌通道策略", "宽通道交易策略.txt"]
        out_rec = adj.adjudicate(json.dumps(rec_raw, ensure_ascii=False), Stage1Request())
        assert isinstance(out_rec, StageAccepted)
        assert out_rec.payload["strategy_files_needed"] == [
            "下跌通道交易策略.txt",
            "文件13-窄通道与宽通道策略.txt",
        ]

        # Direct strategy_files_needed alias deduplication
        alias_raw = _valid_stage1_dict(
            strategy_files_needed=[
                "交易区间分析识别.txt",
                "交易区间交易策略.txt",
                "宽通道分析识别.txt",
                "宽通道交易策略.txt",
            ]
        )
        out_alias = adj.adjudicate(json.dumps(alias_raw, ensure_ascii=False), Stage1Request())
        assert isinstance(out_alias, StageAccepted)
        assert out_alias.payload["strategy_files_needed"] == [
            "震荡区间分析识别.txt",
            "震荡区间交易策略.txt",
            "文件13-窄通道与宽通道策略.txt",
        ]

    def test_hoists_nested_bar_by_bar_summary_syncs_patterns_and_derives_climax_risk(
        self,
    ) -> None:
        adj = StageAdjudicator()
        nested = [
            {
                "bar": "K1",
                "role": "noise",
                "bar_type": "outside_bull",
                "context_effect": "weakens_bear",
                "follow_through": "pending",
                "trapped_side": "none",
                "reason": "外包阳线",
            }
        ]
        raw = _valid_stage1_dict(
            key_signals=["Low2 short count setup"],
            detected_patterns=["climax_warning"],
            bar_analysis={"always_in": "long", "bar_by_bar_summary": nested},
        )
        del raw["bar_by_bar_summary"]

        out = adj.adjudicate(json.dumps(raw, ensure_ascii=False), Stage1Request())
        assert isinstance(out, StageAccepted)
        assert out.payload["bar_by_bar_summary"] == nested
        assert "bar_by_bar_summary" not in (out.payload.get("bar_analysis") or {})
        assert "l2" in out.payload["detected_patterns"]
        assert out.payload["climax_risk"] == "warning"

        # climax_triggered -> triggered; absent -> none
        raw_trig = _valid_stage1_dict(detected_patterns=["climax_triggered"])
        out_trig = adj.adjudicate(json.dumps(raw_trig, ensure_ascii=False), Stage1Request())
        assert isinstance(out_trig, StageAccepted)
        assert out_trig.payload["climax_risk"] == "triggered"

        raw_none = _valid_stage1_dict(detected_patterns=[])
        out_none = adj.adjudicate(json.dumps(raw_none, ensure_ascii=False), Stage1Request())
        assert isinstance(out_none, StageAccepted)
        assert out_none.payload["climax_risk"] == "none"


class TestStage1CanonicalAliasNormalization:
    """Slice 3: Single canonical alias table across signal_bar, bar_by_bar, transition_risk."""

    def test_reconciled_signal_bar_quality_aliases_and_null_inference(self) -> None:
        adj = StageAdjudicator()

        # Previously drifted Stage 1/2 signal_bar.quality variants resolve consistently
        for raw_quality, expected in (
            ("low", "weak"),
            ("high", "strong"),
            ("moderate", "medium"),
            ("valid", "medium"),
            ("valid（满足条件）", "medium"),
            ("有效", "medium"),
            ("弱", "weak"),
            ("中", "medium"),
            ("强", "strong"),
            ("无效", "invalid"),
            ("bad", "invalid"),
        ):
            raw = _valid_stage1_dict(
                bar_analysis={
                    "always_in": "long",
                    "last_closed_bar": "K1",
                    "bar_type": "trend_bull",
                    "signal_bar": {
                        "bar": "K1",
                        "quality": raw_quality,
                        "reason": "信号棒测试",
                    },
                }
            )
            out = adj.adjudicate(json.dumps(raw, ensure_ascii=False), Stage1Request())
            assert isinstance(out, StageAccepted), f"Failed for quality={raw_quality!r}: {out}"
            assert out.payload["bar_analysis"]["signal_bar"]["quality"] == expected

        # bar=None with quality=None -> invalid
        raw_null_q = _valid_stage1_dict(
            bar_analysis={
                "always_in": "neutral",
                "last_closed_bar": "K1",
                "bar_type": "inside",
                "signal_bar": {
                    "bar": None,
                    "quality": None,
                    "reason": "当前无有效信号棒",
                },
            }
        )
        out_null_q = adj.adjudicate(json.dumps(raw_null_q, ensure_ascii=False), Stage1Request())
        assert isinstance(out_null_q, StageAccepted)
        assert out_null_q.payload["bar_analysis"]["signal_bar"]["quality"] == "invalid"

        # signal_bar=None inferred from bar_by_bar_summary item with role=signal
        raw_null_sb = _valid_stage1_dict(
            direction="bearish",
            bar_analysis={
                "always_in": "short",
                "last_closed_bar": "K1",
                "bar_type": "doji",
                "signal_bar": None,
            },
            bar_by_bar_summary=[
                {
                    "bar": "K7",
                    "role": "signal",
                    "bar_type": "trend_bear",
                    "context_effect": "strengthens_bear",
                    "follow_through": "yes",
                    "trapped_side": "none",
                    "reason": "空头最强信号棒",
                },
                {
                    "bar": "K1",
                    "role": "trap",
                    "bar_type": "doji",
                    "context_effect": "strengthens_bear",
                    "follow_through": "pending",
                    "trapped_side": "bulls",
                    "reason": "高开长上影测试失败",
                },
            ],
        )
        out_sb = adj.adjudicate(json.dumps(raw_null_sb, ensure_ascii=False), Stage1Request())
        assert isinstance(out_sb, StageAccepted)
        sb = out_sb.payload["bar_analysis"]["signal_bar"]
        assert sb["bar"] == "K7"
        assert sb["quality"] == "strong"

    def test_normalizes_bar_type_role_context_effect_trapped_side_and_transition_risk(
        self,
    ) -> None:
        adj = StageAdjudicator()
        raw = _valid_stage1_dict(
            market_phase="transitioning",
            transition_risk="moderate",
            bar_analysis={
                "always_in": "long",
                "last_closed_bar": "K1",
                "bar_type": "ine",
                "signal_bar": {"bar": "K1", "quality": "moderate", "reason": "内包回调"},
            },
            bar_by_bar_summary=[
                {
                    "bar": "K4",
                    "role": "reversal_attempt",
                    "bar_type": "trend_bull（强阳）",
                    "context_effect": "strengthen_bull",
                    "follow_through": "yes",
                    "trapped_side": None,
                    "reason": "反转尝试",
                },
                {
                    "bar": "K3",
                    "role": "breakout_test",
                    "bar_type": "doj",
                    "context_effect": "strengthens_bash",
                    "follow_through": "no",
                    "trapped_side": "weird_side",
                    "reason": "回测突破位",
                },
                {
                    "bar": "K2",
                    "role": "trend_bull",
                    "bar_type": "outsidebull",
                    "context_effect": "strengthen_bear",
                    "follow_through": "yes",
                    "trapped_side": "BULLS",
                    "reason": "趋势棒",
                },
                {
                    "bar": "K1",
                    "role": "follow-through",
                    "bar_type": "inside",
                    "context_effect": "weaken_bull",
                    "follow_through": "pending",
                    "trapped_side": "",
                    "reason": "跟随内包",
                },
            ],
        )

        out = adj.adjudicate(json.dumps(raw, ensure_ascii=False), Stage1Request())
        assert isinstance(out, StageAccepted), out
        assert out.payload["transition_risk"] == "medium"
        assert out.payload["bar_analysis"]["bar_type"] == "inside"
        assert out.payload["bar_analysis"]["signal_bar"]["quality"] == "medium"

        rows = out.payload["bar_by_bar_summary"]
        assert rows[0]["role"] == "signal"
        assert rows[0]["bar_type"] == "trend_bull"
        assert rows[0]["context_effect"] == "strengthens_bull"
        assert rows[0]["trapped_side"] == "none"

        assert rows[1]["role"] == "test"
        assert rows[1]["bar_type"] == "doji"
        assert rows[1]["context_effect"] == "strengthens_bear"
        assert rows[1]["trapped_side"] == "unknown"

        assert rows[2]["role"] == "structure"
        assert rows[2]["bar_type"] == "outside_bull"
        assert rows[2]["context_effect"] == "strengthens_bear"
        assert rows[2]["trapped_side"] == "bulls"

        assert rows[3]["role"] == "confirmation"
        assert rows[3]["context_effect"] == "weakens_bull"
        assert rows[3]["trapped_side"] == "none"


class TestStage1GateTraceNormalization:
    """Slice 4: Gate-trace answer/branch/range repairs, gate_end strip, gate_result repair."""

    def test_normalizes_gate_22_23_answers_strips_gate_end_and_program_ref_blocks(
        self,
    ) -> None:
        adj = StageAdjudicator(ValidationSettings(normalization_mode="strict"))
        long_prog = "程序长块" * 30
        raw = _valid_stage1_dict(
            direction="bearish",
            gate_result="proceed",
            gate_trace=[
                {
                    "node_id": "1.3",
                    "question": "q",
                    "answer": "否",
                    "reason": f"AI简述【程序参考数据（K5-K1）：{long_prog}】",
                    "bar_range": "K1-K5",
                },
                {
                    "node_id": "2.2",
                    "question": "长程大背景方向与近期方向的关系？",
                    "answer": "冲突",
                    "branch": "neutral_background",
                    "reason": "长程空头背景，近期K8反弹",
                    "bar_range": "K1,K5",
                },
                {
                    "node_id": "2.3",
                    "question": "当前方向是多头还是空头？",
                    "answer": "中性",
                    "branch": "bearish",
                    "reason": "波段高低点下移，判定为空头。",
                    "bar_range": "K10-K1",
                },
                {
                    "node_id": "2.5",
                    "question": "惯性强度",
                    "answer": "否",
                    "reason": f"惯性不足【程序参考数据（K8-K1）：{long_prog}】",
                    "bar_range": "K8-K1",
                },
                {
                    "node_id": "gate_end",
                    "question": "闸门是否通过？",
                    "answer": "proceed",
                    "reason": "闸门通过",
                    "bar_range": "K8-K1",
                },
            ],
        )

        out = adj.adjudicate(json.dumps(raw, ensure_ascii=False), Stage1Request())
        assert isinstance(out, StageAccepted), out
        trace = out.payload["gate_trace"]
        assert [t["node_id"] for t in trace] == ["1.3", "2.2", "2.3", "2.5"]
        # 1.3: reversed bar_range fixed & program ref block stripped & canonical question
        assert trace[0]["bar_range"] == "K5-K1"
        assert "程序参考数据" not in trace[0]["reason"]
        assert trace[0]["reason"].startswith("AI简述")
        assert trace[0]["question"] != "q"
        # 2.2: 冲突 -> 是, existing branch preserved, comma range expanded for K8 in reason
        assert trace[1]["answer"] == "是"
        assert trace[1]["branch"] == "neutral_background"
        assert trace[1]["bar_range"] == "K8-K1"
        # 2.3: 中性 with bearish branch -> 是
        assert trace[2]["answer"] == "是"
        assert trace[2]["branch"] == "bearish"
        # 2.5: program ref stripped + proceed rationale appended
        assert "程序参考数据" not in trace[3]["reason"]
        assert "进入阶段二" in trace[3]["reason"] or "闸门通过" in trace[3]["reason"]

    def test_gate_23_directional_answer_and_lenient_12_branch_sync(self) -> None:
        raw = _valid_stage1_dict(
            cycle_position="broad_channel",
            direction="bearish",
            gate_trace=[
                {
                    "node_id": "1.2",
                    "question": "是否能识别市场周期？",
                    "answer": "是",
                    "branch": "yes",
                    "reason": "宽通道",
                    "bar_range": "K19-K1",
                },
                {
                    "node_id": "2.2",
                    "question": "背景关系",
                    "answer": "中立",
                    "reason": "中性背景",
                    "bar_range": "K20-K1",
                },
                {
                    "node_id": "2.3",
                    "question": "当前方向是多头还是空头？",
                    "answer": "空头",
                    "reason": "EMA下倾",
                    "bar_range": "K20-K1",
                },
            ],
        )

        # Lenient mode syncs generic 1.2 branch='yes' -> cycle_position
        adj_lenient = StageAdjudicator(ValidationSettings(normalization_mode="lenient"))
        out_lenient = adj_lenient.adjudicate(
            json.dumps(raw, ensure_ascii=False), Stage1Request()
        )
        assert isinstance(out_lenient, StageAccepted), out_lenient
        t_len = {t["node_id"]: t for t in out_lenient.payload["gate_trace"]}
        assert t_len["1.2"]["branch"] == "broad_channel"
        assert t_len["2.2"]["answer"] == "中性"
        assert t_len["2.3"]["answer"] == "是"
        assert t_len["2.3"]["branch"] == "bearish"

        # Strict mode still maps 2.2/2.3 answers, but leaves 1.2 branch='yes' untouched
        adj_strict = StageAdjudicator(ValidationSettings(normalization_mode="strict"))
        out_strict = adj_strict.adjudicate(
            json.dumps(raw, ensure_ascii=False), Stage1Request()
        )
        assert isinstance(out_strict, StageAccepted), out_strict
        t_str = {t["node_id"]: t for t in out_strict.payload["gate_trace"]}
        assert t_str["1.2"]["branch"] == "yes"
        assert t_str["2.3"]["answer"] == "是"
        assert t_str["2.3"]["branch"] == "bearish"

    def test_repairs_gate_result_unknown_to_proceed_unless_12_or_13_blocks(self) -> None:
        adj = StageAdjudicator()

        # 1.2=是 and 1.3=否 -> unknown repaired to proceed
        non_blocking = _valid_stage1_dict(
            gate_result="unknown",
            gate_trace=[
                {"node_id": "1.2", "question": "q", "answer": "是", "reason": "清晰", "bar_range": "K10-K1"},
                {"node_id": "1.3", "question": "q", "answer": "否", "reason": "不混乱", "bar_range": "K5-K1"},
                {"node_id": "2.5", "question": "q", "answer": "中性", "reason": "惯性一般", "bar_range": "K3-K1"},
            ],
        )
        out_repaired = adj.adjudicate(
            json.dumps(non_blocking, ensure_ascii=False), Stage1Request()
        )
        assert isinstance(out_repaired, StageAccepted)
        assert out_repaired.payload["gate_result"] == "proceed"

        # 1.3=是 (chaotic) -> unknown preserved
        chaotic = _valid_stage1_dict(
            gate_result="unknown",
            gate_trace=[
                {"node_id": "1.2", "question": "q", "answer": "是", "reason": "周期", "bar_range": "K10-K1"},
                {"node_id": "1.3", "question": "q", "answer": "是", "reason": "极端混乱", "bar_range": "K5-K1"},
                {"node_id": "2.5", "question": "q", "answer": "否", "reason": "观望", "bar_range": "K3-K1"},
            ],
        )
        out_kept = adj.adjudicate(json.dumps(chaotic, ensure_ascii=False), Stage1Request())
        assert isinstance(out_kept, StageAccepted)
        assert out_kept.payload["gate_result"] == "unknown"


def _make_bull_trend_frame(n: int = 25) -> KlineFrame:
    """Build a synthetic n-bar bullish KlineFrame where each bar is a clear trend_bull."""
    bars = tuple(
        KlineBar(
            seq=i + 1,
            ts_open=float(1_000_000 - i * 60_000),
            open=2000.0 - i * 2.0,
            high=2010.0 - i * 2.0,
            low=1999.0 - i * 2.0,
            close=2009.0 - i * 2.0,
            volume=10.0,
            closed=True,
        )
        for i in range(n)
    )
    return KlineFrame(
        symbol="XAUUSD",
        timeframe="15m",
        bars=bars,
        snapshot_ts_local_ms=1,
        indicators=IndicatorBundle(
            ema20=tuple(1990.0 - i * 2.0 for i in range(n)),
            atr14=tuple([10.0] * n),
        ),
    )


class TestStage1FrameNormalizationAndIncrementalDelta:
    """Slice 5: DecisionNodeEngine, padding, bar-type auto-fix in Normalize, delta, S/R, risk caps."""

    def test_pads_bar_by_bar_summary_to_five_bars_with_kline_frame(self) -> None:
        adj = StageAdjudicator()
        frame = _make_bull_trend_frame(25)
        summary = [
            {
                "bar": f"K{i}",
                "role": "structure",
                "bar_type": "trend_bull",
                "context_effect": "strengthens_bull",
                "follow_through": "pending" if i == 1 else "yes",
                "trapped_side": "none",
                "reason": f"棒K{i}",
            }
            for i in (3, 2, 1)
        ]
        raw = _valid_stage1_dict(bar_by_bar_summary=summary)
        out = adj.adjudicate(
            json.dumps(raw, ensure_ascii=False),
            Stage1Request(kline_frame=frame),
        )
        assert isinstance(out, StageAccepted), out
        bars = [item["bar"] for item in out.payload["bar_by_bar_summary"]]
        assert bars == ["K5", "K4", "K3", "K2", "K1"]
        assert "program_features" in out.payload
        assert any(r.startswith("padded_bar_by_bar_summary") for r in out.repairs)

    def test_auto_fixes_opposite_bar_type_strictly_during_normalization(self) -> None:
        """Model writes trend_bear on a clear trend_bull bar -> fixed in Normalize before rules."""
        adj = StageAdjudicator(
            ValidationSettings(
                normalization_mode="lenient",
                stage1_coherence_checks=True,
                strict_bar_by_bar_features=True,
            )
        )
        frame = _make_bull_trend_frame(25)
        raw = _valid_stage1_dict()
        # K1 is a strong trend_bull bar in _make_bull_trend_frame; model mislabels it trend_bear
        raw["bar_by_bar_summary"][0]["bar_type"] = "trend_bear"

        out = adj.adjudicate(
            json.dumps(raw, ensure_ascii=False),
            Stage1Request(kline_frame=frame),
        )
        assert isinstance(out, StageAccepted), out
        k1_row = next(r for r in out.payload["bar_by_bar_summary"] if r["bar"] == "K1")
        assert k1_row["bar_type"] == "trend_bull"
        assert any("auto_fixed_bar_type:K1" in r for r in out.repairs)

    def test_synthesizes_incremental_delta_only_when_new_bar_count_positive(self) -> None:
        adj = StageAdjudicator()
        prev = {
            "cycle_position": "trading_range",
            "direction": "neutral",
            "diagnosis_confidence": 70,
            "gate_result": "proceed",
        }
        prev_snapshot = copy.deepcopy(prev)

        raw = _valid_stage1_dict(
            cycle_position="trending_tr",
            direction="bullish",
            diagnosis_confidence=60,
            risk_warning="相对上一轮：新增K1突破，方向由中性转偏多。",
        )

        # incremental_new_bar_count == 0 -> previous_stage1 ignored, no delta synthesized
        out_zero = adj.adjudicate(
            json.dumps(raw, ensure_ascii=False),
            Stage1Request(incremental_new_bar_count=0, previous_stage1=prev),
        )
        assert isinstance(out_zero, StageAccepted)
        assert "incremental_delta" not in out_zero.payload
        assert prev == prev_snapshot

        # incremental_new_bar_count == 1 -> delta synthesized from risk_warning & diff
        out_inc = adj.adjudicate(
            json.dumps(raw, ensure_ascii=False),
            Stage1Request(incremental_new_bar_count=1, previous_stage1=prev),
        )
        assert isinstance(out_inc, StageAccepted)
        delta = out_inc.payload["incremental_delta"]
        assert delta["new_closed_bars"] == ["K1"]
        assert "相对上一轮" in delta["summary"]
        assert "direction" in delta["changed_fields"]
        assert "cycle_position" in delta["changed_fields"]
        assert prev == prev_snapshot

    def test_empiric_risk_caps_confidence_on_scale_conflict_and_annotates_warning(
        self,
    ) -> None:
        adj = StageAdjudicator()
        raw = _valid_stage1_dict(
            diagnosis_confidence=85,
            trend_context={
                "background_direction": "bearish",
                "trading_direction": "bullish",
                "primary_direction": "bullish",
                "conflict": True,
                "relationship": "conflict",
            },
            program_features={
                "scale_conflict": True,
                "spike_aftermath_hint": "sticky_reversal_risk",
                "breakout_quality": "wick_probe",
                "mm_as_tp_ok": False,
            },
            risk_warning="原有风险提示",
        )
        out = adj.adjudicate(json.dumps(raw, ensure_ascii=False), Stage1Request())
        assert isinstance(out, StageAccepted), out
        assert out.payload["diagnosis_confidence"] == 55
        assert "reversal_attempt" in out.payload["detected_patterns"]
        assert "多尺度方向冲突" in out.payload["risk_warning"]
        assert "粘性反转风险" in out.payload["risk_warning"]
        assert "wick_probe" in out.payload["risk_warning"]


class TestStage1CoherenceGateAndTraceSemanticRules:
    """Slice 6: Strictly read-only gate, Stage 1 coherence, incremental, and trace-semantic rules."""

    def test_gate_consistency_rejects_forbidden_node_03_ordering_and_wait_tail(
        self,
    ) -> None:
        adj = StageAdjudicator(
            ValidationSettings(
                normalization_mode="strict",
                stage1_coherence_checks=True,
            )
        )

        # Forbidden node 0.3 in gate_trace + reversed chapter ordering (2.3 before 1.2)
        bad_gate = _valid_stage1_dict(
            gate_trace=[
                {
                    "node_id": "0.3",
                    "question": "交易者方程？",
                    "answer": "是",
                    "reason": "不应在阶段一评估交易者方程。",
                    "bar_range": "K5-K1",
                },
                {
                    "node_id": "2.3",
                    "question": "当前方向是多头还是空头？",
                    "answer": "是",
                    "branch": "bullish",
                    "reason": "多头结构延续。",
                    "bar_range": "K4-K1",
                },
                {
                    "node_id": "1.2",
                    "question": "是否能识别市场周期？",
                    "answer": "是",
                    "branch": "normal_channel",
                    "reason": "正常通道。",
                    "bar_range": "K10-K1",
                },
            ]
        )
        out = adj.adjudicate(json.dumps(bad_gate, ensure_ascii=False), Stage1Request())
        assert isinstance(out, StageRejected)
        assert out.category == "c"
        gate_diags = [d for d in out.diagnostics if d.kind == "gate"]
        assert any("0.3" in d.detail for d in gate_diags)
        assert any("ordering error" in d.detail for d in gate_diags)
        assert all(d.retryability in ("format", "semantic") for d in gate_diags)
        # Zero prefix encoding in structured detail
        assert all(not d.detail.startswith(("gate:", "s1:", "trace_semantic:")) for d in out.diagnostics)
        # Enriched Chinese summary includes gate label
        assert "【闸门】" in out.user_message

        # gate_result=wait with blocking 1.3=是 but last node answer=是 -> rejected by gate rule
        bad_wait = _valid_stage1_dict(
            gate_result="wait",
            gate_trace=[
                {
                    "node_id": "1.2",
                    "question": "是否能识别市场周期？",
                    "answer": "是",
                    "branch": "normal_channel",
                    "reason": "周期可识别",
                    "bar_range": "K10-K1",
                },
                {
                    "node_id": "1.3",
                    "question": "当前市场是否极端混乱？",
                    "answer": "是",
                    "reason": "极端混乱暂停交易",
                    "bar_range": "K5-K1",
                },
            ],
        )
        out_wait = adj.adjudicate(json.dumps(bad_wait, ensure_ascii=False), Stage1Request())
        assert isinstance(out_wait, StageRejected)
        assert any(
            d.kind == "gate" and d.feedback_target == "gate_result"
            for d in out_wait.diagnostics
        )

    def test_stage1_coherence_flags_missing_mandatory_nodes_and_branch_conflicts(
        self,
    ) -> None:
        adj = StageAdjudicator(
            ValidationSettings(
                normalization_mode="strict",
                stage1_coherence_checks=True,
            )
        )
        raw = _valid_stage1_dict(
            cycle_position="normal_channel",
            direction="bullish",
            gate_result="proceed",
            gate_trace=[
                {
                    "node_id": "1.1",
                    "question": "数据是否足够？",
                    "answer": "是",
                    "reason": "数据充足",
                    "bar_range": "K10-K1",
                },
                {
                    "node_id": "1.2",
                    "question": "是否能识别市场周期？",
                    "answer": "是",
                    "branch": "trading_range",  # conflicts with normal_channel
                    "reason": "区间",
                    "bar_range": "K8-K1",
                },
                {
                    "node_id": "2.3",
                    "question": "当前方向是多头还是空头？",
                    "answer": "是",
                    "branch": "bearish",  # conflicts with bullish
                    "reason": "空头",
                    "bar_range": "K6-K1",
                },
            ],
        )
        out = adj.adjudicate(json.dumps(raw, ensure_ascii=False), Stage1Request())
        assert isinstance(out, StageRejected)
        assert out.category == "c"
        s1_diags = [d for d in out.diagnostics if d.kind == "stage1_coherence"]
        assert any("requires gate_trace nodes" in d.detail for d in s1_diags)
        assert any(
            "1.2 branch" in d.detail and d.feedback_target == "cycle_position"
            for d in s1_diags
        )
        assert any(
            "2.3 branch" in d.detail and d.feedback_target == "direction"
            for d in s1_diags
        )
        assert "【阶段一】" in out.user_message

    def test_stage1_coherence_flags_bars_out_of_frame_duplicate_ranges_and_skipped_inconsistency(
        self,
    ) -> None:
        adj = StageAdjudicator(
            ValidationSettings(
                normalization_mode="strict",
                stage1_coherence_checks=True,
            )
        )
        frame = _make_bull_trend_frame(5)
        raw = _valid_stage1_dict(
            gate_trace=[
                {
                    "node_id": "1.1",
                    "question": "数据是否足够？",
                    "answer": "是",
                    "reason": "r1",
                    "bar_range": "K5-K1",
                },
                {
                    "node_id": "1.2",
                    "question": "周期？",
                    "answer": "是",
                    "branch": "normal_channel",
                    "reason": "r2",
                    "bar_range": "K5-K1",
                },
                {
                    "node_id": "1.3",
                    "question": "混乱？",
                    "answer": "否",
                    "reason": "r3",
                    "bar_range": "K5-K1",
                },
                {
                    "node_id": "2.1",
                    "question": "背景？",
                    "answer": "是",
                    "reason": "r4",
                    "bar_range": "K5-K1",
                },
                {
                    "node_id": "2.2",
                    "question": "关系？",
                    "answer": "是",
                    "reason": "r5",
                    "bar_range": "K5-K1",
                    "skipped": True,  # skipped=True but answer != 不适用
                },
                {
                    "node_id": "2.3",
                    "question": "方向？",
                    "answer": "是",
                    "branch": "bullish",
                    "reason": "r6",
                    "bar_range": "K5-K1",
                },
                {
                    "node_id": "2.4",
                    "question": "Always In？",
                    "answer": "不适用",
                    "reason": "—",
                    "bar_range": "不适用",
                    "skipped": True,  # mandatory node silently skipped
                },
                {
                    "node_id": "2.5",
                    "question": "惯性？",
                    "answer": "是",
                    "reason": "惯性足够，闸门通过，可进入阶段二。",
                    "bar_range": "K5-K1",
                },
            ]
        )
        # No kline_frame: duplicate bar_range (6 identical K5-K1), skipped=true mismatch, mandatory skipped
        out_no_frame = adj.adjudicate(json.dumps(raw, ensure_ascii=False), Stage1Request())
        assert isinstance(out_no_frame, StageRejected)
        s1_msgs = [d.detail for d in out_no_frame.diagnostics if d.kind == "stage1_coherence"]
        assert any("identical bar_range" in m for m in s1_msgs)
        assert any("skipped=true" in m for m in s1_msgs)
        assert any("mandatory node 2.4" in m for m in s1_msgs)

        # Bar count mismatch with frame: 6 summary bars on a 5-bar frame
        raw_extra = _valid_stage1_dict(
            bar_by_bar_summary=make_bar_by_bar_summary(6),
            gate_trace=make_mandatory_gate_trace_proceed(max_seq=5),
        )
        out_extra = adj.adjudicate(
            json.dumps(raw_extra, ensure_ascii=False),
            Stage1Request(kline_frame=frame),
        )
        assert isinstance(out_extra, StageRejected)
        assert any(
            d.kind == "stage1_coherence" and "bar_by_bar_summary has 6 items" in d.detail
            for d in out_extra.diagnostics
        )

    def test_strict_bar_by_bar_features_rejects_structural_mismatch_but_tolerates_doji_boundary(
        self,
    ) -> None:
        adj_strict = StageAdjudicator(
            ValidationSettings(
                normalization_mode="lenient",
                stage1_coherence_checks=True,
                strict_bar_by_bar_features=True,
            )
        )

        # K1 is an inside bar of K2, but model claims K1 is trend_bull -> strict error
        inside_frame = KlineFrame(
            symbol="XAUUSD",
            timeframe="15m",
            bars=(
                KlineBar(
                    seq=1,
                    ts_open=2,
                    open=105.0,
                    high=109.0,
                    low=101.0,
                    close=106.0,
                    volume=1.0,
                    closed=True,
                ),
                KlineBar(
                    seq=2,
                    ts_open=1,
                    open=100.0,
                    high=110.0,
                    low=100.0,
                    close=109.0,
                    volume=1.0,
                    closed=True,
                ),
            ),
            snapshot_ts_local_ms=1,
            indicators=IndicatorBundle(ema20=(100.0, 100.0), atr14=(10.0, 10.0)),
        )
        raw_inside = _valid_stage1_dict(
            bar_by_bar_summary=[
                {
                    "bar": "K2",
                    "role": "structure",
                    "bar_type": "trend_bull",
                    "context_effect": "strengthens_bull",
                    "follow_through": "yes",
                    "trapped_side": "none",
                    "reason": "大阳",
                },
                {
                    "bar": "K1",
                    "role": "structure",
                    "bar_type": "trend_bull",  # contradicts inside in strict mode
                    "context_effect": "neutral",
                    "follow_through": "pending",
                    "trapped_side": "none",
                    "reason": "内包误标",
                },
            ],
            gate_trace=make_mandatory_gate_trace_proceed(max_seq=2),
        )
        out_inside = adj_strict.adjudicate(
            json.dumps(raw_inside, ensure_ascii=False),
            Stage1Request(kline_frame=inside_frame),
        )
        assert isinstance(out_inside, StageRejected)
        assert any(
            d.kind == "stage1_coherence" and "contradicts" in d.detail
            for d in out_inside.diagnostics
        )

        # Near-threshold doji/other bar claimed as trend_bull -> tolerated even in strict mode
        doji_frame = KlineFrame(
            symbol="XAUUSD",
            timeframe="15m",
            bars=(
                KlineBar(
                    seq=1,
                    ts_open=1,
                    open=100.0,
                    high=110.0,
                    low=100.0,
                    close=102.6,
                    volume=1.0,
                    closed=True,
                ),
            ),
            snapshot_ts_local_ms=1,
            indicators=IndicatorBundle(ema20=(100.0,), atr14=(10.0,)),
        )
        raw_doji = _valid_stage1_dict(
            bar_by_bar_summary=[
                {
                    "bar": "K1",
                    "role": "structure",
                    "bar_type": "trend_bull",
                    "context_effect": "neutral",
                    "follow_through": "pending",
                    "trapped_side": "none",
                    "reason": "临界线",
                }
            ],
            gate_trace=make_mandatory_gate_trace_proceed(max_seq=1),
        )
        out_doji = adj_strict.adjudicate(
            json.dumps(raw_doji, ensure_ascii=False),
            Stage1Request(kline_frame=doji_frame),
        )
        # Must NOT have any bar_type contradiction diagnostic
        if isinstance(out_doji, StageRejected):
            assert not any("contradicts" in d.detail for d in out_doji.diagnostics)

    def test_trace_semantic_checks_boilerplate_duplicate_and_valid_normalized_trace(
        self,
    ) -> None:
        adj = StageAdjudicator(
            ValidationSettings(
                normalization_mode="strict",
                trace_semantic_checks=True,
            )
        )

        # Boilerplate & duplicate reasons rejected as trace_semantic
        bad_sem = _valid_stage1_dict(
            gate_trace=[
                {
                    "node_id": "1.1",
                    "question": "数据是否足够？",
                    "answer": "是",
                    "reason": "结构清晰",  # boilerplate
                    "bar_range": "K10-K1",
                },
                {
                    "node_id": "1.2",
                    "question": "是否能识别市场周期？",
                    "answer": "是",
                    "branch": "normal_channel",
                    "reason": "提供了100根K线，数据充足",
                    "bar_range": "K20-K1",
                },
                {
                    "node_id": "2.5",
                    "question": "当前惯性强度是否足够支撑趋势跟踪？",
                    "answer": "是",
                    "reason": "提供了100根K线，数据充足",  # duplicate of 1.2 (before proceed suffix? wait: suffix makes it unique; duplicate 1.3 instead)
                    "bar_range": "K5-K1",
                },
            ]
        )
        bad_sem["gate_trace"].insert(
            2,
            {
                "node_id": "1.3",
                "question": "当前市场是否极端混乱？",
                "answer": "否",
                "reason": "提供了100根K线，数据充足",  # exact duplicate of 1.2
                "bar_range": "K15-K1",
            },
        )
        out_bad = adj.adjudicate(json.dumps(bad_sem, ensure_ascii=False), Stage1Request())
        assert isinstance(out_bad, StageRejected)
        assert out_bad.category == "c"
        sem_diags = [d for d in out_bad.diagnostics if d.kind == "trace_semantic"]
        assert any("boilerplate" in d.detail for d in sem_diags)
        assert any("duplicate reason" in d.detail for d in sem_diags)
        assert all(d.retryability == "semantic" for d in sem_diags)
        assert "【路径语义】" in out_bad.user_message

        # Good-faith user gate_trace passes strict trace_semantic_checks after normalization
        good_sem = _valid_stage1_dict(
            gate_result="proceed",
            gate_trace=[
                {
                    "node_id": "1.1",
                    "question": "数据是否足够？",
                    "answer": "是",
                    "reason": "提供了100根K线，数据充足",
                    "bar_range": "K100-K1",
                },
                {
                    "node_id": "1.3",
                    "question": "当前市场是否极端混乱？",
                    "answer": "否",
                    "reason": "虽有震荡，但边界清晰，未陷入铁丝网式的极端混乱",
                    "bar_range": "K30-K1",
                },
                {
                    "node_id": "2.4",
                    "question": "当前是否处于Always In状态？",
                    "answer": "否",
                    "reason": "价格已跌破20EMA，未持续位于均线上方，呈中性",
                    "bar_range": "K15-K1",
                },
                {
                    "node_id": "2.5",
                    "question": "当前惯性强度是否足够支撑趋势跟踪？",
                    "answer": "否",
                    "reason": "近期回撤较深、K线重叠度高，缺乏连续强趋势棒，惯性强度不足",
                    "bar_range": "K30-K1",
                },
            ],
        )
        out_good = adj.adjudicate(json.dumps(good_sem, ensure_ascii=False), Stage1Request())
        assert isinstance(out_good, StageAccepted), out_good

    def test_enabling_coherence_and_trace_rules_produces_identical_normalized_payload(
        self,
    ) -> None:
        """Read-only Phase-3 rules never alter the Phase-2 normalized payload."""
        frame = _make_bull_trend_frame(25)
        raw = _valid_stage1_dict(
            bar_by_bar_summary=[
                {
                    **row,
                    # Opposite bar_type fixed strictly in Phase 2 (not Phase 3)
                    "bar_type": "trend_bear" if row["bar"] == "K1" else row["bar_type"],
                }
                for row in make_bar_by_bar_summary(5)
            ],
            gate_trace=make_mandatory_gate_trace_proceed(max_seq=25),
        )
        raw_text = json.dumps(raw, ensure_ascii=False)
        prev = {"cycle_position": "trading_range", "direction": "neutral"}
        prev_snapshot = copy.deepcopy(prev)

        adj_rules_off = StageAdjudicator(
            ValidationSettings(
                normalization_mode="lenient",
                stage1_coherence_checks=False,
                trace_semantic_checks=False,
            )
        )
        adj_rules_on = StageAdjudicator(
            ValidationSettings(
                normalization_mode="lenient",
                stage1_coherence_checks=True,
                trace_semantic_checks=True,
                strict_bar_by_bar_features=True,
            )
        )
        req = Stage1Request(
            kline_frame=frame,
            incremental_new_bar_count=2,
            previous_stage1=prev,
        )

        out_off = adj_rules_off.adjudicate(raw_text, req)
        out_on = adj_rules_on.adjudicate(raw_text, req)
        assert isinstance(out_off, StageAccepted), out_off
        assert isinstance(out_on, StageAccepted), out_on
        # Both runs saw the exact same Phase-2 normalized payload (K1 fixed to trend_bull in Phase 2)
        assert out_off.payload == out_on.payload
        k1 = next(r for r in out_off.payload["bar_by_bar_summary"] if r["bar"] == "K1")
        assert k1["bar_type"] == "trend_bull"
        assert prev == prev_snapshot


class TestStage1AdditionalMigratedCoverage:
    """Remaining migrated behavioral scenarios from legacy Stage 1 unit/property suites."""

    def test_messy_fenced_smart_quote_semicolon_json_accepted_and_repairs_recorded(
        self,
    ) -> None:
        adj = StageAdjudicator()
        valid_json = json.dumps(
            _valid_stage1_dict(
                cycle_position="micro_channel",
                spike_stage=None,
                htf_context="价格在区间中部震荡",
            ),
            ensure_ascii=False,
        )
        # Inject smart quotes, a stray semicolon field separator, and markdown fence + prose
        messy = (
            "以下是阶段一分析：\n```json\n"
            + valid_json.replace('"micro_channel",', '\u201cmicro_channel\u201d;', 1)
            + "\n```\n分析完毕。"
        )
        out = adj.adjudicate(messy, Stage1Request())
        assert isinstance(out, StageAccepted), out
        assert out.payload["cycle_position"] == "micro_channel"
        assert out.payload["spike_stage"] is None
        assert "stripped_markdown_fence" in out.repairs
        assert "normalized_smart_quotes" in out.repairs
        assert "repaired_semicolon_separator" in out.repairs

    def test_legacy_string_confidence_and_missing_transition_risk_rejected(self) -> None:
        adj = StageAdjudicator()

        # Legacy string diagnosis_confidence ("high") is no longer accepted
        bad_conf = _valid_stage1_dict(diagnosis_confidence="high")
        out_conf = adj.adjudicate(json.dumps(bad_conf, ensure_ascii=False), Stage1Request())
        assert isinstance(out_conf, StageRejected)
        assert out_conf.category == "c"
        assert any(d.field_path == "diagnosis_confidence" for d in out_conf.diagnostics)

        # market_phase="transitioning" requires non-null transition_risk
        bad_tr = _valid_stage1_dict(market_phase="transitioning", transition_risk=None)
        out_tr = adj.adjudicate(json.dumps(bad_tr, ensure_ascii=False), Stage1Request())
        assert isinstance(out_tr, StageRejected)
        assert out_tr.category == "c"
        assert any(d.field_path == "transition_risk" for d in out_tr.diagnostics)

    def test_bar_type_fallback_to_summary_and_signal_bar_null_without_signal_row(
        self,
    ) -> None:
        adj = StageAdjudicator()
        raw = _valid_stage1_dict(
            bar_analysis={
                "always_in": "neutral",
                "last_closed_bar": "K1",
                "bar_type": "unrecognized_xyz",
                "signal_bar": None,
            },
            bar_by_bar_summary=[
                {
                    "bar": "K1",
                    "role": "structure",
                    "bar_type": "inside",
                    "context_effect": "neutral",
                    "follow_through": "pending",
                    "trapped_side": "none",
                    "reason": "内包整理",
                }
            ],
        )
        out = adj.adjudicate(json.dumps(raw, ensure_ascii=False), Stage1Request())
        assert isinstance(out, StageAccepted), out
        assert out.payload["bar_analysis"]["bar_type"] == "inside"
        sb = out.payload["bar_analysis"]["signal_bar"]
        assert sb["bar"] is None
        assert sb["quality"] == "weak"

    def test_gate_trace_global_range_duplicate_14_and_lenient_12_no_branch(self) -> None:
        adj = StageAdjudicator(ValidationSettings(normalization_mode="lenient"))
        raw = _valid_stage1_dict(
            gate_result="wait",
            gate_trace=[
                {
                    "node_id": "1.1",
                    "question": "数据是否足够？",
                    "answer": "是",
                    "reason": "共20根",
                    "bar_range": "K20-K1",
                },
                {
                    "node_id": "14.1",
                    "question": "禁止行为",
                    "answer": "否",
                    "reason": "第一次14.1",
                    "bar_range": "全局",
                },
                {
                    "node_id": "14.1",
                    "question": "禁止行为",
                    "answer": "否",
                    "reason": "重复14.1",
                    "bar_range": "K10-K1",
                },
                {
                    "node_id": "1.2",
                    "question": "是否能识别市场周期？",
                    "answer": "否",
                    "branch": "no",
                    "reason": "结构混乱无法识别周期",
                    "bar_range": "全局",
                },
            ],
        )
        out = adj.adjudicate(json.dumps(raw, ensure_ascii=False), Stage1Request())
        assert isinstance(out, StageAccepted), out
        trace = out.payload["gate_trace"]
        assert sum(1 for t in trace if t["node_id"] == "14.1") == 1
        node_12 = next(t for t in trace if t["node_id"] == "1.2")
        assert node_12["branch"] == "unknown"
        assert node_12["bar_range"] == "K20-K1"
        assert out.payload["gate_result"] == "wait"

    def test_out_of_frame_bar_range_and_empty_intermediate_reason_rules(self) -> None:
        frame = _make_bull_trend_frame(5)

        # Out-of-frame K50 on 5-bar frame flagged by stage1_coherence_checks
        adj_coh = StageAdjudicator(
            ValidationSettings(
                normalization_mode="strict",
                stage1_coherence_checks=True,
            )
        )
        trace_oob = make_mandatory_gate_trace_proceed(max_seq=5)
        trace_oob[1]["bar_range"] = "K50-K1"
        raw_oob = _valid_stage1_dict(gate_trace=trace_oob)
        out_oob = adj_coh.adjudicate(
            json.dumps(raw_oob, ensure_ascii=False),
            Stage1Request(kline_frame=frame),
        )
        assert isinstance(out_oob, StageRejected)
        assert any(
            d.kind == "stage1_coherence" and "references K50" in d.detail
            for d in out_oob.diagnostics
        )

        # Empty/whitespace reasons are normalized to "—" (accepted when trace_semantic_checks=False,
        # rejected as boilerplate when trace_semantic_checks=True), while substantive short reasons pass.
        raw_empty_reason = _valid_stage1_dict(
            gate_trace=[
                {
                    "node_id": "0.1",
                    "question": "是否看得懂当前市场？",
                    "answer": "是",
                    "reason": "   ",
                    "bar_range": "K3-K1",
                },
                {
                    "node_id": "1.2",
                    "question": "是否能识别市场周期？",
                    "answer": "是",
                    "branch": "normal_channel",
                    "reason": "提供了100根K线，数据充足",
                    "bar_range": "K5-K1",
                },
                {
                    "node_id": "2.5",
                    "question": "当前惯性强度是否足够支撑趋势跟踪？",
                    "answer": "是",
                    "reason": "惯性充足，闸门通过，可进入阶段二。",
                    "bar_range": "K4-K1",
                },
            ]
        )
        out_schema_only = StageAdjudicator(
            ValidationSettings(normalization_mode="strict", trace_semantic_checks=False)
        ).adjudicate(json.dumps(raw_empty_reason, ensure_ascii=False), Stage1Request())
        assert isinstance(out_schema_only, StageAccepted), out_schema_only
        assert out_schema_only.payload["gate_trace"][0]["reason"] == "—"

        adj_sem = StageAdjudicator(
            ValidationSettings(
                normalization_mode="strict",
                trace_semantic_checks=True,
            )
        )
        out_sem_reject = adj_sem.adjudicate(
            json.dumps(raw_empty_reason, ensure_ascii=False),
            Stage1Request(),
        )
        assert isinstance(out_sem_reject, StageRejected)
        assert any(
            d.kind == "trace_semantic" and "boilerplate" in d.detail
            for d in out_sem_reject.diagnostics
        )

        # Replacing 0.1's empty reason with a substantive short reason passes trace_semantic_checks
        raw_empty_reason["gate_trace"][0]["reason"] = "K3-K1 趋势延续清晰"
        out_sem_ok = adj_sem.adjudicate(
            json.dumps(raw_empty_reason, ensure_ascii=False),
            Stage1Request(),
        )
        assert isinstance(out_sem_ok, StageAccepted), out_sem_ok

    def test_kline_frame_applies_decision_nodes_and_refreshes_support_resistance(
        self,
    ) -> None:
        adj = StageAdjudicator()
        frame = _make_bull_trend_frame(25)
        raw = _valid_stage1_dict(
            support_levels=[],
            resistance_levels=[],
            gate_trace=[
                {
                    "node_id": "1.2",
                    "question": "是否能识别市场周期？",
                    "answer": "是",
                    "branch": "normal_channel",
                    "reason": "通道明确",
                    "bar_range": "K20-K1",
                }
            ],
        )
        out = adj.adjudicate(
            json.dumps(raw, ensure_ascii=False),
            Stage1Request(kline_frame=frame),
        )
        assert isinstance(out, StageAccepted), out
        # DecisionNodeEngine injected locked §1.1 (data sufficiency) into gate_trace
        node_ids = [t["node_id"] for t in out.payload["gate_trace"]]
        assert "1.1" in node_ids
        # Support/resistance levels refreshed from kline_frame
        assert isinstance(out.payload.get("support_levels"), list)
        assert isinstance(out.payload.get("resistance_levels"), list)
        assert len(out.payload["support_levels"]) + len(out.payload["resistance_levels"]) > 0

    def test_proceed_final_rationale_and_incremental_delta_coherence_rules(self) -> None:
        # Proceed gate automatically appends final rationale during normalization so trace_semantic_checks passes
        raw_no_rationale = _valid_stage1_dict(
            gate_trace=[
                {
                    "node_id": "2.5",
                    "question": "当前惯性强度是否足够支撑趋势跟踪？",
                    "answer": "是",
                    "reason": "惯性足够，结构支持继续跟踪当前方向判断。",
                    "bar_range": "K4-K1",
                }
            ],
            gate_result="proceed",
        )
        adj_sem = StageAdjudicator(ValidationSettings(trace_semantic_checks=True))
        out_sem = adj_sem.adjudicate(
            json.dumps(raw_no_rationale, ensure_ascii=False),
            Stage1Request(),
        )
        assert isinstance(out_sem, StageAccepted), out_sem
        assert "闸门通过" in out_sem.payload["gate_trace"][-1]["reason"]

        # Incremental Stage 1 omitting incremental_delta synthesizes it in Normalize and passes coherence
        prev_stage1 = _valid_stage1_dict(direction="bullish", cycle_position="normal_channel")
        raw_inc = _valid_stage1_dict(
            direction="bearish",
            gate_trace=make_mandatory_gate_trace_proceed(
                cycle_branch="normal_channel",
                direction_branch="bearish",
                max_seq=5,
            ),
        )
        adj_coh = StageAdjudicator(ValidationSettings(stage1_coherence_checks=True))
        out_coh = adj_coh.adjudicate(
            json.dumps(raw_inc, ensure_ascii=False),
            Stage1Request(
                incremental_new_bar_count=3,
                previous_stage1=prev_stage1,
            ),
        )
        assert isinstance(out_coh, StageAccepted), out_coh
        delta = out_coh.payload["incremental_delta"]
        assert delta["new_closed_bars"] == ["K1", "K2", "K3"]
        assert "direction" in delta["changed_fields"]
        assert delta["summary"]







