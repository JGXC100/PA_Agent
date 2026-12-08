"""Seam-level unit tests for Stage Adjudicator foundation (T1 / Spec #11)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])


def _run_python_probe(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


class TestCycleFreeImports:
    """Verify the 3-way circular import is permanently broken."""

    def test_decision_tree_owns_fix_bar_range_without_adjudicator(self) -> None:
        probe = (
            "import sys\n"
            "from pa_agent.ai.decision_tree import fix_bar_range_string, normalize_bar_range\n"
            "assert fix_bar_range_string('K1-K4') == 'K4-K1'\n"
            "assert fix_bar_range_string('K1,K7') == 'K7-K1'\n"
            "assert fix_bar_range_string('全局', default_max_seq=50) == 'K50-K1'\n"
            "assert normalize_bar_range({'bar_range': 'K1-K5'}) == 'K5-K1'\n"
            "assert 'pa_agent.ai.adjudicator' not in sys.modules\n"
        )
        proc = _run_python_probe(probe)
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}"

    @pytest.mark.parametrize(
        "import_order",
        [
            "import pa_agent.ai.decision_tree\nimport pa_agent.ai.adjudicator\n",
            "import pa_agent.ai.adjudicator\nimport pa_agent.ai.decision_tree\n",
        ],
    )
    def test_import_order_decision_tree_and_adjudicator(self, import_order: str) -> None:
        probe = (
            import_order
            + "import sys\n"
            + "assert 'pa_agent.ai.decision_tree' in sys.modules\n"
            + "assert 'pa_agent.ai.adjudicator' in sys.modules\n"
        )
        proc = _run_python_probe(probe)
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}"


class TestPublicSeamAndTypes:
    """Verify bounded public exports, request invariants, and outcome serialization."""

    def test_bounded_public_all(self) -> None:
        import pa_agent.ai.adjudicator as adj

        expected = {
            "StageAdjudicator",
            "format_exception_diagnostics",
            "complete_stage2_for_display",
            "StageName",
            "FailureCategory",
            "Retryability",
            "DiagnosticKind",
            "ModelReply",
            "FormatAssistantTurn",
            "ModelCallAdapter",
            "Stage1Request",
            "Stage2Request",
            "RetrySession",
            "StageDiagnostic",
            "StageAccepted",
            "StageRejected",
            "StageOutcome",
        }
        assert set(adj.__all__) == expected
        for name in expected:
            assert hasattr(adj, name), f"Missing exported symbol: {name}"

    def test_request_invariants_and_immutability(self) -> None:
        from pa_agent.ai.adjudicator import Stage1Request, Stage2Request

        r1 = Stage1Request()
        assert r1.incremental_new_bar_count == 0
        with pytest.raises(AttributeError):
            r1.incremental_new_bar_count = 2  # type: ignore[misc]
        with pytest.raises(ValueError, match="incremental_new_bar_count"):
            Stage1Request(incremental_new_bar_count=-1)

        r2 = Stage2Request()
        assert r2.include_next_bar_prediction is False
        assert r2.structure_flip_cooldown_bars == 3
        with pytest.raises(AttributeError):
            r2.structure_flip_cooldown_bars = 5  # type: ignore[misc]
        with pytest.raises(ValueError, match="structure_flip_cooldown_bars"):
            Stage2Request(structure_flip_cooldown_bars=0)

    def test_stage_diagnostic_round_trip_and_formatting(self) -> None:
        from pa_agent.ai.adjudicator import StageDiagnostic

        diag = StageDiagnostic(
            kind="trade_metrics",
            detail="RR=0.8 低于最低要求 1.0",
            retryability="never",
            field_path="decision.take_profit_price",
            missing=False,
            allowed_values=(1.0, 1.5),
            hint_key="decision_reasoning_length",
            feedback_target="decision.take_profit_price",
        )
        as_dict = diag.to_dict()
        restored = StageDiagnostic.from_dict(as_dict)
        assert restored == diag
        assert "【盈亏比/方程】" in diag.format_zh()
        assert "RR=0.8" in diag.format_zh()
        assert diag.to_legacy_field_token() == "metrics:RR=0.8 低于最低要求 1.0"

        # Unknown/stale persisted hint_key degrades cleanly to None
        stale = dict(as_dict)
        stale["hint_key"] = "retired_hint_key"
        assert StageDiagnostic.from_dict(stale).hint_key is None

    def test_rejected_to_record_exception_and_structured_formatting(self) -> None:
        from pa_agent.ai.adjudicator import (
            StageDiagnostic,
            StageRejected,
            format_exception_diagnostics,
        )

        d_missing = StageDiagnostic(
            kind="missing_field",
            detail="gate_trace",
            retryability="format",
            field_path="gate_trace",
            missing=True,
        )
        d_enum = StageDiagnostic(
            kind="schema",
            detail="invalid enum value",
            retryability="format",
            field_path="bar_by_bar_summary.0.role",
            allowed_values=("structure", "signal"),
        )
        d_gate = StageDiagnostic(
            kind="gate",
            detail="gate_trace must be a non-empty array",
            retryability="semantic",
            field_path="gate_trace",
        )
        rejected = StageRejected(
            stage="stage1",
            category="c",
            diagnostics=(d_missing, d_enum, d_gate),
            user_message="校验未通过",
            raw_text='{"cycle_position": "spike"}',
            messages=[],
            reply=None,
            attempts=2,
            parse_position=None,
            cheat_detected=False,
        )

        assert rejected.ok is False
        assert rejected.partial_record_reason == "stage1_c"

        exc = rejected.to_record_exception()
        assert exc["type"] == "validation_error"
        assert exc["stage"] == "stage1"
        assert exc["category"] == "c"
        assert exc["message"] == "校验未通过"
        assert exc["parse_position"] is None
        assert exc["missing_fields"] == ["gate_trace"]
        assert exc["invalid_fields"] == [
            "bar_by_bar_summary.0.role",
            "gate:gate_trace must be a non-empty array",
        ]
        assert exc["allowed_values"] == {
            "bar_by_bar_summary.0.role": ["structure", "signal"]
        }
        assert exc["attempts"] == 2
        assert exc["cheat_detected"] is False
        assert isinstance(exc["diagnostics"], list) and len(exc["diagnostics"]) == 3

        summary = format_exception_diagnostics(exc)
        assert "缺少字段: gate_trace" in summary
        assert "【逐棒摘要】" in summary
        assert "【闸门】" in summary

        capped = format_exception_diagnostics(exc, max_items=1)
        assert "另有 1 条" in capped

    def test_format_exception_diagnostics_legacy_prefix_fallback(self) -> None:
        from pa_agent.ai.adjudicator import format_exception_diagnostics

        legacy_exc = {
            "stage": "stage2",
            "category": "c",
            "missing_fields": ["terminal"],
            "invalid_fields": [
                "gate:gate_result invalid",
                "s1:bar_by_bar count mismatch",
                "s2:order_direction conflict",
                "trace:node 10.3 must be 是",
                "trace_semantic:duplicate reason",
                "metrics:RR below threshold",
                "breakout_price:entry below high",
                "signal_chain:stale entry bar",
                "cheat:direction: 'bullish' → 'bearish'",
                "provider:quota_exhausted",
            ],
        }
        summary = format_exception_diagnostics(legacy_exc)
        assert "缺少字段: terminal" in summary
        assert "【闸门】" in summary
        assert "【阶段一】" in summary
        assert "【阶段二】" in summary
        assert "【决策路径】" in summary
        assert "【路径语义】" in summary
        assert "【盈亏比/方程】" in summary
        assert "【突破价】" in summary
        assert "【信号链】" in summary
        assert "【重试篡改】" in summary
        assert "【API 额度】" in summary

        capped = format_exception_diagnostics(legacy_exc, max_items=3)
        assert "…另有 7 条" in capped
        assert format_exception_diagnostics({}) == ""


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
        self.raw: dict = {}
        self.usage = _FakeUsage(completion_tokens=completion_tokens)


class TestSyntaxAndPhase1Adjudication:
    """Verify Phase 1 coalescing, classification, repair, and enriched messages."""

    def test_quota_text_rejected_as_category_e_never_retryable(self) -> None:
        from pa_agent.ai.adjudicator import Stage1Request, StageAdjudicator, StageRejected

        adj = StageAdjudicator()
        outcome = adj.adjudicate("错误码: 402 积分不足，请充值", Stage1Request())
        assert isinstance(outcome, StageRejected)
        assert outcome.ok is False
        assert outcome.category == "e"
        assert outcome.partial_record_reason == "stage1_e"
        assert len(outcome.diagnostics) == 1
        assert outcome.diagnostics[0].kind == "provider_quota"
        assert outcome.diagnostics[0].retryability == "never"
        assert "额度" in outcome.user_message
        exc = outcome.to_record_exception()
        assert exc["type"] == "quota_exhausted"
        assert exc["invalid_fields"] == ["provider:quota_exhausted"]

    def test_plain_text_rejected_as_category_d_format_retryable(self) -> None:
        from pa_agent.ai.adjudicator import Stage2Request, StageAdjudicator, StageRejected

        adj = StageAdjudicator()
        outcome = adj.adjudicate("Market looks choppy today, let us wait.", Stage2Request())
        assert isinstance(outcome, StageRejected)
        assert outcome.category == "d"
        assert outcome.partial_record_reason == "stage2_d"
        assert outcome.diagnostics[0].kind == "plain_text"
        assert outcome.diagnostics[0].retryability == "format"
        assert outcome.attempts == 1
        assert outcome.messages == []

    def test_empty_content_with_reasoning_enriches_user_message(self) -> None:
        from pa_agent.ai.adjudicator import (
            Stage1Request,
            Stage2Request,
            StageAdjudicator,
            StageRejected,
        )

        adj = StageAdjudicator()
        reply_no_json = _FakeReply(
            content="",
            reasoning_content="正在分析K线结构，尚无JSON输出。",
            completion_tokens=4096,
        )
        out1 = adj.adjudicate(reply_no_json, Stage1Request())
        assert isinstance(out1, StageRejected)
        assert out1.category == "d"
        assert "扩展思考已输出" in out1.user_message
        assert "completion_tokens≈4096" in out1.user_message

        out2 = adj.adjudicate(reply_no_json, Stage2Request())
        assert isinstance(out2, StageRejected)
        assert "阶段二 JSON" in out2.user_message

    def test_non_object_and_truncated_json_rejected_as_category_a(self) -> None:
        from pa_agent.ai.adjudicator import Stage2Request, StageAdjudicator, StageRejected

        adj = StageAdjudicator()
        arr_out = adj.adjudicate("[1, 2, 3]", Stage2Request())
        assert isinstance(arr_out, StageRejected)
        assert arr_out.category == "a"
        assert arr_out.diagnostics[0].kind == "syntax"
        assert arr_out.diagnostics[0].retryability == "format"

        trunc_reply = _FakeReply(
            content='{"decision": {"order_type": "不下单", "reasoning": "被截断了',
            reasoning_content="深度思考过程",
            completion_tokens=8192,
        )
        trunc_out = adj.adjudicate(trunc_reply, Stage2Request())
        assert isinstance(trunc_out, StageRejected)
        assert trunc_out.category == "a"
        assert trunc_out.parse_position is not None
        assert "被截断" in trunc_out.user_message
        assert "completion_tokens≈8192" in trunc_out.user_message

    def test_syntax_repairs_fences_quotes_semicolons_controls_and_truncation(self) -> None:
        import json

        from pa_agent.ai.adjudicator import (
            Stage1Request,
            StageAccepted,
            StageAdjudicator,
            StageRejected,
        )
        from pa_agent.config.settings import ValidationSettings
        from tests.fixtures.gate_trace import (
            make_bar_by_bar_summary,
            make_mandatory_gate_trace_proceed,
        )

        def _base_stage1(**overrides: object) -> dict:
            payload = {
                "cycle_position": "trading_range",
                "direction": "neutral",
                "diagnosis_confidence": 70,
                "market_phase": "stable",
                "detected_patterns": [],
                "key_signals": ["区间震荡"],
                "htf_context": "日线震荡",
                "entry_setup": "区间边界高抛低吸",
                "strategy_files_needed": ["震荡区间分析识别.txt"],
                "bar_by_bar_summary": make_bar_by_bar_summary(5),
                "gate_trace": make_mandatory_gate_trace_proceed(max_seq=10),
                "gate_result": "proceed",
            }
            payload.update(overrides)
            return payload

        adj = StageAdjudicator()

        # 1. Coalescing prefers content JSON over reasoning JSON, and falls back to fenced
        #    JSON in reasoning_content when content is plain text.
        bull_json = json.dumps(_base_stage1(direction="bullish"), ensure_ascii=False)
        bear_json = json.dumps(_base_stage1(direction="bearish"), ensure_ascii=False)

        out_prefer_content = adj.adjudicate(
            _FakeReply(content=bull_json, reasoning_content=bear_json),
            Stage1Request(),
        )
        assert isinstance(out_prefer_content, StageAccepted)
        assert out_prefer_content.payload["direction"] == "bullish"

        out_fallback_reasoning = adj.adjudicate(
            _FakeReply(content="纯说明文字", reasoning_content=f"```json\n{bear_json}\n```"),
            Stage1Request(),
        )
        assert isinstance(out_fallback_reasoning, StageAccepted)
        assert out_fallback_reasoning.payload["direction"] == "bearish"

        # 2. Prose + embedded fence + smart quotes + semicolon separator + unescaped inner quotes
        clean_json = json.dumps(_base_stage1(), ensure_ascii=False)
        messy_inner = (
            clean_json.replace('"trading_range",', '\u201ctrading_range\u201d;', 1)
            .replace('"日线震荡"', '"价格在"区间中部"震荡"', 1)
        )
        messy = f"下面是结果：\n```json\n{messy_inner}\n```\n以上。"
        out_messy = adj.adjudicate(messy, Stage1Request())
        assert isinstance(out_messy, StageAccepted)
        assert out_messy.payload["cycle_position"] == "trading_range"
        assert "区间中部" in out_messy.payload["htf_context"]

        # 3. Intrusive fence injected mid-string value
        intrusive = clean_json.replace(
            '"trading_range"',
            '"tr\n```json\n{\nading_range"',
            1,
        )
        out_intrusive = adj.adjudicate(intrusive, Stage1Request())
        assert isinstance(out_intrusive, StageAccepted)
        assert out_intrusive.payload["cycle_position"] == "trading_range"

        # 4. Raw control chars inside JSON string
        ctrl = clean_json.replace('"日线震荡"', '"第一行\n第二行\t缩进"', 1)
        out_ctrl = adj.adjudicate(ctrl, Stage1Request())
        assert isinstance(out_ctrl, StageAccepted)
        assert out_ctrl.payload["htf_context"] == "第一行\n第二行\t缩进"

        # 5. Unclosed string before closing brace
        unclosed = clean_json[:-1] + ', "risk_warning": "unfinished\n}'
        out_unclosed = adj.adjudicate(unclosed, Stage1Request())
        assert isinstance(out_unclosed, StageAccepted)
        assert out_unclosed.payload["risk_warning"] == "unfinished"

        # 6. Stage 1 truncation repair recovers truncated JSON when enabled, rejects as category a when disabled
        truncated_full = (
            json.dumps(
                {k: v for k, v in _base_stage1().items() if k not in ("gate_trace", "gate_result")},
                ensure_ascii=False,
            )[:-1]
            + ","
        )
        repaired_s1 = StageAdjudicator(
            ValidationSettings(disable_truncation_repair=False)
        ).adjudicate(truncated_full, Stage1Request())
        assert isinstance(repaired_s1, StageAccepted)
        assert repaired_s1.payload["gate_result"] == "unknown"
        assert isinstance(repaired_s1.payload["gate_trace"], list)

        rejected_s1 = StageAdjudicator(
            ValidationSettings(disable_truncation_repair=True)
        ).adjudicate(truncated_full, Stage1Request())
        assert isinstance(rejected_s1, StageRejected)
        assert rejected_s1.category == "a"


class TestCanonicalAliasesAndTracePrimitives:
    """Verify reconciled canonical enums/aliases, trace primitives, and architectural guards."""

    def test_reconciled_signal_bar_quality_and_proceed_tokens(self) -> None:
        import json

        from pa_agent.ai.adjudicator import (
            Stage1Request,
            Stage2Request,
            StageAccepted,
            StageAdjudicator,
        )
        from pa_agent.config.settings import ValidationSettings
        from tests.fixtures.gate_trace import (
            make_bar_by_bar_summary,
            make_mandatory_gate_trace_proceed,
        )

        adj_lenient = StageAdjudicator(ValidationSettings(normalization_mode="lenient"))

        # Stage 1 aliases: signal_bar.quality, bar_type, role, context_effect, gate 1.2/2.3, proceed token
        gate_trace = make_mandatory_gate_trace_proceed(max_seq=10)
        for item in gate_trace:
            if item["node_id"] == "1.2":
                item["branch"] = "交易区间"
            elif item["node_id"] == "2.3":
                item["answer"] = "空头"
                item.pop("branch", None)
        gate_trace[-1]["reason"] = "完成所有闸门检查，结构明确"  # missing proceed token

        summary = make_bar_by_bar_summary(5)
        summary[0]["bar_type"] = "ine"
        summary[0]["role"] = "follow-through"
        summary[0]["context_effect"] = "strengthens_bash"
        summary[1]["bar_type"] = "trend_bull（强阳）"

        s1_payload = {
            "cycle_position": "trading_range",
            "direction": "bearish",
            "diagnosis_confidence": 72,
            "market_phase": "stable",
            "detected_patterns": [],
            "key_signals": ["空头信号"],
            "htf_context": "日线震荡",
            "entry_setup": "上边界空头测试",
            "strategy_files_needed": ["震荡区间分析识别.txt"],
            "bar_analysis": {
                "last_closed_bar": "K1",
                "bar_type": "inside",
                "signal_bar": {
                    "bar": "K2",
                    "quality": "valid（满足条件）",
                    "reason": "K2 有效信号棒",
                },
            },
            "bar_by_bar_summary": summary,
            "gate_trace": gate_trace,
            "gate_result": "proceed",
        }
        out_s1 = adj_lenient.adjudicate(json.dumps(s1_payload, ensure_ascii=False), Stage1Request())
        assert isinstance(out_s1, StageAccepted), out_s1
        assert out_s1.payload["bar_analysis"]["signal_bar"]["quality"] == "medium"
        assert out_s1.payload["bar_by_bar_summary"][0]["bar_type"] == "inside"
        assert out_s1.payload["bar_by_bar_summary"][0]["role"] == "confirmation"
        assert out_s1.payload["bar_by_bar_summary"][0]["context_effect"] == "strengthens_bear"
        assert out_s1.payload["bar_by_bar_summary"][1]["bar_type"] == "trend_bull"
        by_id_s1 = {t["node_id"]: t for t in out_s1.payload["gate_trace"]}
        assert by_id_s1["1.2"]["branch"] == "trading_range"
        assert by_id_s1["2.3"]["answer"] == "是"
        assert by_id_s1["2.3"]["branch"] == "bearish"
        assert "进入阶段二" in out_s1.payload["gate_trace"][-1]["reason"]

        # Stage 2 reconciled aliases: signal_bar.quality ("有效" -> "medium"), order_direction,
        # order_type, and §14 denial phrases ("未触犯", "通过扫描") not treated as violation
        s2_payload = {
            "decision": {
                "order_type": "limit_order",
                "order_direction": "short",
                "entry_price": 100.0,
                "stop_loss_price": 105.0,
                "take_profit_price": 90.0,
                "take_profit_price_2": 85.0,
                "reasoning": "上边界限价做空，盈亏比 2:1。",
                "diagnosis_confidence": 72,
                "diagnosis_confidence_reasoning": "结构清晰",
                "trade_confidence": 70,
                "trade_confidence_reasoning": "边界信号有效",
                "estimated_win_rate": 60,
                "estimated_win_rate_reasoning": "区间上边界胜率较高",
                "key_factors": ["上边界阻力"],
                "watch_points": ["关注 K1 跟随"],
                "risk_assessment": "止损清晰",
                "invalidation_condition": "突破 105 失效",
            },
            "diagnosis_summary": {
                "cycle_position": "trading_range",
                "direction": "bearish",
                "key_signals": ["上边界测试"],
            },
            "bar_analysis": {
                "signal_bar": {
                    "bar": "K2",
                    "quality": "有效",
                    "pattern": "l2",
                    "reason": "K2 上边界反转棒",
                },
                "entry_bar": {
                    "bar": "K1",
                    "strength": "strong",
                    "freshness": "fresh",
                    "follow_through": True,
                },
            },
            "decision_trace": [
                {
                    "node_id": "9.0",
                    "question": "当前是否存在合格的入场信号棒？",
                    "answer": "是",
                    "reason": "K2 为有效空头信号棒",
                    "bar_range": "K2",
                },
                {
                    "node_id": "10.1",
                    "question": "止损位是否设在结构位外？",
                    "answer": "是",
                    "reason": "止损设在 105 上方",
                    "bar_range": "K2-K1",
                },
                {
                    "node_id": "10.2",
                    "question": "止损距离是否合理？",
                    "answer": "是",
                    "reason": "止损 5 点合理",
                    "bar_range": "K2-K1",
                },
                {
                    "node_id": "10.3",
                    "question": "交易者方程是否为正？",
                    "answer": "是",
                    "reason": "entry=100, stop=105, tp=90, RR=2.0",
                    "bar_range": "K2-K1",
                },
                {
                    "node_id": "14.1",
                    "question": "禁止行为清单扫描",
                    "answer": "是",
                    "reason": "未触犯任何禁止规则，通过扫描",
                    "bar_range": "K2-K1",
                },
            ],
            "terminal": {"node_id": "10.3", "outcome": "trade", "label": "限价做空"},
            "next_cycle_prediction": {
                "cycle": "trading_range",
                "direction": "bearish",
                "probabilities": {
                    "spike": 5,
                    "micro_channel": 5,
                    "tight_channel": 5,
                    "normal_channel": 15,
                    "broad_channel": 15,
                    "trending_tr": 10,
                    "trading_range": 40,
                    "extreme_tr": 5,
                },
                "reasoning": "区间延续",
                "unpredictable": False,
                "features_used": ["stage1_diagnosis"],
            },
        }
        out_s2 = StageAdjudicator(
            ValidationSettings(stage2_coherence_checks=True)
        ).adjudicate(
            json.dumps(s2_payload, ensure_ascii=False),
            Stage2Request(
                stage1_diagnosis={"cycle_position": "trading_range", "direction": "bearish"},
                decision_stance="aggressive",
                include_next_bar_prediction=False,
            ),
        )
        assert isinstance(out_s2, StageAccepted), out_s2
        assert out_s2.payload["bar_analysis"]["signal_bar"]["quality"] == "medium"
        assert out_s2.payload["decision"]["order_direction"] == "做空"
        assert out_s2.payload["decision"]["order_type"] == "限价单"

    def test_shared_trace_normalization_primitives(self) -> None:
        import json

        from pa_agent.ai.adjudicator import (
            Stage1Request,
            Stage2Request,
            StageAccepted,
            StageAdjudicator,
        )
        from tests.fixtures.gate_trace import (
            make_bar_by_bar_summary,
            make_mandatory_gate_trace_proceed,
        )

        adj = StageAdjudicator()

        # Stage 1: §-prefixed node_id, reversed bar_range expanded for reason citation, direction answer -> branch
        gate_trace = make_mandatory_gate_trace_proceed(max_seq=10)
        for item in gate_trace:
            if item["node_id"] == "2.3":
                item["node_id"] = "§2.3"
                item["answer"] = "空头"
                item.pop("branch", None)
                item["reason"] = "K8 跌破支撑后 K1 延续"
                item["bar_range"] = "K1-K5"
        s1_payload = {
            "cycle_position": "broad_channel",
            "direction": "bearish",
            "diagnosis_confidence": 70,
            "market_phase": "stable",
            "detected_patterns": [],
            "key_signals": ["空头延续"],
            "htf_context": "日线偏空",
            "entry_setup": "反弹做空",
            "strategy_files_needed": ["下跌通道交易策略.txt"],
            "bar_by_bar_summary": make_bar_by_bar_summary(5),
            "gate_trace": gate_trace,
            "gate_result": "proceed",
        }
        out_s1 = adj.adjudicate(json.dumps(s1_payload, ensure_ascii=False), Stage1Request())
        assert isinstance(out_s1, StageAccepted), out_s1
        node_23 = next(t for t in out_s1.payload["gate_trace"] if t["node_id"] == "2.3")
        assert node_23["answer"] == "是"
        assert node_23["branch"] == "bearish"
        assert node_23["bar_range"] == "K8-K1"

        # Stage 2: chapter sorting (14 -> 14.1 after 9.0), generic answer aliases, pending/null bar_range inference
        s2_payload = {
            "decision": {
                "order_type": "不下单",
                "order_direction": None,
                "entry_price": None,
                "take_profit_price": None,
                "take_profit_price_2": None,
                "stop_loss_price": None,
                "reasoning": "等待清晰信号棒。",
                "diagnosis_confidence": 65,
                "diagnosis_confidence_reasoning": "结构一致",
                "trade_confidence": 0,
                "trade_confidence_reasoning": "无入场计划",
                "estimated_win_rate": None,
                "estimated_win_rate_reasoning": None,
                "key_factors": ["等待确认"],
                "watch_points": ["观察 K1"],
                "risk_assessment": "中性观望",
                "invalidation_condition": None,
            },
            "diagnosis_summary": {
                "cycle_position": "broad_channel",
                "direction": "bearish",
                "key_signals": ["等待确认"],
            },
            "decision_trace": [
                {
                    "node_id": "14",
                    "question": "禁止行为？",
                    "answer": "未触犯",
                    "reason": "无违规，基于K3",
                    "bar_range": "pending",
                },
                {
                    "node_id": "9.0",
                    "question": "有效信号棒？",
                    "answer": "待确认",
                    "reason": "观察K2-K1",
                    "bar_range": None,
                },
            ],
            "terminal": {"node_id": "9.0", "outcome": "wait", "label": "等待确认"},
            "next_cycle_prediction": {
                "cycle": "broad_channel",
                "direction": "bearish",
                "probabilities": {
                    "spike": 5,
                    "micro_channel": 5,
                    "tight_channel": 10,
                    "normal_channel": 15,
                    "broad_channel": 40,
                    "trending_tr": 10,
                    "trading_range": 10,
                    "extreme_tr": 5,
                },
                "reasoning": "宽通道延续",
                "unpredictable": False,
                "features_used": ["stage1_diagnosis"],
            },
        }
        out_s2 = adj.adjudicate(
            json.dumps(s2_payload, ensure_ascii=False),
            Stage2Request(include_next_bar_prediction=False),
        )
        assert isinstance(out_s2, StageAccepted), out_s2
        trace = out_s2.payload["decision_trace"]
        assert [t["node_id"] for t in trace] == ["9.0", "14.1"]
        assert trace[0]["answer"] == "等待"
        assert trace[0]["bar_range"] == "K2-K1"
        assert trace[1]["answer"] == "否"
        assert trace[1]["bar_range"] == "K3"

    def test_provider_blindness_and_upstream_dag_invariants(self) -> None:
        import ast

        adj_dir = Path(_REPO_ROOT) / "pa_agent" / "ai" / "adjudicator"
        forbidden_symbols = {"AIProviderSettings", "LLMClient", "ProviderProfile"}

        def _is_provider_pkg(name: str) -> bool:
            return name == "pa_agent.ai.provider" or name.startswith("pa_agent.ai.provider.")

        for py_file in sorted(adj_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not _is_provider_pkg(alias.name), f"{py_file.name} imports {alias.name}"
                        for bad in forbidden_symbols:
                            assert bad not in alias.name, f"{py_file.name} imports {alias.name}"
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert not _is_provider_pkg(mod), f"{py_file.name} imports from {mod}"
                    assert not (
                        node.level > 0 and (mod == "provider" or mod.startswith("provider."))
                    ), f"{py_file.name} imports from relative {mod}"
                    for alias in node.names:
                        qualified = f"{mod}.{alias.name}" if mod else alias.name
                        assert not _is_provider_pkg(qualified), (
                            f"{py_file.name} imports {alias.name} from {mod}"
                        )
                        assert alias.name not in forbidden_symbols, (
                            f"{py_file.name} imports {alias.name}"
                        )

        upstream_files = [
            Path(_REPO_ROOT) / "pa_agent" / "ai" / "decision_tree.py",
            Path(_REPO_ROOT) / "pa_agent" / "ai" / "decision_nodes.py",
            Path(_REPO_ROOT) / "pa_agent" / "ai" / "decision_continuity.py",
        ]
        for py_file in upstream_files:
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert "adjudicator" not in alias.name
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert "adjudicator" not in mod, f"{py_file.name} must not import {mod}"
