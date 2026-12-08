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

    def test_decision_tree_owns_fix_bar_range_without_trace_normalize(self) -> None:
        probe = (
            "import sys\n"
            "from pa_agent.ai.decision_tree import fix_bar_range_string, normalize_bar_range\n"
            "assert fix_bar_range_string('K1-K4') == 'K4-K1'\n"
            "assert fix_bar_range_string('K1,K7') == 'K7-K1'\n"
            "assert fix_bar_range_string('全局', default_max_seq=50) == 'K50-K1'\n"
            "assert normalize_bar_range({'bar_range': 'K1-K5'}) == 'K5-K1'\n"
            "assert 'pa_agent.ai.trace_normalize' not in sys.modules\n"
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
            hint_key="trade_metrics_rr",
            feedback_target="decision.take_profit_price",
        )
        as_dict = diag.to_dict()
        restored = StageDiagnostic.from_dict(as_dict)
        assert restored == diag
        assert "【盈亏比/方程】" in diag.format_zh()
        assert "RR=0.8" in diag.format_zh()
        assert diag.to_legacy_field_token() == "metrics:RR=0.8 低于最低要求 1.0"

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
        from pa_agent.ai.adjudicator._syntax import (
            ParsedJson,
            SyntaxFailure,
            coalesce_reply_text,
            parse_stage_json,
        )

        # Coalescing prefers content JSON, falls back to reasoning JSON
        assert coalesce_reply_text('{"a": 1}', '{"b": 2}') == '{"a": 1}'
        assert coalesce_reply_text("纯说明文字", '```json\n{"b": 2}\n```') == '{"b": 2}'

        # Prose + embedded fence + smart quotes + semicolon separator + unescaped inner quotes
        messy = (
            '下面是结果：\n```json\n'
            '{"cycle_position": \u201ctrading_range\u201d; '
            '"note": "价格在"区间中部"震荡"}\n'
            '```\n以上。'
        )
        parsed = parse_stage_json(messy, stage="stage1")
        assert isinstance(parsed, ParsedJson)
        assert parsed.obj["cycle_position"] == "trading_range"
        assert '区间中部' in parsed.obj["note"]

        # Intrusive fence injected mid-string value
        intrusive = '"cycle_position": "tr\n```json\n{\nading_range", "direction": "neutral"}'
        parsed_intrusive = parse_stage_json(intrusive, stage="stage1")
        assert isinstance(parsed_intrusive, ParsedJson)
        assert parsed_intrusive.obj["cycle_position"] == "trading_range"

        # Raw control char inside JSON string
        ctrl = '{"summary": "第一行\n第二行\t缩进"}'
        parsed_ctrl = parse_stage_json(ctrl, stage="stage1")
        assert isinstance(parsed_ctrl, ParsedJson)
        assert parsed_ctrl.obj["summary"] == "第一行\n第二行\t缩进"

        # Unclosed string before closing brace
        unclosed = '{"summary":"unfinished\n}'
        parsed_unclosed = parse_stage_json(unclosed, stage="stage1")
        assert isinstance(parsed_unclosed, ParsedJson)
        assert parsed_unclosed.obj["summary"] == "unfinished"

        # Stage 1 truncation repair injects minimal gate_trace when enabled
        truncated_s1 = '{"cycle_position": "trading_range", "direction": "neutral",'
        repaired_s1 = parse_stage_json(
            truncated_s1, stage="stage1", disable_truncation_repair=False
        )
        assert isinstance(repaired_s1, ParsedJson)
        assert repaired_s1.obj["gate_result"] == "unknown"
        assert isinstance(repaired_s1.obj["gate_trace"], list)

        # Disabled truncation repair rejects the trailing-comma truncated Stage 1 JSON
        rejected_s1 = parse_stage_json(
            truncated_s1, stage="stage1", disable_truncation_repair=True
        )
        assert isinstance(rejected_s1, SyntaxFailure)
        assert rejected_s1.category == "a"


class TestCanonicalAliasesAndTracePrimitives:
    """Verify reconciled canonical enums/aliases, trace primitives, and architectural guards."""

    def test_reconciled_signal_bar_quality_and_proceed_tokens(self) -> None:
        from pa_agent.ai.adjudicator._aliases import (
            DIRECTION_BRANCH_ALIASES,
            PROCEED_FINAL_TOKENS,
            SECTION_14_DENIAL_PHRASES,
            SIGNAL_BAR_QUALITY_ALIASES,
            normalize_bar_role,
            normalize_bar_type,
            normalize_context_effect,
            normalize_cycle_branch,
            normalize_direction_branch,
            normalize_order_direction,
            normalize_order_type,
            normalize_signal_bar_quality,
        )

        # Previously drifted Stage 1 vs Stage 2 signal_bar.quality aliases reconciled
        assert SIGNAL_BAR_QUALITY_ALIASES["valid"] == "medium"
        assert SIGNAL_BAR_QUALITY_ALIASES["有效"] == "medium"
        assert SIGNAL_BAR_QUALITY_ALIASES["invalid"] == "invalid"
        assert SIGNAL_BAR_QUALITY_ALIASES["low"] == "weak"
        assert SIGNAL_BAR_QUALITY_ALIASES["high"] == "strong"
        assert normalize_signal_bar_quality("valid（满足条件）") == "medium"
        assert normalize_signal_bar_quality("弱") == "weak"

        # Previously drifted trace proceed-token sets reconciled
        assert "进入阶段二" in PROCEED_FINAL_TOKENS
        assert "闸门通过" in PROCEED_FINAL_TOKENS
        assert "proceed" in PROCEED_FINAL_TOKENS

        # Direction & cycle & section-14 phrases unified
        assert DIRECTION_BRANCH_ALIASES["bear"] == "bearish"
        assert DIRECTION_BRANCH_ALIASES["bull"] == "bullish"
        assert normalize_direction_branch("空头") == "bearish"
        assert normalize_cycle_branch("交易区间") == "trading_range"
        assert "未触犯" in SECTION_14_DENIAL_PHRASES
        assert "通过扫描" in SECTION_14_DENIAL_PHRASES

        # Other canonical normalizers
        assert normalize_bar_type("ine") == "inside"
        assert normalize_bar_type("trend_bull（强阳）") == "trend_bull"
        assert normalize_bar_role("follow-through") == "confirmation"
        assert normalize_context_effect("strengthens_bash") == "strengthens_bear"
        assert normalize_order_direction("short") == "做空"
        assert normalize_order_type("limit_order") == "限价单"

    def test_shared_trace_normalization_primitives(self) -> None:
        from pa_agent.ai.adjudicator._trace_common import (
            normalize_trace_item,
            normalize_trace_list,
        )

        item = {
            "node_id": "§2.3",
            "question": "方向？",
            "answer": "空头",
            "reason": "K8 跌破支撑后 K1 延续",
            "bar_range": "K1-K5",
        }
        normalize_trace_item(item, default_max_seq=50)
        assert item["node_id"] == "2.3"
        assert item["answer"] == "是"
        assert item["branch"] == "bearish"
        # Reversed K1-K5 fixed AND expanded to include K8 cited in reason
        assert item["bar_range"] == "K8-K1"

        trace = [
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
        ]
        normalize_trace_list(trace, default_max_seq=20)
        assert [t["node_id"] for t in trace] == ["9.0", "14.1"]
        assert trace[0]["answer"] == "等待"
        assert trace[0]["bar_range"] == "K2-K1"
        assert trace[1]["answer"] == "否"
        assert trace[1]["bar_range"] == "K3"

    def test_provider_blindness_and_upstream_dag_invariants(self) -> None:
        import ast

        adj_dir = Path(_REPO_ROOT) / "pa_agent" / "ai" / "adjudicator"
        forbidden_provider_tokens = {"llm_client", "mimo_compat", "AIProviderSettings"}

        for py_file in sorted(adj_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for bad in forbidden_provider_tokens:
                            assert bad not in alias.name, f"{py_file.name} imports {alias.name}"
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    for bad in forbidden_provider_tokens:
                        assert bad not in mod, f"{py_file.name} imports from {mod}"
                    for alias in node.names:
                        assert alias.name not in forbidden_provider_tokens, (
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
                        assert "trace_normalize" not in alias.name
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert "adjudicator" not in mod, f"{py_file.name} must not import {mod}"
                    assert "trace_normalize" not in mod, f"{py_file.name} must not import {mod}"
