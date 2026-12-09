"""Unit tests for the Qt-free single-pass analysis result presenter."""
from __future__ import annotations

import ast
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pa_agent.gui import analysis_presenter
from pa_agent.gui.analysis_presenter import (
    AnalysisResultProjection,
    ExceptionDialogProjection,
    PromptFilesProjection,
    StreamStageResult,
    build_exception_debug_bundle,
    project_analysis_result,
)


def _make_full_record(
    *,
    decision_stance: str | None = "aggressive",
    stage1_messages: list[dict[str, Any]] | None = None,
    stage2_messages: list[dict[str, Any]] | None = None,
    stage1_diagnosis: dict[str, Any] | None = None,
    stage2_decision: dict[str, Any] | None = None,
    stage1_response: dict[str, Any] | None = None,
    stage2_response: dict[str, Any] | None = None,
    strategy_files_used: list[str] | None = None,
    experience_loaded: list[dict[str, Any]] | None = None,
    usage_total: dict[str, Any] | None = None,
    exception: dict[str, Any] | None = None,
) -> SimpleNamespace:
    default_s1 = {
        "cycle_position": "broad_channel",
        "direction": "bullish",
        "support_levels": ["1980-1985", "1960"],
        "resistance_levels": ["2040", "2070-2080"],
        "gate_trace": [{"node_id": "0.1", "answer": "是"}],
        "gate_result": "proceed",
    }
    default_s2 = {
        "diagnosis_summary": {
            "cycle_position": "broad_channel",
            "direction": "bullish",
            "key_signals": ["HL pullback"],
        },
        "next_cycle_prediction": {
            "direction": "bullish",
            "probabilities": {
                "broad_channel": 25,
                "trading_range": "60",
                "bad_val": "N/A",
                "tight_channel": 15,
            },
            "reasoning": "动能减弱，大概率转入交易区间",
        },
        "decision": {
            "order_type": "限价单",
            "order_direction": "做多",
            "entry_price": 2000.0,
            "stop_loss_price": 1985.0,
            "take_profit_price": 2035.0,
            "reasoning": "多头宽通道回调买点",
        },
        "decision_trace": [{"node_id": "2.1", "answer": "是"}],
        "terminal": {"node_id": "2.1", "outcome": "order", "label": "限价单"},
        "gate_shortcircuited": False,
    }
    return SimpleNamespace(
        meta=SimpleNamespace(
            timestamp_local_iso="2026-12-09T11:00:00+08:00",
            timestamp_local_ms=1796785200000,
            symbol="ETHUSDT",
            timeframe="15m",
            bar_count=120,
            ai_provider={"model": "test-model"},
            decision_stance=decision_stance,
        ),
        stage1_messages=(
            stage1_messages
            if stage1_messages is not None
            else [
                {"role": "system", "content": "S1 system prompt"},
                {"role": "user", "content": "S1 initial prompt"},
            ]
        ),
        stage1_response=(
            stage1_response
            if stage1_response is not None
            else {
                "reasoning_content": "Stage 1 reasoning text",
                "usage": {"cache_hit_rate_pct": 82.5},
            }
        ),
        stage1_diagnosis=default_s1 if stage1_diagnosis is None else stage1_diagnosis,
        stage2_messages=(
            stage2_messages
            if stage2_messages is not None
            else [
                {"role": "system", "content": "S2 system prompt"},
                {"role": "user", "content": "S2 user prompt"},
            ]
        ),
        stage2_response=(
            stage2_response
            if stage2_response is not None
            else {
                "choices": [
                    {"message": {"reasoning_content": "Stage 2 choices reasoning"}}
                ],
                "usage": {"cache_hit_rate_pct": 64.0},
            }
        ),
        stage2_decision=default_s2 if stage2_decision is None else stage2_decision,
        strategy_files_used=(
            ["strategy_broad_channel.txt"]
            if strategy_files_used is None
            else strategy_files_used
        ),
        experience_loaded=(
            [{"filename": "exp1.json"}, {"filename": "exp2.json"}]
            if experience_loaded is None
            else experience_loaded
        ),
        usage_total=(
            {
                "prompt_tokens": 12000,
                "cached_prompt_tokens": 9000,
                "completion_tokens": 1500,
                "total_tokens": 13500,
            }
            if usage_total is None
            else usage_total
        ),
        exception=exception,
    )


def _make_settings(
    *,
    decision_stance: str = "conservative",
    enable_next_bar_prediction: bool = True,
    structure_flip_cooldown_bars: int = 5,
    context_window: int = 256_000,
) -> SimpleNamespace:
    return SimpleNamespace(
        general=SimpleNamespace(
            decision_stance=decision_stance,
            enable_next_bar_prediction=enable_next_bar_prediction,
            structure_flip_cooldown_bars=structure_flip_cooldown_bars,
        ),
        provider=SimpleNamespace(
            context_window=context_window,
        ),
    )


def test_analysis_presenter_has_zero_pyqt6_imports() -> None:
    """pa_agent/gui/analysis_presenter.py must remain 100% Qt-free."""
    source_path = Path(analysis_presenter.__file__).resolve()
    tree = ast.parse(source_path.read_text(encoding="utf-8"))

    pyqt_imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "PyQt6" or alias.name.startswith("PyQt6."):
                    pyqt_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "PyQt6" or mod.startswith("PyQt6."):
                pyqt_imports.append(mod)

    assert pyqt_imports == []


def test_project_full_record_single_pass_and_stance_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full record runs prepare_stage2_for_ui & enrich_decision_for_chart_overlay once and prefers record stance."""
    prepare_calls: list[dict[str, Any]] = []
    enrich_calls: list[dict[str, Any]] = []

    real_prepare = analysis_presenter.prepare_stage2_for_ui
    real_enrich = analysis_presenter.enrich_decision_for_chart_overlay

    def tracked_prepare(*args: Any, **kwargs: Any) -> dict[str, Any]:
        prepare_calls.append({"args": args, "kwargs": kwargs})
        return real_prepare(*args, **kwargs)

    def tracked_enrich(*args: Any, **kwargs: Any) -> dict[str, Any]:
        enrich_calls.append({"args": args, "kwargs": kwargs})
        return real_enrich(*args, **kwargs)

    monkeypatch.setattr(analysis_presenter, "prepare_stage2_for_ui", tracked_prepare)
    monkeypatch.setattr(
        analysis_presenter, "enrich_decision_for_chart_overlay", tracked_enrich
    )

    record = _make_full_record(decision_stance="aggressive")
    settings = _make_settings(
        decision_stance="conservative",
        enable_next_bar_prediction=False,
        structure_flip_cooldown_bars=7,
    )

    projection = project_analysis_result(record, settings=settings)

    assert isinstance(projection, AnalysisResultProjection)
    assert projection.has_decision is True
    assert len(prepare_calls) == 1
    assert prepare_calls[0]["kwargs"]["skip_next_bar"] is True
    assert len(enrich_calls) == 1
    assert enrich_calls[0]["kwargs"]["cooldown_bars"] == 7

    assert projection.decision_stance == "aggressive"
    assert projection.order_badge_text == "决策: 限价单"
    assert projection.decision_inner is not None
    assert projection.decision_inner["order_type"] == "限价单"
    assert projection.chart_decision is not None
    assert projection.chart_decision["entry_price"] == 2000.0
    assert projection.decision_trace_kwargs == {
        "gate_trace": [{"node_id": "0.1", "answer": "是"}],
        "decision_trace": [{"node_id": "2.1", "answer": "是"}],
        "terminal": {"node_id": "2.1", "outcome": "order", "label": "限价单"},
        "gate_result": "proceed",
        "gate_shortcircuited": False,
    }
    assert projection.exception_dialog is None

    # Projection is immutable (frozen dataclass)
    with pytest.raises(FrozenInstanceError):
        projection.has_decision = False  # type: ignore[misc]


def test_decision_stance_falls_back_to_settings_then_none() -> None:
    """Empty/missing record.meta.decision_stance falls back to settings, then None."""
    record_empty = _make_full_record(decision_stance="")
    settings = _make_settings(decision_stance="balanced")

    proj_fallback = project_analysis_result(record_empty, settings=settings)
    assert proj_fallback.decision_stance == "balanced"

    record_no_meta = _make_full_record()
    record_no_meta.meta = None
    proj_none = project_analysis_result(record_no_meta, settings=None)
    assert proj_none.decision_stance is None


def test_summary_metrics_and_support_resistance_levels() -> None:
    """Computes trend, current/next cycle (best numeric probability), S/R labels, and chart levels."""
    record = _make_full_record()
    projection = project_analysis_result(record)

    assert projection.summary_metrics == {
        "当前趋势": "上涨",
        "当前市场周期": "上涨宽通道",
        "下一个市场周期": "上涨交易区间",
        "支撑区": "1980-1985",
        "阻力区": "2040",
    }
    assert isinstance(projection.support_resistance_levels, tuple)
    assert len(projection.support_resistance_levels) >= 2
    kinds = {lvl.kind for lvl in projection.support_resistance_levels}
    assert kinds == {"support", "resistance"}


def test_summary_metrics_next_cycle_falls_back_to_cycle_key() -> None:
    """When next_cycle_prediction has no probabilities dict, falls back to cycle key."""
    record = _make_full_record(
        stage2_decision={
            "diagnosis_summary": {
                "cycle_position": "trading_range",
                "direction": "bearish",
            },
            "next_cycle_prediction": {
                "cycle": "broad_channel",
                "direction": "bearish",
            },
            "decision": {
                "order_type": "不下单",
                "reasoning": "等待区间突破",
            },
        }
    )

    projection = project_analysis_result(record)

    assert projection.summary_metrics["当前趋势"] == "震荡偏空"
    assert projection.summary_metrics["当前市场周期"] == "下跌交易区间"
    assert projection.summary_metrics["下一个市场周期"] == "下跌宽通道"


def test_support_resistance_levels_handles_extractor_error_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exceptions from chart_levels_from_stage1_diagnosis degrade to empty tuple."""

    def _boom(_diag: Any) -> list[Any]:
        raise RuntimeError("corrupt levels")

    monkeypatch.setattr(analysis_presenter, "chart_levels_from_stage1_diagnosis", _boom)

    projection = project_analysis_result(_make_full_record())

    assert projection.has_decision is True
    assert projection.support_resistance_levels == ()
    assert projection.summary_metrics["当前趋势"] == "上涨"


def test_debug_turns_use_latest_user_message_for_incremental_stage1_and_stage2() -> None:
    """Both Stage 1 and Stage 2 debug turns extract the latest user prompt (incremental support)."""
    record = _make_full_record(
        stage1_messages=[
            {"role": "system", "content": "S1 system"},
            {"role": "user", "content": "S1 old turn 1"},
            {"role": "assistant", "content": "S1 old reply 1"},
            {"role": "user", "content": "S1 latest incremental prompt"},
        ],
        stage2_messages=[
            {"role": "system", "content": "S2 system"},
            {"role": "user", "content": "S2 initial prompt"},
            {"role": "assistant", "content": "S2 retryable reply"},
            {"role": "user", "content": "S2 latest retry prompt"},
        ],
    )

    projection = project_analysis_result(record)

    assert len(projection.debug_turns) == 2
    s1_turn, s2_turn = projection.debug_turns
    assert s1_turn["label"] == "Stage1 诊断"
    assert s1_turn["system_prompt"] == "S1 system"
    assert s1_turn["user_prompt"] == "S1 latest incremental prompt"
    assert json.loads(s1_turn["validation_info"])["cycle_position"] == "broad_channel"

    assert s2_turn["label"] == "Stage2 决策"
    assert s2_turn["system_prompt"] == "S2 system"
    assert s2_turn["user_prompt"] == "S2 latest retry prompt"
    assert json.loads(s2_turn["validation_info"])["decision"]["order_type"] == "限价单"


def test_prompt_files_stream_stages_and_cache_hits() -> None:
    """Projects prompt file lists, experience count, stream stages with reasoning, and cache hits."""
    record = _make_full_record(
        strategy_files_used=["strategy_broad_channel.txt"],
        experience_loaded=[{"filename": "a.json"}, {"filename": "b.json"}],
    )

    projection = project_analysis_result(record)

    assert isinstance(projection.prompt_files, PromptFilesProjection)
    assert len(projection.prompt_files.stage1_files) > 0
    assert "strategy_broad_channel.txt" in projection.prompt_files.stage2_files
    assert projection.prompt_files.experience_count == 2

    assert len(projection.stream_stage_results) == 2
    s1_stage, s2_stage = projection.stream_stage_results
    assert isinstance(s1_stage, StreamStageResult)
    assert s1_stage.title == "阶段一：市场诊断"
    assert json.loads(s1_stage.content_json)["cycle_position"] == "broad_channel"
    assert s1_stage.reasoning == "Stage 1 reasoning text"

    assert isinstance(s2_stage, StreamStageResult)
    assert s2_stage.title == "阶段二：交易决策"
    assert json.loads(s2_stage.content_json)["decision"]["order_type"] == "限价单"
    assert s2_stage.reasoning == "Stage 2 choices reasoning"

    assert projection.cache_hits == {"stage1": 82.5, "stage2": 64.0}


def test_token_display_parity_across_live_and_demo_modes() -> None:
    """token_display is computed identically for live and demo modes, with fallbacks."""
    record = _make_full_record(
        usage_total={
            "prompt_tokens": 12000,
            "cached_prompt_tokens": 9000,
            "completion_tokens": 1500,
            "total_tokens": 13500,
        }
    )
    settings = _make_settings(context_window=256_000)

    live_proj = project_analysis_result(record, settings=settings, demo_mode=False)
    demo_proj = project_analysis_result(record, settings=settings, demo_mode=True)

    expected = {
        "context_used": 13500,
        "context_window": 256_000,
        "total_input": 12000,
        "total_cached_input": 9000,
        "total_output": 1500,
    }
    assert live_proj.token_display == expected
    assert demo_proj.token_display == expected

    # Missing total_tokens falls back to prompt_tokens + completion_tokens; missing settings defaults to 1_000_000
    record_fallback = _make_full_record(
        usage_total={
            "prompt_tokens": 4000,
            "cached_prompt_tokens": 1000,
            "completion_tokens": 600,
        }
    )
    fallback_proj = project_analysis_result(record_fallback, settings=None, demo_mode=True)
    assert fallback_proj.token_display == {
        "context_used": 4600,
        "context_window": 1_000_000,
        "total_input": 4000,
        "total_cached_input": 1000,
        "total_output": 600,
    }

    # Empty usage_total yields None
    record_empty_usage = _make_full_record(usage_total={})
    assert project_analysis_result(record_empty_usage).token_display is None


def test_partial_error_record_provider_call_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial/error record with no stage2_decision yields has_decision=False and call-error dialog."""
    prepare_calls = 0
    enrich_calls = 0

    def _forbid_prepare(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal prepare_calls
        prepare_calls += 1
        return {}

    def _forbid_enrich(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal enrich_calls
        enrich_calls += 1
        return {}

    monkeypatch.setattr(analysis_presenter, "prepare_stage2_for_ui", _forbid_prepare)
    monkeypatch.setattr(
        analysis_presenter, "enrich_decision_for_chart_overlay", _forbid_enrich
    )

    exc_info = {
        "stage": "stage2",
        "type": "rate_limited",
        "error_summary": "HTTP 429 Too Many Requests",
        "message": "Too many requests",
    }
    record = _make_full_record(
        stage2_decision={},
        stage2_response={"error": "rate limit"},
        exception=exc_info,
    )

    projection = project_analysis_result(record, settings=_make_settings())

    assert prepare_calls == 0
    assert enrich_calls == 0
    assert projection.has_decision is False
    assert projection.stage2_full is None
    assert projection.decision_inner is None
    assert projection.chart_decision is None
    assert projection.order_badge_text == ""
    assert projection.summary_metrics == {}
    assert projection.support_resistance_levels == ()
    assert projection.decision_trace_kwargs is None

    # Stage 1 still rendered in stream_stage_results, prompt_files & token_display still populated
    assert len(projection.stream_stage_results) == 1
    assert projection.stream_stage_results[0].title == "阶段一：市场诊断"
    assert len(projection.prompt_files.stage1_files) > 0
    assert projection.token_display is not None

    # Debug turns include Stage 1, Stage 2 (with exception JSON), and ⚠ 异常
    assert [t["label"] for t in projection.debug_turns] == [
        "Stage1 诊断",
        "Stage2 决策",
        "⚠ 异常",
    ]
    assert json.loads(projection.debug_turns[1]["validation_info"])["type"] == "rate_limited"
    assert json.loads(projection.debug_turns[2]["validation_info"])["type"] == "rate_limited"

    # Provider call error dialog populated
    dlg = projection.exception_dialog
    assert isinstance(dlg, ExceptionDialogProjection)
    assert dlg.headline == "分析失败：请求被限流（429）"
    assert dlg.detail == "HTTP 429 Too Many Requests"
    assert dlg.status_message == "分析失败：请求被限流（429）"
    assert dlg.is_truncation_hint is False
    assert dlg.truncation_key is None
    assert "请求被限流（429）" in dlg.debug_bundle
    assert "--- Exception JSON ---" in dlg.debug_bundle
    assert "--- stage2 API raw（节选）---" in dlg.debug_bundle


def test_partial_error_record_validation_truncation_hint() -> None:
    """Validation failure with truncation keyword flags truncation hint and caps key at 300 chars."""
    long_msg = "JSON 正文被截断：" + ("x" * 400)
    exc_info = {
        "stage": "stage1",
        "type": "validation_error",
        "category": "a",
        "message": long_msg,
        "raw_text": '{"cycle_position": "broad_channel"',
    }
    record = _make_full_record(
        stage1_diagnosis={},
        stage2_decision={},
        stage1_response={"raw": "truncated-api-payload"},
        exception=exc_info,
    )

    projection = project_analysis_result(record)

    assert projection.has_decision is False
    assert projection.stream_stage_results == ()
    assert [t["label"] for t in projection.debug_turns] == [
        "Stage1 诊断",
        "Stage2 决策",
        "⚠ 异常",
    ]
    assert json.loads(projection.debug_turns[0]["validation_info"])["category"] == "a"
    assert projection.debug_turns[1]["validation_info"] == "（验证失败或无数据）"

    dlg = projection.exception_dialog
    assert isinstance(dlg, ExceptionDialogProjection)
    assert dlg.headline == "分析未通过（validation_error）"
    assert dlg.detail == f"a: {long_msg}"
    assert dlg.status_message is None
    assert dlg.is_truncation_hint is True
    assert dlg.truncation_key == long_msg[:300]
    assert len(dlg.truncation_key) == 300
    assert "阶段一校验失败时程序会自动重试" in dlg.debug_bundle
    assert "--- AI 原始正文（截断）---" in dlg.debug_bundle
    assert "--- stage1 API raw（节选）---" in dlg.debug_bundle


def test_build_exception_debug_bundle_truncates_raw_text_and_handles_stage2_and_non_json_raw() -> None:
    """build_exception_debug_bundle formats stage2 note, rule diagnostics, >8000 raw_text notice, and non-JSON raw."""
    raw_text = "A" * 8050
    exc_info = {
        "stage": "stage2",
        "type": "validation_error",
        "category": "b",
        "message": "字段校验失败",
        "diagnostics": [
            {
                "kind": "metrics",
                "field_path": "decision.risk_reward_ratio",
                "detail": "盈亏比不足",
                "retryability": "always",
            }
        ],
        "raw_text": raw_text,
    }
    record = SimpleNamespace(stage2_response={"non_serializable": {1, 2, 3}})

    bundle = build_exception_debug_bundle(exc_info, record=record)

    assert "阶段二校验失败时程序会自动重试" in bundle
    assert "--- Exception JSON ---" in bundle
    assert "--- 规则摘要 ---" in bundle
    assert "盈亏比不足" in bundle
    assert "--- AI 原始正文（截断）---" in bundle
    assert "…（共 8050 字符，完整内容见「原始」页 Raw Response）" in bundle
    assert "--- stage2 API raw（节选）---" in bundle
    assert "non_serializable" in bundle


def test_detect_truncation_hint_lives_in_provider_errors_and_presenter_has_no_duplicate() -> None:
    """Truncation keyword classification has a single source of truth in provider_errors."""
    from pa_agent.ai import provider_errors

    detect = provider_errors.detect_truncation_hint

    assert detect(None) is None
    assert detect({}) is None
    assert detect({"message": "普通字段校验失败"}) is None

    for kw in (
        "被截断",
        "未闭合对象",
        "正文 content 为空",
        "思考占满输出额度",
        "思考在输出阶段",
    ):
        long_msg = f"prefix {kw} " + ("z" * 400)
        key = detect({"message": long_msg})
        assert key == long_msg[:300]
        assert len(key) == 300

    presenter_source = Path(analysis_presenter.__file__).resolve().read_text(encoding="utf-8")
    assert "_TRUNCATION_KEYWORDS" not in presenter_source
    assert "思考占满输出额度" not in presenter_source


def test_projection_closed_set_typing_for_cache_hits_and_decision_stance() -> None:
    """StageKey literal types cache_hits and decision_stance normalizes aliases to DecisionStance."""
    from typing import get_args, get_type_hints

    assert hasattr(analysis_presenter, "StageKey")
    assert set(get_args(analysis_presenter.StageKey)) == {"stage1", "stage2"}

    hints = get_type_hints(AnalysisResultProjection)
    assert hints["cache_hits"] == dict[analysis_presenter.StageKey, float]

    # Alias stance in record meta normalizes to canonical DecisionStance
    record_zh = _make_full_record(decision_stance="激进")
    proj_zh = project_analysis_result(record_zh)
    assert proj_zh.decision_stance == "aggressive"




