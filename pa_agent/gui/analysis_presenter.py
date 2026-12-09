"""Qt-free single-pass projection from AnalysisRecord to GUI panel view models."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Literal

from pa_agent.ai.adjudicator import format_exception_diagnostics
from pa_agent.ai.cycle_enums import (
    format_cycle_with_direction,
    format_trend_label,
)
from pa_agent.ai.decision_stance import DecisionStance, normalize_stance
from pa_agent.ai.prompt_assembler import (
    stage1_prompt_txt_files,
    stage2_prompt_txt_files,
)
from pa_agent.ai.provider_errors import detect_truncation_hint, format_call_error_dialog
from pa_agent.ai.response_extract import reasoning_from_response
from pa_agent.gui.chart_decision_overlay import enrich_decision_for_chart_overlay
from pa_agent.gui.stage2_payload import prepare_stage2_for_ui
from pa_agent.gui.support_resistance import (
    chart_levels_from_stage1_diagnosis,
    nearest_support_resistance_labels,
)

StageKey = Literal["stage1", "stage2"]


@dataclass(frozen=True)
class StreamStageResult:
    """Rendered stage result for the AI stream / conversation panel."""

    title: str
    content_json: str
    reasoning: str


@dataclass(frozen=True)
class PromptFilesProjection:
    """Prompt file lists and loaded experience count for the prompt-files panel."""

    stage1_files: tuple[str, ...]
    stage2_files: tuple[str, ...]
    experience_count: int


@dataclass(frozen=True)
class ExceptionDialogProjection:
    """User-facing exception dialog copy, truncation hint, and debug bundle."""

    headline: str
    detail: str
    status_message: str | None
    debug_bundle: str
    is_truncation_hint: bool
    truncation_key: str | None
    title: str = "分析校验失败"


@dataclass(frozen=True)
class AnalysisResultProjection:
    """Single-pass immutable projection of an AnalysisRecord for all GUI panels."""

    stage1_diagnosis: dict[str, Any]
    stage2_full: dict[str, Any] | None
    has_decision: bool
    decision_inner: dict[str, Any] | None
    chart_decision: dict[str, Any] | None
    decision_stance: DecisionStance | None
    order_badge_text: str
    summary_metrics: dict[str, str]
    support_resistance_levels: tuple[Any, ...]
    decision_trace_kwargs: dict[str, Any] | None
    debug_turns: tuple[dict[str, Any], ...]
    prompt_files: PromptFilesProjection
    stream_stage_results: tuple[StreamStageResult, ...]
    cache_hits: dict[StageKey, float]
    token_display: dict[str, Any] | None
    exception_dialog: ExceptionDialogProjection | None


def _best_probability_key(probs: dict[str, Any]) -> str | None:
    """Return the key with highest numeric probability; tolerate bad values."""
    best_key: str | None = None
    best_val = -1.0
    for key, raw in probs.items():
        if isinstance(raw, bool):
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(val):
            continue
        if val > best_val:
            best_val = val
            best_key = str(key)
    return best_key


def _build_summary_metrics(
    stage2_full: dict[str, Any],
    stage1_diagnosis: dict[str, Any],
) -> dict[str, str]:
    raw_diag = stage2_full.get("diagnosis_summary")
    diag = raw_diag if isinstance(raw_diag, dict) else {}

    cur_cycle = diag.get("cycle_position") or ""
    cur_cycle_zh = format_cycle_with_direction(cur_cycle, diag.get("direction"))

    next_cycle_zh = "—"
    raw_ncp = stage2_full.get("next_cycle_prediction")
    ncp = raw_ncp if isinstance(raw_ncp, dict) else {}
    probs = ncp.get("probabilities")
    if isinstance(probs, dict) and probs:
        best_key = _best_probability_key(probs)
        if best_key:
            next_cycle_zh = format_cycle_with_direction(best_key, ncp.get("direction"))
    else:
        cycle_key = ncp.get("cycle")
        if cycle_key:
            next_cycle_zh = format_cycle_with_direction(cycle_key, ncp.get("direction"))

    cur_trend_zh = format_trend_label(diag.get("direction"), cur_cycle)
    sup_label, res_label = nearest_support_resistance_labels(stage1_diagnosis)

    return {
        "当前趋势": cur_trend_zh,
        "当前市场周期": cur_cycle_zh,
        "下一个市场周期": next_cycle_zh,
        "支撑区": sup_label,
        "阻力区": res_label,
    }


def _extract_first_message(messages: list[Any], role: str) -> str:
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == role:
            return str(msg.get("content", "") or "")
    return ""


def _extract_latest_message(messages: list[Any], role: str) -> str:
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == role:
            return str(msg.get("content", "") or "")
    return ""


def _build_debug_turns(
    record: Any,
    stage1_diagnosis: dict[str, Any],
    stage2_full: dict[str, Any] | None,
    exc_info: dict[str, Any] | None,
    exc_json: str,
) -> tuple[dict[str, Any], ...]:
    turns: list[dict[str, Any]] = []

    s1_msgs = getattr(record, "stage1_messages", None) or []
    s1_raw = getattr(record, "stage1_response", None) or {}
    if exc_info and exc_info.get("stage") == "stage1":
        s1_validation = exc_json
    elif stage1_diagnosis:
        s1_validation = json.dumps(stage1_diagnosis, ensure_ascii=False, indent=2)
    else:
        s1_validation = "（验证失败或无数据）"
    turns.append(
        {
            "label": "Stage1 诊断",
            "system_prompt": _extract_first_message(s1_msgs, "system"),
            "user_prompt": _extract_latest_message(s1_msgs, "user"),
            "raw_response": s1_raw,
            "validation_info": s1_validation,
        }
    )

    s2_msgs = getattr(record, "stage2_messages", None) or []
    s2_raw = getattr(record, "stage2_response", None) or {}
    if exc_info and exc_info.get("stage") == "stage2":
        s2_validation = exc_json
    elif stage2_full:
        s2_validation = json.dumps(stage2_full, ensure_ascii=False, indent=2)
    else:
        s2_validation = "（验证失败或无数据）"
    turns.append(
        {
            "label": "Stage2 决策",
            "system_prompt": _extract_first_message(s2_msgs, "system"),
            "user_prompt": _extract_latest_message(s2_msgs, "user"),
            "raw_response": s2_raw,
            "validation_info": s2_validation,
        }
    )

    if exc_info:
        turns.append(
            {
                "label": "⚠ 异常",
                "system_prompt": "",
                "user_prompt": "",
                "raw_response": {},
                "validation_info": exc_json,
            }
        )

    return tuple(turns)


def _build_prompt_files(record: Any) -> PromptFilesProjection:
    strategy = getattr(record, "strategy_files_used", None) or []
    experience = getattr(record, "experience_loaded", None) or []
    return PromptFilesProjection(
        stage1_files=tuple(stage1_prompt_txt_files()),
        stage2_files=tuple(stage2_prompt_txt_files(strategy)),
        experience_count=len(experience),
    )


def _extract_cache_hit_pct(raw_response: Any) -> float | None:
    if not isinstance(raw_response, dict):
        return None
    usage = raw_response.get("usage")
    if not isinstance(usage, dict):
        return None
    hit_pct = usage.get("cache_hit_rate_pct")
    if hit_pct is None or isinstance(hit_pct, bool):
        return None
    try:
        return float(hit_pct)
    except (TypeError, ValueError):
        return None


def _build_stream_stages_and_cache_hits(
    record: Any,
    stage1_diagnosis: dict[str, Any],
    stage2_full: dict[str, Any] | None,
) -> tuple[tuple[StreamStageResult, ...], dict[StageKey, float]]:
    stages: list[StreamStageResult] = []
    cache_hits: dict[StageKey, float] = {}

    s1_raw = getattr(record, "stage1_response", None) or {}
    if stage1_diagnosis:
        stages.append(
            StreamStageResult(
                title="阶段一：市场诊断",
                content_json=json.dumps(stage1_diagnosis, ensure_ascii=False, indent=2),
                reasoning=reasoning_from_response(s1_raw if isinstance(s1_raw, dict) else None),
            )
        )
    s1_hit_pct = _extract_cache_hit_pct(s1_raw)
    if s1_hit_pct is not None:
        cache_hits["stage1"] = s1_hit_pct

    s2_raw = getattr(record, "stage2_response", None) or {}
    if stage2_full:
        stages.append(
            StreamStageResult(
                title="阶段二：交易决策",
                content_json=json.dumps(stage2_full, ensure_ascii=False, indent=2),
                reasoning=reasoning_from_response(s2_raw if isinstance(s2_raw, dict) else None),
            )
        )
    s2_hit_pct = _extract_cache_hit_pct(s2_raw)
    if s2_hit_pct is not None:
        cache_hits["stage2"] = s2_hit_pct

    return tuple(stages), cache_hits


def _build_token_display(record: Any, settings: Any) -> dict[str, Any] | None:
    usage_total = getattr(record, "usage_total", None) or {}
    if not isinstance(usage_total, dict) or not usage_total:
        return None

    context_window = 1_000_000
    provider = getattr(settings, "provider", None) if settings is not None else None
    if provider is not None:
        context_window = getattr(provider, "context_window", 1_000_000) or 1_000_000

    prompt_tokens = usage_total.get("prompt_tokens", 0)
    cached_tokens = usage_total.get("cached_prompt_tokens", 0)
    completion_tokens = usage_total.get("completion_tokens", 0)
    total_tokens = usage_total.get("total_tokens", 0) or (prompt_tokens + completion_tokens)
    return {
        "context_used": total_tokens,
        "context_window": context_window,
        "total_input": prompt_tokens,
        "total_cached_input": cached_tokens,
        "total_output": completion_tokens,
    }


def _resolve_decision_stance(record: Any, settings: Any) -> DecisionStance | None:
    meta = getattr(record, "meta", None)
    record_stance = getattr(meta, "decision_stance", None) if meta is not None else None
    if isinstance(record_stance, str):
        record_stance = record_stance.strip() or None

    settings_general = getattr(settings, "general", None) if settings is not None else None
    settings_stance = (
        getattr(settings_general, "decision_stance", None)
        if settings_general is not None
        else None
    )
    if isinstance(settings_stance, str):
        settings_stance = settings_stance.strip() or None

    raw = record_stance or settings_stance
    return normalize_stance(raw) if raw is not None else None


def build_exception_debug_bundle(
    exc_info: dict[str, Any],
    *,
    record: Any = None,
) -> str:
    """Format full text for validation / call-failure debug dialogs."""
    parts: list[str] = []
    stage = exc_info.get("stage", "")
    call_dialog = format_call_error_dialog(exc_info)
    if call_dialog is not None:
        parts.append(call_dialog.note)
    elif stage == "stage2":
        parts.append(
            "【说明】阶段二校验失败时程序会自动重试（格式类错误，见 ValidationSettings）；"
            "请根据下方信息修改提示词/模型输出或手动重新「提交分析」。\n"
        )
    elif stage == "stage1":
        parts.append(
            "【说明】阶段一校验失败时程序会自动重试（格式类错误，见 ValidationSettings）；"
            "请根据下方信息排查后手动重新「提交分析」。\n"
        )

    parts.append("--- Exception JSON ---\n")
    parts.append(json.dumps(exc_info, ensure_ascii=False, indent=2))

    rule_summary = format_exception_diagnostics(exc_info)
    if rule_summary:
        parts.append("\n--- 规则摘要 ---\n")
        parts.append(rule_summary)

    raw_text = exc_info.get("raw_text")
    if isinstance(raw_text, str) and raw_text.strip():
        parts.append("\n--- AI 原始正文（截断）---\n")
        parts.append(raw_text[:8000])
        if len(raw_text) > 8000:
            parts.append(
                f"\n…（共 {len(raw_text)} 字符，完整内容见「原始」页 Raw Response）"
            )

    if record is not None:
        stage_key = f"{stage}_response" if stage in ("stage1", "stage2") else ""
        raw = getattr(record, stage_key, None) if stage_key else None
        if raw:
            parts.append(f"\n--- {stage} API raw（节选）---\n")
            try:
                parts.append(json.dumps(raw, ensure_ascii=False, indent=2)[:6000])
            except TypeError:
                parts.append(str(raw)[:6000])

    return "\n".join(parts).strip()


def _build_exception_dialog(
    exc_info: dict[str, Any],
    *,
    record: Any = None,
) -> ExceptionDialogProjection:
    msg = str(exc_info.get("message", "") or "")
    truncation_key = detect_truncation_hint(exc_info)
    is_truncation_hint = truncation_key is not None

    call_dialog = format_call_error_dialog(exc_info)
    if call_dialog is not None:
        title = call_dialog.title
        headline = call_dialog.headline
        detail = call_dialog.detail
        status_message: str | None = call_dialog.status_message
    else:
        title = "分析校验失败"
        err_type = exc_info.get("type", "error")
        category = exc_info.get("category", "")
        detail = f"{category}: {msg}" if category else (msg or str(err_type))
        headline = f"分析未通过（{err_type}）"
        status_message = None

    return ExceptionDialogProjection(
        headline=headline,
        detail=detail,
        status_message=status_message,
        debug_bundle=build_exception_debug_bundle(exc_info, record=record),
        is_truncation_hint=is_truncation_hint,
        truncation_key=truncation_key,
        title=title,
    )


def project_analysis_result(
    record: Any,
    *,
    settings: Any = None,
    frame: Any = None,
    previous_record: Any = None,
    demo_mode: bool = False,
) -> AnalysisResultProjection:
    """Project an AnalysisRecord once into immutable view-model data for GUI panels."""
    _ = demo_mode
    raw_s1 = getattr(record, "stage1_diagnosis", None)
    stage1_diagnosis: dict[str, Any] = raw_s1 if isinstance(raw_s1, dict) else {}

    raw_s2 = getattr(record, "stage2_decision", None)
    stage2_full: dict[str, Any] | None = (
        raw_s2 if isinstance(raw_s2, dict) and raw_s2 else None
    )
    has_decision = stage2_full is not None
    decision_stance = _resolve_decision_stance(record, settings)

    decision_inner: dict[str, Any] | None = None
    chart_decision: dict[str, Any] | None = None
    order_badge_text = ""
    summary_metrics: dict[str, str] = {}
    support_resistance_levels: tuple[Any, ...] = ()
    decision_trace_kwargs: dict[str, Any] | None = None

    if stage2_full is not None:
        settings_general = getattr(settings, "general", None) if settings is not None else None
        skip_next_bar = (
            not bool(getattr(settings_general, "enable_next_bar_prediction", False))
            if settings is not None
            else False
        )
        decision_inner = prepare_stage2_for_ui(
            stage2_full,
            stage1_json=stage1_diagnosis or None,
            skip_next_bar=skip_next_bar,
        )
        cooldown = 3
        if settings_general is not None:
            cooldown = int(getattr(settings_general, "structure_flip_cooldown_bars", 3) or 3)
        chart_decision = enrich_decision_for_chart_overlay(
            decision_inner,
            stage2_full=stage2_full,
            frame=frame,
            stage1_json=stage1_diagnosis or None,
            previous_record=previous_record,
            cooldown_bars=cooldown,
        )
        order = decision_inner.get("order_type", "—")
        order_badge_text = f"决策: {order}"
        summary_metrics = _build_summary_metrics(stage2_full, stage1_diagnosis)
        try:
            support_resistance_levels = tuple(
                chart_levels_from_stage1_diagnosis(stage1_diagnosis)
            )
        except Exception:  # noqa: BLE001
            support_resistance_levels = ()
        decision_trace_kwargs = {
            "gate_trace": stage1_diagnosis.get("gate_trace"),
            "decision_trace": stage2_full.get("decision_trace"),
            "terminal": stage2_full.get("terminal"),
            "gate_result": stage1_diagnosis.get("gate_result"),
            "gate_shortcircuited": bool(stage2_full.get("gate_shortcircuited")),
        }

    raw_exc = getattr(record, "exception", None)
    exc_info: dict[str, Any] | None = (
        raw_exc if isinstance(raw_exc, dict) and raw_exc else None
    )
    exc_json = json.dumps(exc_info, ensure_ascii=False, indent=2) if exc_info else ""

    debug_turns = _build_debug_turns(
        record,
        stage1_diagnosis,
        stage2_full,
        exc_info,
        exc_json,
    )
    prompt_files = _build_prompt_files(record)
    stream_stage_results, cache_hits = _build_stream_stages_and_cache_hits(
        record,
        stage1_diagnosis,
        stage2_full,
    )
    token_display = _build_token_display(record, settings)
    exception_dialog = (
        _build_exception_dialog(exc_info, record=record) if exc_info else None
    )

    return AnalysisResultProjection(
        stage1_diagnosis=stage1_diagnosis,
        stage2_full=stage2_full,
        has_decision=has_decision,
        decision_inner=decision_inner,
        chart_decision=chart_decision,
        decision_stance=decision_stance,
        order_badge_text=order_badge_text,
        summary_metrics=summary_metrics,
        support_resistance_levels=support_resistance_levels,
        decision_trace_kwargs=decision_trace_kwargs,
        debug_turns=debug_turns,
        prompt_files=prompt_files,
        stream_stage_results=stream_stage_results,
        cache_hits=cache_hits,
        token_display=token_display,
        exception_dialog=exception_dialog,
    )
