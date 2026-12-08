"""Structured Chinese diagnostic labels, user-message enrichment, and legacy fallback."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pa_agent.ai.adjudicator._types import (
    DiagnosticKind,
    FailureCategory,
    StageDiagnostic,
    StageName,
    StageRejected,
)
from pa_agent.ai.provider_errors import (
    PROVIDER_QUOTA_USER_MESSAGE,
    is_provider_quota_exhausted,
)

# ── Structured diagnostic labels (zero prefix scanning) ──────────────────────

_KIND_LABELS: dict[DiagnosticKind, str] = {
    "syntax": "【JSON语法】",
    "plain_text": "【非JSON输出】",
    "provider_quota": "【API 额度】",
    "missing_field": "缺少字段: ",
    "gate": "【闸门】",
    "stage1_coherence": "【阶段一】",
    "stage2_coherence": "【阶段二】",
    "trace_structure": "【决策路径】",
    "trace_semantic": "【路径语义】",
    "no_order_invariant": "【下单规则】",
    "breakout_basis": "【突破依据】",
    "breakout_price": "【突破价】",
    "signal_chain": "【信号链】",
    "trade_metrics": "【盈亏比/方程】",
    "prediction": "【下一根预期】",
    "retry_cheat": "【重试篡改】",
}

# Field-path-based labels for generic schema errors (ordered most-specific first).
_SCHEMA_FIELD_LABELS: tuple[tuple[str, str], ...] = (
    ("gate_trace", "【闸门路径】"),
    ("decision_trace", "【决策路径】"),
    ("bar_by_bar", "【逐棒摘要】"),
    ("diagnosis_summary", "【诊断摘要】"),
    ("order_direction", "【下单方向】"),
    ("always_in", "【AIL状态】"),
    ("terminal.outcome", "【终局结果】"),
    ("terminal", "【终局】"),
    ("next_cycle_prediction", "【下周期预期】"),
    ("next_bar_prediction", "【下一根预期】"),
    ("incremental", "【增量分析】"),
)


def _schema_label_for_path(field_path: str | None) -> str:
    if not field_path:
        return ""
    for token, label in _SCHEMA_FIELD_LABELS:
        if field_path.startswith(token) or token in field_path:
            return label
    return ""


def format_diagnostic_zh(diag: StageDiagnostic) -> str:
    """Format one structured StageDiagnostic into a concise Chinese string."""
    if diag.missing:
        target = diag.field_path or diag.detail
        return f"缺少字段: {target}"

    if diag.kind == "prediction" and (diag.field_path or "").startswith(
        "next_cycle_prediction"
    ):
        label = "【下周期预期】"
    elif diag.kind == "schema":
        label = _schema_label_for_path(diag.field_path)
    else:
        label = _KIND_LABELS.get(diag.kind, "")

    body = diag.detail.strip()
    if diag.kind == "schema" and diag.field_path:
        if not body:
            body = diag.field_path
        elif diag.field_path not in body:
            body = f"{diag.field_path}: {body}"
    elif diag.kind == "no_order_invariant" and diag.field_path and not body:
        body = diag.field_path

    return f"{label}{body}" if label else body


def format_diagnostics_summary(
    diagnostics: Sequence[StageDiagnostic],
    *,
    max_items: int | None = 8,
) -> str:
    """Format a sequence of structured StageDiagnostic items into a Chinese summary."""
    missing_names: list[str] = []
    other_diags: list[StageDiagnostic] = []
    for diag in diagnostics:
        if diag.missing:
            missing_names.append(diag.field_path or diag.detail)
        else:
            other_diags.append(diag)

    lines: list[str] = []
    if missing_names:
        shown_missing = (
            missing_names if max_items is None else missing_names[:max_items]
        )
        lines.append("缺少字段: " + ", ".join(shown_missing))

    shown_other = other_diags if max_items is None else other_diags[:max_items]
    for diag in shown_other:
        lines.append(format_diagnostic_zh(diag))

    if max_items is not None:
        extra = len(other_diags) - max_items
        if extra > 0:
            lines.append(f"…另有 {extra} 条")

    return "；".join(lines) if lines else ""


# ── Isolated legacy prefix fallback (historical disk records ONLY) ───────────

_LEGACY_PREFIX_RULES: tuple[tuple[str, str], ...] = (
    ("gate:", "【闸门】"),
    ("gate_trace", "【闸门路径】"),
    ("coherence:", "【一致性】"),
    ("s1:", "【阶段一】"),
    ("s2:", "【阶段二】"),
    ("trace_semantic:", "【路径语义】"),
    ("trace:", "【决策路径】"),
    ("metrics:", "【盈亏比/方程】"),
    ("limit long:", "【限价做多·K1】"),
    ("limit short:", "【限价做空·K1】"),
    ("breakout_price:", "【突破价】"),
    ("signal_chain:", "【信号链】"),
    ("cheat:", "【重试篡改】"),
    ("next_cycle_prediction", "【下周期预期】"),
    ("next_bar_prediction", "【下一根预期】"),
    ("bar_by_bar", "【逐棒摘要】"),
    ("diagnosis_summary", "【诊断摘要】"),
    ("order_direction", "【下单方向】"),
    ("always_in", "【AIL状态】"),
    ("terminal.outcome", "【终局结果】"),
    ("terminal", "【终局】"),
    ("placing an order", "【下单规则】"),
    ("incremental", "【增量分析】"),
    ("provider:quota_exhausted", "【API 额度】"),
)


def _label_legacy_token(raw: str) -> str:
    text = str(raw).strip()
    for prefix, label in _LEGACY_PREFIX_RULES:
        if text.startswith(prefix) or prefix in text:
            body = text.split(":", 1)[-1].strip() if ":" in text else text
            return f"{label}{body}"
    return text


def _format_legacy_exception_diagnostics(
    exc_info: Mapping[str, Any],
    *,
    max_items: int | None = None,
) -> str:
    """Legacy fallback decoder for historical disk records lacking ``diagnostics``."""
    raw_missing = exc_info.get("missing_fields")
    raw_invalid = exc_info.get("invalid_fields")
    missing_fields = (
        [str(x) for x in raw_missing if x is not None]
        if isinstance(raw_missing, (list, tuple))
        else []
    )
    invalid_fields = (
        [str(x) for x in raw_invalid if x is not None]
        if isinstance(raw_invalid, (list, tuple))
        else []
    )

    lines: list[str] = []
    if missing_fields:
        shown_missing = (
            missing_fields if max_items is None else missing_fields[:max_items]
        )
        lines.append("缺少字段: " + ", ".join(shown_missing))

    shown_invalid = (
        invalid_fields if max_items is None else invalid_fields[:max_items]
    )
    for raw in shown_invalid:
        lines.append(_label_legacy_token(raw))

    if max_items is not None:
        extra = len(invalid_fields) - max_items
        if extra > 0:
            lines.append(f"…另有 {extra} 条")

    return "；".join(lines) if lines else ""


def format_exception_diagnostics(
    exc_info: Mapping[str, Any],
    *,
    max_items: int | None = None,
) -> str:
    """Format a persisted record exception mapping into a concise Chinese summary.

    Reads structured ``diagnostics`` when present and falls back transparently to
    the isolated legacy prefix decoder for historical failure records on disk.
    """
    if not isinstance(exc_info, Mapping):
        return ""

    raw_diags = exc_info.get("diagnostics")
    if isinstance(raw_diags, (list, tuple)) and raw_diags:
        parsed: list[StageDiagnostic] = []
        for item in raw_diags:
            if isinstance(item, StageDiagnostic):
                parsed.append(item)
            elif isinstance(item, Mapping):
                parsed.append(StageDiagnostic.from_dict(item))
        if parsed:
            return format_diagnostics_summary(parsed, max_items=max_items)

    return _format_legacy_exception_diagnostics(exc_info, max_items=max_items)


# ── User-facing message enrichment & record serialization ────────────────────


def enrich_rejected_message(
    *,
    stage: StageName,
    category: FailureCategory,
    base_message: str,
    diagnostics: Sequence[StageDiagnostic],
    raw_text: str,
    reply: Any = None,
    parse_position: str | None = None,
) -> str:
    """Produce an actionable Chinese user summary for a rejected stage attempt."""
    if category == "e" or is_provider_quota_exhausted(raw_text):
        return base_message or PROVIDER_QUOTA_USER_MESSAGE

    # Only append structured field/rule detail when diagnostics carry field/rule items
    # (syntax/plain_text errors already state their message in base_message).
    detail_diags = [
        d for d in diagnostics if d.kind not in ("syntax", "plain_text", "provider_quota")
    ]
    detail = format_diagnostics_summary(detail_diags, max_items=8) if detail_diags else ""

    content = (getattr(reply, "content", None) if reply is not None else raw_text) or ""
    content_stripped = str(content).strip()

    if category == "a":
        from pa_agent.ai.adjudicator._syntax import detect_json_truncation_hint

        trunc = detect_json_truncation_hint(
            content_stripped or raw_text,
            category=category,
            parse_position=parse_position,
        )
        if trunc:
            usage = getattr(reply, "usage", None) if reply is not None else None
            completion = getattr(usage, "completion_tokens", 0) if usage else 0
            reasoning_len = len(
                (getattr(reply, "reasoning_content", None) if reply is not None else "") or ""
            )
            msg = (
                f"{base_message}。{trunc} "
                f"completion_tokens≈{completion}，思考区约 {reasoning_len} 字。"
            )
            return f"{msg}。{detail}" if detail else msg

    if category != "d" or (raw_text or "").strip():
        return f"{base_message}。{detail}" if detail else base_message

    if content_stripped:
        return f"{base_message}。{detail}" if detail else base_message

    reasoning = (
        getattr(reply, "reasoning_content", None) if reply is not None else None
    ) or ""
    usage = getattr(reply, "usage", None) if reply is not None else None
    completion = getattr(usage, "completion_tokens", 0) if usage else 0

    if reasoning and "{" not in reasoning:
        if stage == "stage2":
            return (
                f"{base_message}：扩展思考已输出约 {len(reasoning)} 字，但正文 content 为空，"
                f"且思考中未见 JSON（completion_tokens≈{completion}）。"
                " 常见原因是思考在输出阶段二 JSON 前被截断或网关提前结束流。"
                " 请缩短 prompt、检查 Packy 分组限额，或调整模型/Reasoning Effort 后重新分析。"
            )
        return (
            f"{base_message}：扩展思考已输出约 {len(reasoning)} 字，但正文 content 为空，"
            f"且思考中未见 JSON（completion_tokens≈{completion}）。"
            " 常见原因是思考占满输出额度后被截断。"
            " 请缩短 prompt、检查网关输出上限，或调整 Reasoning Effort 后重新分析。"
        )
    if reasoning:
        stage_label = "阶段一" if stage == "stage1" else "阶段二"
        return (
            f"{base_message}：正文 content 为空；请把{stage_label} JSON 写在 content 正文，"
            "不要只写在思考区。"
        )

    return f"{base_message}。{detail}" if detail else base_message


def build_record_exception(rejected: StageRejected) -> dict[str, Any]:
    """Serialize StageRejected into persisted AnalysisRecord.exception format."""
    missing_fields: list[str] = []
    invalid_fields: list[str] = []
    allowed_values: dict[str, list[Any]] = {}

    for diag in rejected.diagnostics:
        if diag.missing:
            missing_fields.append(diag.to_legacy_field_token())
        elif diag.kind not in ("syntax", "plain_text"):
            invalid_fields.append(diag.to_legacy_field_token())
        if diag.allowed_values and diag.field_path:
            allowed_values[diag.field_path] = list(diag.allowed_values)

    return {
        "type": "quota_exhausted" if rejected.category == "e" else "validation_error",
        "stage": rejected.stage,
        "category": rejected.category,
        "message": rejected.user_message,
        "parse_position": rejected.parse_position,
        "missing_fields": missing_fields,
        "invalid_fields": invalid_fields,
        "allowed_values": allowed_values,
        "attempts": rejected.attempts,
        "validation_attempts": rejected.attempts,
        "cheat_detected": rejected.cheat_detected,
        "raw_text": rejected.raw_text,
        "diagnostics": [d.to_dict() for d in rejected.diagnostics],
    }
