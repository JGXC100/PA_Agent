"""Continuation retry loop, structured feedback builder, and Retry Cheat enforcement."""
from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from pa_agent.ai.adjudicator._diagnostics import (
    enrich_rejected_message,
    format_diagnostics_summary,
)
from pa_agent.ai.adjudicator._syntax import coalesce_reply_text
from pa_agent.ai.adjudicator._types import (
    AttemptResult,
    FailureCategory,
    FormatAssistantTurn,
    HintKey,
    ModelReply,
    RetrySession,
    Stage1Request,
    Stage2Request,
    StageAccepted,
    StageDiagnostic,
    StageName,
    StageOutcome,
    StageRejected,
)

logger = logging.getLogger(__name__)

EMPTY_ASSISTANT_TURN_PLACEHOLDER = "(本轮未输出正文，程序已请求重试)"

_IMMUTABLE_STAGE1_FIELDS: tuple[str, ...] = ("direction", "cycle_position")
_IMMUTABLE_STAGE2_DIAG_SUMMARY: tuple[str, ...] = ("cycle_position",)

_CATEGORY_ZH: dict[FailureCategory, str] = {
    "a": "JSON 语法错误",
    "b": "缺少必填字段",
    "c": "字段值/一致性不符合规则",
    "d": "未输出 JSON（正文为空或纯文字）",
    "e": "API 额度/余额不足",
}

_FORBIDDEN_STAGE1: tuple[str, ...] = (
    "direction / cycle_position / gate_result（除非反馈明确要求修改且你有 K 线依据；"
    "增量更新时若新 K 线改变结构，可在 incremental_delta.changed_fields 中列出 direction/"
    "cycle_position，并用 node_overrides §2.3 说明依据）",
    "bar_by_bar_summary[].bar_type（必须服从程序几何表）",
    "程序锁定节点 §1.1",
)

_FORBIDDEN_STAGE2: tuple[str, ...] = (
    "diagnosis_summary.cycle_position / direction（除非反馈明确要求）",
    "为通过校验把 order_type 从「不下单」改成下单（或反之）",
    "交易者方程 10.3 的数值结论（须基于真实 entry/stop/target 重算）",
)

# Targeted Chinese retry hints indexed directly by StageDiagnostic.hint_key
# (zero substring or prefix scanning).
_HINT_BLOCKS: dict[HintKey, tuple[str, str]] = {
    "stage1_gate_trace_answer": (
        "**gate_trace answer 枚举提示：**",
        "- §2.2：`answer` 只能用 **是/否/中性/等待/不适用**；"
        "「同向/冲突/背景中性」写在 `branch`（如 aligned / conflict / neutral_background），"
        "**禁止**把「冲突」写在 answer。",
    ),
    "stage1_node_overrides_answer": (
        "**node_overrides answer 枚举提示：**",
        "- `answer` 只能用 **是/否/中性/等待/不适用**（与 gate_trace 相同）；"
        "**禁止**写「多头/空头/bullish/bearish」等方向词。"
        "方向信息写在 `branch`（如 bullish / bearish / neutral）。",
    ),
    "stage1_bar_role": (
        "**bar_by_bar_summary.role 枚举提示：**",
        "- `role` 只能用 **structure / signal / entry / confirmation / noise / trap / climax / test**；"
        "**禁止**写 support/resistance/continuation 或 detected_patterns 中的形态名。",
    ),
    "stage1_bar_trapped_side": (
        "**bar_by_bar_summary.trapped_side 枚举提示：**",
        "- `trapped_side` 只能用 **bulls / bears / both / none / unknown**；"
        "**禁止** null/空值；无明确被套方向时写 **none**。",
    ),
    "stage1_bar_context_effect": (
        "**bar_by_bar_summary.context_effect 枚举提示：**",
        "- `context_effect` 只能用 **strengthens_bull / weakens_bull / "
        "strengthens_bear / weakens_bear / neutral / transition**；"
        "**禁止** strengthens_bash 等拼写错误。",
    ),
    "decision_reasoning_length": (
        "**decision.reasoning 字数提示：**",
        "- `decision.reasoning` **≤280 字**（中文）；只写结论 + 1–2 个关键依据，"
        "细节放在 decision_trace §10.3 或 key_factors。",
    ),
    "decision_trace_answer": (
        "**decision_trace answer 枚举提示：**",
        "- `answer` 只能用 **是/否/中性/等待/不适用**；"
        "「部分一致」写 **中性**，「尚需下一根K线确认」写 **等待**；"
        "**禁止**写「是部分」「部分」「待确认」等。",
    ),
}


def extract_reply_fields(
    reply: str | ModelReply,
) -> tuple[str, str, str, ModelReply | None]:
    """Return ``(coalesced_raw_text, content, reasoning_content, reply_obj)``."""
    if isinstance(reply, str):
        return reply, reply, "", None
    content = str(getattr(reply, "content", None) or "")
    reasoning = str(getattr(reply, "reasoning_content", None) or "")
    return coalesce_reply_text(content, reasoning), content, reasoning, reply


def _int_setting(settings: Any, name: str, default: int) -> int:
    raw = getattr(settings, name, default)
    if raw is None:
        return default
    return max(0, int(raw))


def _retry_budget_for_attempt(attempt_result: AttemptResult, settings: Any) -> int:
    """Compute retry budget purely from stage, category, diagnostic retryability, and settings."""
    if not getattr(settings, "retry_enabled", True):
        return 0
    if attempt_result.stage == "stage2" and not getattr(settings, "retry_stage2", True):
        return 0

    category = attempt_result.category or "c"
    if category == "e":
        return 0

    retry_max = _int_setting(settings, "retry_max", 3)
    if retry_max <= 0:
        return 0

    diagnostics = attempt_result.diagnostics
    if not diagnostics:
        return retry_max if category in ("a", "b", "d") else 0

    # Non-schema "never" diagnostics (quota, trade_metrics, §14, order_direction,
    # retry_cheat) hard-veto retries immediately even when paired with retryable
    # diagnostics. Schema "never" diagnostics do not trigger retries on their own,
    # yet do not veto retries when paired with format/semantic diagnostics.
    if any(d.retryability == "never" and d.kind != "schema" for d in diagnostics):
        return 0
    has_semantic = any(d.retryability == "semantic" for d in diagnostics)
    has_format = any(d.retryability == "format" for d in diagnostics)
    if not has_semantic and not has_format:
        return 0
    if has_semantic:
        retry_max_semantic = _int_setting(settings, "retry_max_semantic", 1)
        return min(retry_max, retry_max_semantic)
    return retry_max


def _geometry_excerpt(frame: Any, limit: int = 8) -> str:
    try:
        from pa_agent.ai.kline_features import compute_kline_geometry_features

        feats = compute_kline_geometry_features(frame, limit=limit)
        lines = ["程序 K 线几何表（bar_type 权威来源，bar_by_bar_summary 必须一致）："]
        for feat in feats:
            lines.append(f"  K{feat.seq}: {feat.bar_type}")
        return "\n".join(lines)
    except Exception:  # noqa: BLE001
        return ""


def _format_invalid_bullet(diag: StageDiagnostic) -> str:
    if diag.field_path and diag.detail and diag.field_path not in diag.detail:
        text = f"{diag.field_path}: {diag.detail}"
    else:
        text = diag.detail or diag.field_path or diag.kind
    if diag.allowed_values:
        allowed_str = ", ".join(str(v) for v in diag.allowed_values)
        text = f"{text}（允许值：{allowed_str}）"
    return text


def _build_retry_feedback(
    attempt_result: AttemptResult,
    *,
    attempt: int,
    max_attempts: int,
    request: Stage1Request | Stage2Request,
    previous_raw: str,
) -> str:
    """Compose structured Chinese retry feedback directly from StageDiagnostic items."""
    stage = attempt_result.stage
    category = attempt_result.category or "c"
    cat_zh = _CATEGORY_ZH.get(category, category)

    missing_diags = [d for d in attempt_result.diagnostics if d.missing]
    invalid_diags = [
        d
        for d in attempt_result.diagnostics
        if not d.missing and d.kind not in ("syntax", "plain_text", "provider_quota")
    ]
    detail_diags = [*missing_diags, *invalid_diags]
    summary = format_diagnostics_summary(detail_diags, max_items=6) if detail_diags else ""

    lines = [
        f"## 校验未通过（第 {attempt}/{max_attempts} 次重试）",
        "",
        f"阶段：**{stage}**",
        f"失败类型：**{cat_zh}** (category={category})",
        f"说明：{attempt_result.base_message}",
    ]
    if attempt_result.parse_position:
        lines.append(f"JSON 解析位置：{attempt_result.parse_position}")

    lines.append("")
    lines.append("**必须修正（仅修下列项；其余字段保持与上一轮一致）：**")
    shown_missing = missing_diags[:6]
    for i, diag in enumerate(shown_missing, 1):
        lines.append(f"{i}. [缺少] {diag.field_path or diag.detail}")
    for i, diag in enumerate(invalid_diags[:6], start=len(shown_missing) + 1):
        lines.append(f"{i}. [无效] {_format_invalid_bullet(diag)}")
    if summary:
        lines.append(f"摘要：{summary}")

    lines.append("")
    lines.append("**禁止为通过校验而修改：**")
    forbidden = _FORBIDDEN_STAGE1 if stage == "stage1" else _FORBIDDEN_STAGE2
    for item in forbidden:
        lines.append(f"- {item}")

    if stage == "stage1" and request.kline_frame is not None:
        geo = _geometry_excerpt(request.kline_frame)
        if geo:
            lines.append("")
            lines.append(geo)

    seen_hints: set[str] = set()
    for diag in attempt_result.diagnostics:
        key = diag.hint_key
        if not key or key in seen_hints:
            continue
        block = _HINT_BLOCKS.get(key)
        if block is None:
            continue
        seen_hints.add(key)
        lines.append("")
        lines.append(block[0])
        lines.append(block[1])

    if category == "a":
        lines.append("")
        lines.append("**JSON 语法提示：**")
        lines.append(
            "- `content` 必须是**裸 JSON 对象**（以 `{` 开头、以 `}` 结尾），"
            "**禁止** ` ```json ` 代码围栏或前后缀说明文字。"
        )
        if "```" in (previous_raw or "").strip():
            lines.append(
                "- 上一轮使用了 markdown 围栏或非 JSON 前缀；请删掉围栏与说明，"
                "只输出可 `json.loads` 的完整 JSON。"
            )

    lines.append("")
    lines.append(
        "请根据以上说明，在 assistant 正文 `content` 输出**完整**阶段"
        f"{'一' if stage == 'stage1' else '二'}裸 JSON（不要 markdown 围栏）。"
        "交易结论须与 K 线分析一致，不得仅为修字段而反转方向。"
    )

    if category == "d":
        if not (previous_raw or "").strip():
            lines.append(
                "⚠️ 上一轮正文 content 为空：请把 JSON 写在 content，不要只写在思考区。"
            )
        if stage == "stage2":
            lines.append(
                "⚠️ 禁止输出英文说明、Markdown 表格/摘要、「修改完成」「已写入文件」等对话文字；"
                "禁止 ` ```json ` 围栏。content 必须整段为可 `json.loads` 的阶段二裸 JSON。"
            )

    return "\n".join(lines)


# ── Retry Cheat detection (zero prefix scanning) ─────────────────────────────


def _extract_exempt_targets(diagnostics: Sequence[StageDiagnostic]) -> set[str]:
    """Read immutable-field exemptions directly from StageDiagnostic.feedback_target."""
    return {d.feedback_target for d in diagnostics if d.feedback_target}


def _changed_fields_justify(after_raw: Mapping[str, Any] | None, field: str) -> bool:
    if not isinstance(after_raw, Mapping):
        return False
    delta = after_raw.get("incremental_delta")
    if not isinstance(delta, Mapping):
        return False
    changed = delta.get("changed_fields")
    return isinstance(changed, list) and field in changed


def _direction_change_justified(after_raw: Mapping[str, Any] | None) -> bool:
    """Incremental §2.3 override or explicit incremental_delta may change direction."""
    if not isinstance(after_raw, Mapping):
        return False
    if _changed_fields_justify(after_raw, "direction"):
        return True
    direction = str(after_raw.get("direction") or "").strip().lower()
    if direction not in ("bullish", "bearish", "neutral"):
        return False
    overrides = after_raw.get("node_overrides")
    if not isinstance(overrides, list):
        return False
    for ov in overrides:
        if not isinstance(ov, Mapping):
            continue
        node_id = str(ov.get("node_id", "")).replace("§", "").strip()
        if node_id != "2.3":
            continue
        branch = str(ov.get("branch") or "").strip().lower()
        if branch and branch == direction:
            return True
        if (
            direction in ("bullish", "bearish")
            and str(ov.get("answer", "")).strip() == "是"
            and branch in ("", direction)
        ):
            return True
    return False


def _detect_retry_cheat(
    stage: StageName,
    before: Mapping[str, Any] | None,
    after: Mapping[str, Any],
    *,
    before_raw: Mapping[str, Any] | None,
    after_raw: Mapping[str, Any] | None,
    exempt_targets: set[str],
) -> tuple[StageDiagnostic, ...]:
    """Detect unauthorized mutations of immutable thesis fields across retry attempts."""
    if not before or not isinstance(after, Mapping):
        return ()

    violations: list[StageDiagnostic] = []
    raw_after: Mapping[str, Any] = after_raw if isinstance(after_raw, Mapping) else after

    if stage == "stage1":
        for key in _IMMUTABLE_STAGE1_FIELDS:
            if key in exempt_targets:
                continue
            if key == "direction" and _direction_change_justified(raw_after):
                continue
            if key == "cycle_position" and _changed_fields_justify(raw_after, "cycle_position"):
                continue
            b_val = before.get(key)
            a_val = after.get(key)
            if b_val is not None and a_val is not None and str(b_val) != str(a_val):
                violations.append(
                    StageDiagnostic(
                        kind="retry_cheat",
                        detail=f"{key}: {b_val!r} → {a_val!r}",
                        retryability="never",
                        field_path=key,
                    )
                )

        if "gate_result" not in exempt_targets:
            raw_before: Mapping[str, Any] = (
                before_raw if isinstance(before_raw, Mapping) else before
            )
            br = str(raw_before.get("gate_result") or "").strip().lower()
            ar = str(raw_after.get("gate_result") or "").strip().lower()
            norm_b = str(before.get("gate_result") or "").strip().lower()
            norm_a = str(after.get("gate_result") or "").strip().lower()
            # Normalizer may repair wait/unknown -> proceed; skip when effective values agree.
            if not (norm_b and norm_a and norm_b == norm_a):
                if br == "proceed" and ar in ("wait", "unknown"):
                    violations.append(
                        StageDiagnostic(
                            kind="retry_cheat",
                            detail=f"gate_result: {br!r} → {ar!r}",
                            retryability="never",
                            field_path="gate_result",
                        )
                    )

    elif stage == "stage2":
        bsum = before.get("diagnosis_summary")
        asum = after.get("diagnosis_summary")
        bsum_map = bsum if isinstance(bsum, Mapping) else {}
        asum_map = asum if isinstance(asum, Mapping) else {}
        for key in _IMMUTABLE_STAGE2_DIAG_SUMMARY:
            path = f"diagnosis_summary.{key}"
            if (
                path in exempt_targets
                or key in exempt_targets
                or "diagnosis_summary" in exempt_targets
            ):
                continue
            b_val = bsum_map.get(key)
            a_val = asum_map.get(key)
            if b_val is not None and a_val is not None and str(b_val) != str(a_val):
                violations.append(
                    StageDiagnostic(
                        kind="retry_cheat",
                        detail=f"{path}: {b_val!r} → {a_val!r}",
                        retryability="never",
                        field_path=path,
                    )
                )

    return tuple(violations)


def _append_accepted_assistant_turn(
    messages: list[dict[str, Any]],
    *,
    content: str,
    reasoning: str,
    format_assistant_turn: FormatAssistantTurn,
) -> list[dict[str, Any]]:
    """Append the winning assistant turn idempotently without mutating *messages*."""
    if not content.strip():
        return list(messages)
    if messages and messages[-1].get("role") == "assistant":
        if str(messages[-1].get("content") or "").strip() == content.strip():
            return list(messages)
    assistant_msg = dict(format_assistant_turn(content, reasoning))
    return [*messages, assistant_msg]


def outcome_from_attempt(
    attempt_result: AttemptResult,
    *,
    reply: ModelReply | None,
    messages: list[dict[str, Any]],
    attempts: int,
) -> StageOutcome:
    """Convert an internal AttemptResult into the public StageOutcome tagged union."""
    if attempt_result.ok and attempt_result.payload is not None:
        return StageAccepted(
            stage=attempt_result.stage,
            payload=attempt_result.payload,
            messages=messages,
            reply=reply,
            attempts=attempts,
            repairs=attempt_result.repairs,
        )

    category = attempt_result.category or "c"
    user_message = enrich_rejected_message(
        stage=attempt_result.stage,
        category=category,
        base_message=attempt_result.base_message,
        diagnostics=attempt_result.diagnostics,
        raw_text=attempt_result.raw_text,
        reply=reply,
        parse_position=attempt_result.parse_position,
    )
    return StageRejected(
        stage=attempt_result.stage,
        category=category,
        diagnostics=attempt_result.diagnostics,
        user_message=user_message,
        raw_text=attempt_result.raw_text,
        messages=messages,
        reply=reply,
        attempts=attempts,
        parse_position=attempt_result.parse_position,
        cheat_detected=attempt_result.cheat_detected,
    )


def adjudicate_with_retry(
    *,
    initial_reply: str | ModelReply,
    request: Stage1Request | Stage2Request,
    retry: RetrySession,
    settings: Any,
    run_attempt: Callable[[str], AttemptResult],
    format_assistant_turn: FormatAssistantTurn,
) -> StageOutcome:
    """Execute continuation retry loop with Retry Cheat enforcement."""
    current_messages: list[dict[str, Any]] = [dict(m) for m in retry.messages]
    current_reply: str | ModelReply = initial_reply
    attempt = 0

    previous_payload: dict[str, Any] | None = None
    previous_raw_obj: dict[str, Any] | None = None
    previous_exempt_targets: set[str] = set()

    while True:
        raw_text, reply_content, reasoning, reply_obj = extract_reply_fields(current_reply)
        attempt_result = run_attempt(raw_text)

        if attempt_result.ok and attempt_result.payload is not None:
            if attempt > 0 and previous_payload is not None:
                cheat_diags = _detect_retry_cheat(
                    attempt_result.stage,
                    previous_payload,
                    attempt_result.payload,
                    before_raw=previous_raw_obj,
                    after_raw=attempt_result.parsed_raw,
                    exempt_targets=previous_exempt_targets,
                )
                if cheat_diags:
                    summary = "; ".join(d.detail for d in cheat_diags)
                    logger.warning(
                        "%s retry cheat detected after attempt %d: %s",
                        attempt_result.stage,
                        attempt,
                        summary,
                    )
                    cheat_attempt = AttemptResult(
                        ok=False,
                        stage=attempt_result.stage,
                        raw_text=attempt_result.raw_text,
                        payload=attempt_result.payload,
                        parsed_raw=attempt_result.parsed_raw,
                        category="c",
                        diagnostics=cheat_diags,
                        repairs=attempt_result.repairs,
                        base_message=f"重试后篡改了不可变字段: {summary}",
                        cheat_detected=True,
                    )
                    return outcome_from_attempt(
                        cheat_attempt,
                        reply=reply_obj,
                        messages=current_messages,
                        attempts=attempt + 1,
                    )

            accepted_content = reply_content if reply_content.strip() else raw_text
            final_messages = _append_accepted_assistant_turn(
                current_messages,
                content=accepted_content,
                reasoning=reasoning,
                format_assistant_turn=format_assistant_turn,
            )
            return outcome_from_attempt(
                attempt_result,
                reply=reply_obj,
                messages=final_messages,
                attempts=attempt + 1,
            )

        budget = _retry_budget_for_attempt(attempt_result, settings)
        if attempt >= budget:
            return outcome_from_attempt(
                attempt_result,
                reply=reply_obj,
                messages=current_messages,
                attempts=attempt + 1,
            )

        attempt += 1
        logger.info(
            "%s adjudication failed (category=%s), retry %d/%d",
            attempt_result.stage,
            attempt_result.category,
            attempt,
            budget,
        )

        # Retain the most recent parsed payload as Retry Cheat baseline so an
        # intervening syntax failure cannot erase thesis-immutability enforcement.
        if attempt_result.payload is not None:
            previous_payload = attempt_result.payload
            previous_raw_obj = attempt_result.parsed_raw
            previous_exempt_targets = _extract_exempt_targets(attempt_result.diagnostics)
        else:
            previous_exempt_targets |= _extract_exempt_targets(attempt_result.diagnostics)

        turn_content = raw_text if raw_text.strip() else EMPTY_ASSISTANT_TURN_PLACEHOLDER
        assistant_msg = dict(format_assistant_turn(turn_content, reasoning))
        if not str(assistant_msg.get("content") or "").strip():
            assistant_msg["role"] = assistant_msg.get("role") or "assistant"
            assistant_msg["content"] = EMPTY_ASSISTANT_TURN_PLACEHOLDER

        feedback = _build_retry_feedback(
            attempt_result,
            attempt=attempt,
            max_attempts=budget,
            request=request,
            previous_raw=raw_text,
        )
        current_messages = [
            *current_messages,
            assistant_msg,
            {"role": "user", "content": feedback},
        ]
        # Any exception raised by call_model (cancellation, timeout, 429) propagates
        # immediately untouched — no swallowing, no backoff, no extra attempts.
        current_reply = retry.call_model(current_messages)
