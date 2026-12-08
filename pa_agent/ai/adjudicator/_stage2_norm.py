"""Pure Phase-2 Stage 2 (Trading Decision) normalization and display completion.

All structural unwrapping, enum alias mapping, coercions, node-engine execution,
decision-trace normalization, node 2.3 direction-override auto-injection,
prediction synthesis/stripping, and continuity guarding are isolated here on a
fresh deep copy. Caller inputs are never mutated.
"""
from __future__ import annotations

import copy
import logging
from collections.abc import Mapping
from typing import Any

from pa_agent.ai.adjudicator._aliases import (
    BAR_DIRECTION_ALIASES,
    BAR_TYPES,
    DECISION_REASONING_MAX_LEN,
    DIRECTIONS,
    ENTRY_BAR_FRESHNESS_ALIASES,
    ENTRY_BAR_FRESHNESSES,
    ENTRY_BAR_STRENGTH_ALIASES,
    ENTRY_BAR_STRENGTHS,
    ORDER_DIRECTIONS,
    ORDER_TYPE_ALIASES,
    RANGE_CYCLES,
    SECTION_14_DENIAL_PHRASES,
    TERMINAL_OUTCOME_ALIASES,
    TERMINAL_OUTCOMES,
    TRADE_ORDER_TYPES,
    VALID_FEATURES_USED,
    normalize_closed_enum,
    normalize_order_direction,
    normalize_order_type,
    normalize_signal_bar_quality,
)
from pa_agent.ai.adjudicator._trace_common import (
    canonical_tree_questions,
    max_bar_seq_from_frame,
    normalize_trace_list,
    parse_k_seq,
)
from pa_agent.ai.adjudicator._types import NormalizeResult, Stage2Request
from pa_agent.ai.cycle_enums import CYCLE_ORDER
from pa_agent.util.price_tick import (
    normalize_breakout_basis_extreme,
    normalize_breakout_entry_price,
)
from pa_agent.util.trade_metrics import (
    adjust_decision_stop_for_tp1_rr_cap,
    validate_order_trade_metrics,
)

logger = logging.getLogger(__name__)

_NO_ORDER_PRICE_FIELDS: tuple[str, ...] = (
    "order_direction",
    "entry_price",
    "take_profit_price",
    "take_profit_price_2",
    "stop_loss_price",
    "entry_basis_bar",
    "entry_basis_extreme",
    "entry_rule",
)

_DECISION_SUBFIELD_KEYS: frozenset[str] = frozenset(
    {
        "order_direction",
        "order_type",
        "entry_price",
        "entry_basis_bar",
        "entry_basis_extreme",
        "entry_rule",
        "take_profit_price",
        "take_profit_price_2",
        "stop_loss_price",
        "reasoning",
        "diagnosis_confidence",
        "diagnosis_confidence_reasoning",
        "trade_confidence",
        "trade_confidence_reasoning",
        "estimated_win_rate",
        "estimated_win_rate_reasoning",
        "key_factors",
        "watch_points",
        "risk_assessment",
        "invalidation_condition",
    }
)

_DECISION_FIELDS_FROM_DIAG_SUMMARY: tuple[str, ...] = (
    "estimated_win_rate_reasoning",
    "estimated_win_rate",
    "trade_confidence_reasoning",
    "diagnosis_confidence_reasoning",
    "diagnosis_confidence",
    "trade_confidence",
)

_NEXT_BAR_ALLOWED_KEYS: frozenset[str] = frozenset(
    {"direction", "probabilities", "reasoning", "unpredictable", "features_used"}
)
_BAR_PROB_KEYS: tuple[str, ...] = ("bullish", "bearish", "neutral")
_CYCLE_PROB_KEYS: frozenset[str] = frozenset(CYCLE_ORDER)


def _stage1_bar_analysis_bar_type(stage1: Mapping[str, Any] | None) -> str | None:
    if not isinstance(stage1, Mapping):
        return None
    bar_analysis = stage1.get("bar_analysis")
    if not isinstance(bar_analysis, Mapping):
        return None
    return normalize_closed_enum(bar_analysis.get("bar_type"), BAR_TYPES)


def _normalize_entry_bar_freshness(entry_bar: dict[str, Any]) -> bool:
    raw = entry_bar.get("freshness")
    mapped = normalize_closed_enum(
        raw,
        ENTRY_BAR_FRESHNESSES,
        aliases=ENTRY_BAR_FRESHNESS_ALIASES,
    )
    if mapped and mapped != raw:
        entry_bar["freshness"] = mapped
        return True
    return False


def _normalize_order_type_aliases(decision: dict[str, Any]) -> bool:
    raw = decision.get("order_type")
    mapped = normalize_order_type(raw)
    if mapped and mapped != raw:
        decision["order_type"] = mapped
        logger.debug("order_type %r -> %r", raw, mapped)
        return True
    return False


def _normalize_second_entry(second_entry: dict[str, Any]) -> bool:
    raw_type = second_entry.get("type")
    if raw_type is not None and not (
        isinstance(raw_type, str) and not str(raw_type).strip()
    ):
        return False
    second_entry["type"] = "none"
    return True


def _normalize_stage2_bar_analysis_enums(
    out: dict[str, Any],
    *,
    stage1: Mapping[str, Any] | None = None,
) -> bool:
    changed = False
    bar_analysis = out.get("bar_analysis")
    if not isinstance(bar_analysis, dict):
        return False

    stage1_bt = _stage1_bar_analysis_bar_type(stage1)
    raw_bt = bar_analysis.get("bar_type")
    norm_bt = stage1_bt or normalize_closed_enum(raw_bt, BAR_TYPES)
    if norm_bt and norm_bt != raw_bt:
        bar_analysis["bar_type"] = norm_bt
        changed = True

    entry_bar = bar_analysis.get("entry_bar")
    if isinstance(entry_bar, dict):
        if _normalize_entry_bar_freshness(entry_bar):
            changed = True
        raw_strength = entry_bar.get("strength")
        norm_strength = normalize_closed_enum(
            raw_strength,
            ENTRY_BAR_STRENGTHS,
            aliases=ENTRY_BAR_STRENGTH_ALIASES,
        )
        if norm_strength and norm_strength != raw_strength:
            entry_bar["strength"] = norm_strength
            changed = True

    signal_bar = bar_analysis.get("signal_bar")
    if isinstance(signal_bar, dict):
        raw_q = signal_bar.get("quality")
        norm_q = normalize_signal_bar_quality(raw_q)
        if norm_q and norm_q != raw_q:
            signal_bar["quality"] = norm_q
            changed = True
        raw_pat = str(signal_bar.get("pattern", "") or "").strip().lower()
        if raw_pat in ("no_signal", "no-signal", "nosignal", "not_triggered"):
            signal_bar["pattern"] = "none"
            changed = True
        if not str(signal_bar.get("reason") or "").strip():
            signal_bar["reason"] = "无独立信号棒（quality=invalid 或计划型观望）"
            changed = True

    second_entry = bar_analysis.get("second_entry")
    if isinstance(second_entry, dict) and _normalize_second_entry(second_entry):
        changed = True

    return changed


def _normalize_always_in_value(
    raw: object,
    *,
    diagnosis_direction: str | None = None,
) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    key = text.lower().replace(" ", "")
    if key in ("long", "short", "neutral"):
        return key
    if "失效" in text or "invalid" in key or key in ("none", "n/a", "na"):
        return "neutral"
    if "ais" in key or "空头" in text:
        return "short"
    if "ail" in key or "多头" in text:
        return "long"
    if "bear" in key:
        return "short"
    if "bull" in key:
        return "long"
    if "中性" in text or key == "neutral":
        return "neutral"
    if diagnosis_direction == "bearish":
        return "short"
    if diagnosis_direction == "bullish":
        return "long"
    return None


def _normalize_terminal_outcome_value(
    raw: object,
    *,
    order_type: str | None = None,
) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    key = text.lower().replace(" ", "_")
    mapped = TERMINAL_OUTCOME_ALIASES.get(key)
    if mapped:
        if order_type == "不下单" and mapped == "trade":
            return "wait"
        return mapped
    if key in TERMINAL_OUTCOMES:
        return key
    return None


def _normalize_stage2_enum_aliases(out: dict[str, Any]) -> bool:
    changed = False
    diag = out.get("diagnosis_summary")
    diag_direction = (
        str(diag.get("direction", "")).strip() if isinstance(diag, dict) else ""
    ) or None

    decision = out.get("decision")
    order_type = (
        str(decision.get("order_type", "")).strip() if isinstance(decision, dict) else None
    ) or None
    if isinstance(decision, dict):
        raw_dir = decision.get("order_direction")
        mapped_dir = normalize_order_direction(raw_dir)
        if mapped_dir and mapped_dir != raw_dir:
            decision["order_direction"] = mapped_dir
            logger.debug("order_direction %r -> %r", raw_dir, mapped_dir)
            changed = True

    bar_analysis = out.get("bar_analysis")
    if isinstance(bar_analysis, dict):
        raw_ai = bar_analysis.get("always_in")
        mapped_ai = _normalize_always_in_value(
            raw_ai, diagnosis_direction=diag_direction
        )
        if mapped_ai and mapped_ai != raw_ai:
            bar_analysis["always_in"] = mapped_ai
            logger.debug("always_in %r -> %r", raw_ai, mapped_ai)
            changed = True

        entry_bar = bar_analysis.get("entry_bar")
        if isinstance(entry_bar, dict):
            if _normalize_entry_bar_freshness(entry_bar):
                changed = True
            raw_strength = entry_bar.get("strength")
            norm_strength = normalize_closed_enum(
                raw_strength,
                ENTRY_BAR_STRENGTHS,
                aliases=ENTRY_BAR_STRENGTH_ALIASES,
            )
            if norm_strength and norm_strength != raw_strength:
                entry_bar["strength"] = norm_strength
                changed = True

    terminal = out.get("terminal")
    if isinstance(terminal, dict):
        raw_outcome = terminal.get("outcome")
        mapped_outcome = _normalize_terminal_outcome_value(
            raw_outcome, order_type=order_type
        )
        if mapped_outcome and mapped_outcome != raw_outcome:
            terminal["outcome"] = mapped_outcome
            logger.debug("terminal.outcome %r -> %r", raw_outcome, mapped_outcome)
            changed = True

    return changed


def _order_type_from_decision_scalar(value: str) -> str | None:
    token = str(value or "").strip().lower()
    if not token:
        return None
    if token in ORDER_TYPE_ALIASES:
        return ORDER_TYPE_ALIASES[token]
    normalized = token.replace(" ", "_").replace("-", "_")
    if normalized in ORDER_TYPE_ALIASES:
        return ORDER_TYPE_ALIASES[normalized]
    outcome = TERMINAL_OUTCOME_ALIASES.get(token) or TERMINAL_OUTCOME_ALIASES.get(
        normalized
    )
    if outcome in ("wait", "reject"):
        return "不下单"
    return None


def _unwrap_flat_stage2_decision(out: dict[str, Any]) -> bool:
    changed = False
    hoisted: dict[str, Any] = {}
    for key in _DECISION_SUBFIELD_KEYS:
        if key in out:
            hoisted[key] = out.pop(key)
            changed = True

    raw = out.get("decision")
    if isinstance(raw, str):
        order_type = _order_type_from_decision_scalar(raw) or "不下单"
        decision: dict[str, Any] = {"order_type": order_type}
        decision.update(hoisted)
        out["decision"] = decision
        return True

    if isinstance(raw, dict):
        for key, val in hoisted.items():
            existing = raw.get(key)
            if key not in raw or existing is None or existing == "" or existing == []:
                raw[key] = val
                changed = True
        return changed

    if hoisted:
        out["decision"] = hoisted
        return True
    return changed


def _hoist_terminal_from_decision(out: dict[str, Any]) -> bool:
    if isinstance(out.get("terminal"), dict):
        return False
    decision = out.get("decision")
    if not isinstance(decision, dict):
        return False
    nested = decision.pop("terminal", None)
    if not isinstance(nested, dict):
        return False
    out["terminal"] = nested
    return True


def _repair_diagnosis_summary_and_decision(
    out: dict[str, Any],
    *,
    stage1: Mapping[str, Any] | None = None,
) -> bool:
    changed = False
    decision = out.get("decision")
    if not isinstance(decision, dict):
        return False
    s1 = stage1 or {}
    dsum = out.get("diagnosis_summary")
    if isinstance(dsum, dict):
        for key in _DECISION_FIELDS_FROM_DIAG_SUMMARY:
            if key not in dsum:
                continue
            val = dsum.get(key)
            existing = decision.get(key)
            if existing not in (None, "", []) and key in decision:
                dsum.pop(key, None)
                changed = True
                continue
            if val in (None, "", []):
                dsum.pop(key, None)
                continue
            decision[key] = val
            dsum.pop(key, None)
            changed = True

        if not str(dsum.get("cycle_position") or "").strip():
            dsum["cycle_position"] = str(s1.get("cycle_position") or "unknown")
            changed = True
        if not str(dsum.get("direction") or "").strip():
            dsum["direction"] = str(s1.get("direction") or "neutral")
            changed = True
        if not isinstance(dsum.get("key_signals"), list):
            dsum["key_signals"] = list(s1.get("key_signals") or [])
            changed = True
    return changed


def _ensure_decision_required_fields(
    out: dict[str, Any],
    *,
    stage1: Mapping[str, Any] | None = None,
) -> bool:
    decision = out.get("decision")
    if not isinstance(decision, dict):
        return False
    s1 = stage1 or {}
    changed = _normalize_order_type_aliases(decision)
    if not isinstance(decision.get("key_factors"), list):
        decision["key_factors"] = []
        changed = True
    if not isinstance(decision.get("watch_points"), list):
        decision["watch_points"] = []
        changed = True
    text_defaults = {
        "reasoning": "基于阶段一诊断与当前K线结构的阶段二决策说明",
        "diagnosis_confidence_reasoning": (
            str(s1.get("htf_context") or "").strip()[:500]
            or "依据阶段一诊断与闸门结论"
        ),
        "risk_assessment": "见 watch_points 与 invalidation_condition",
    }
    for key, default in text_defaults.items():
        if not isinstance(decision.get(key), str) or not str(decision.get(key)).strip():
            decision[key] = default
            changed = True
    if decision.get("diagnosis_confidence") is None:
        try:
            decision["diagnosis_confidence"] = int(s1.get("diagnosis_confidence") or 50)
        except (TypeError, ValueError):
            decision["diagnosis_confidence"] = 50
        changed = True
    if decision.get("trade_confidence") is None:
        decision["trade_confidence"] = 0 if decision.get("order_type") == "不下单" else 50
        changed = True
    if (
        not isinstance(decision.get("trade_confidence_reasoning"), str)
        or not decision["trade_confidence_reasoning"].strip()
    ):
        decision["trade_confidence_reasoning"] = (
            "无入场计划，不存在交易信心"
            if decision.get("order_type") == "不下单"
            else "基于结构与入场方案的综合评估"
        )
        changed = True
    if decision.get("order_type") == "不下单":
        if "estimated_win_rate" not in decision:
            decision["estimated_win_rate"] = None
            changed = True
    elif decision.get("estimated_win_rate") is None:
        decision["estimated_win_rate"] = 50
        changed = True
    if decision.get("estimated_win_rate_reasoning") is not None and not isinstance(
        decision.get("estimated_win_rate_reasoning"), str
    ):
        decision["estimated_win_rate_reasoning"] = None
        changed = True
    elif "estimated_win_rate_reasoning" not in decision:
        decision["estimated_win_rate_reasoning"] = (
            None
            if decision.get("order_type") == "不下单"
            else "基于入场/止损/目标三价与结构背景的胜率估算"
        )
        changed = True
    elif (
        decision.get("order_type") != "不下单"
        and isinstance(decision.get("estimated_win_rate_reasoning"), str)
        and not str(decision.get("estimated_win_rate_reasoning")).strip()
    ):
        decision["estimated_win_rate_reasoning"] = "基于入场/止损/目标三价与结构背景的胜率估算"
        changed = True
    terminal = out.get("terminal")
    if isinstance(terminal, dict) and not str(terminal.get("label") or "").strip():
        outcome = str(terminal.get("outcome") or "wait")
        terminal["label"] = {
            "trade": "执行下单方案",
            "reject": "交易者方程未通过",
            "wait": "等待更好 setup",
            "proceed": "继续评估",
        }.get(outcome, "阶段二终局")
        changed = True
    return changed


def _truncate_decision_reasoning(decision: dict[str, Any]) -> bool:
    reasoning = decision.get("reasoning")
    if not isinstance(reasoning, str):
        return False
    text = reasoning.strip()
    if len(text) <= DECISION_REASONING_MAX_LEN:
        if text != reasoning:
            decision["reasoning"] = text
            return True
        return False
    decision["reasoning"] = text[: DECISION_REASONING_MAX_LEN - 1] + "…"
    return True


def _trace_node_answer(trace: Any, node_id: str) -> str | None:
    if not isinstance(trace, list):
        return None
    for item in trace:
        if not isinstance(item, dict):
            continue
        if str(item.get("node_id", "")).strip() == node_id:
            return str(item.get("answer", "") or "").strip()
    return None


def _section14_violated(trace: Any) -> bool:
    if not isinstance(trace, list):
        return False
    for item in trace:
        if not isinstance(item, dict):
            continue
        nid = str(item.get("node_id", "")).strip()
        if not nid.startswith("14"):
            continue
        if str(item.get("answer", "")).strip() != "是":
            continue
        reason = str(item.get("reason", "") or "")
        if any(phrase in reason for phrase in SECTION_14_DENIAL_PHRASES):
            continue
        return True
    return False


def _clear_decision_to_no_order(decision: dict[str, Any], reason: str = "") -> None:
    decision["order_type"] = "不下单"
    for field_name in _NO_ORDER_PRICE_FIELDS:
        decision[field_name] = None
    decision["estimated_win_rate"] = None
    decision["estimated_win_rate_reasoning"] = None
    if decision.get("trade_confidence") is None:
        decision["trade_confidence"] = 0
    if (
        not isinstance(decision.get("trade_confidence_reasoning"), str)
        or not decision["trade_confidence_reasoning"]
    ):
        decision["trade_confidence_reasoning"] = "无入场计划，不存在交易信心"
    if reason:
        decision.setdefault("model_reasoning_before_no_order", decision.get("reasoning"))
        decision["reasoning"] = (
            f"当前不下单：{reason}。此前入场建议未生效，等待重新确认入场条件。"
        )
        decision["trade_confidence_reasoning"] = "当前没有有效入场计划"


def _set_trace_node_answer(
    trace: Any,
    node_id: str,
    answer: str,
    *,
    reason_suffix: str = "",
) -> None:
    if not isinstance(trace, list):
        return
    for item in trace:
        if not isinstance(item, dict):
            continue
        if str(item.get("node_id", "")).strip() != node_id:
            continue
        item["answer"] = answer
        if reason_suffix:
            base = str(item.get("reason", "") or "").strip()
            item["reason"] = f"{base}{reason_suffix}".strip()
        return


def _coerce_decision_no_order(out: dict[str, Any]) -> bool:
    decision = out.get("decision")
    if not isinstance(decision, dict):
        return False
    _normalize_order_type_aliases(decision)

    terminal = out.get("terminal")
    outcome = (
        str(terminal.get("outcome", "")).strip() if isinstance(terminal, dict) else ""
    )
    order_type = decision.get("order_type")

    if order_type not in TRADE_ORDER_TYPES:
        if outcome in ("wait", "reject") and order_type != "不下单":
            _clear_decision_to_no_order(
                decision, reason=f"最终确认节点为{outcome}，本次不入场"
            )
            return True
        return False

    trace = out.get("decision_trace")
    triggers: list[str] = []
    if _trace_node_answer(trace, "10.3") == "否":
        triggers.append("10.3=否")
    if outcome in ("wait", "reject"):
        triggers.append(f"terminal.outcome={outcome}")
    if _section14_violated(trace):
        triggers.append("§14触犯")

    if not triggers:
        return False

    _clear_decision_to_no_order(
        decision, reason="最终确认节点未通过（" + "、".join(triggers) + "）"
    )
    return True


def _coerce_breakout_without_basis(out: dict[str, Any]) -> bool:
    decision = out.get("decision")
    if not isinstance(decision, dict) or decision.get("order_type") != "突破单":
        return False
    if decision.get("entry_basis_bar") and decision.get("entry_basis_extreme"):
        return False
    decision["order_type"] = "限价单"
    decision["entry_basis_bar"] = None
    decision["entry_basis_extreme"] = None
    decision["entry_rule"] = None
    return True


def _repair_terminal_trade_node(out: dict[str, Any]) -> bool:
    decision = out.get("decision")
    terminal = out.get("terminal")
    trace = out.get("decision_trace")
    if not isinstance(decision, dict) or not isinstance(terminal, dict):
        return False
    if decision.get("order_type") not in TRADE_ORDER_TYPES:
        return False
    if terminal.get("outcome") != "trade":
        return False

    node_id = str(terminal.get("node_id", "") or "").strip()
    if not node_id.startswith("14"):
        return False

    replacement: str | None = None
    if isinstance(trace, list):
        for item in reversed(trace):
            if not isinstance(item, dict):
                continue
            nid = str(item.get("node_id", "") or "").strip()
            if nid.startswith("11."):
                replacement = nid
                break
        if replacement is None:
            for item in reversed(trace):
                if isinstance(item, dict) and str(item.get("node_id", "") or "").strip() == "10.3":
                    replacement = "10.3"
                    break
    terminal["node_id"] = replacement or "10.3"
    return True


def _normalize_market_order_entry_bar(
    bar_analysis: dict[str, Any],
    decision: dict[str, Any],
) -> bool:
    if decision.get("order_type") != "市价单":
        return False
    entry_bar = bar_analysis.get("entry_bar")
    signal_bar = bar_analysis.get("signal_bar")
    if not isinstance(entry_bar, dict) or not isinstance(signal_bar, dict):
        return False
    if entry_bar.get("bar") is not None:
        return False
    if not signal_bar.get("bar"):
        return False
    entry_bar["bar"] = str(bar_analysis.get("last_closed_bar") or "K1").strip() or "K1"
    raw_strength = (
        str(entry_bar.get("strength") or signal_bar.get("quality") or "weak")
        .strip()
        .lower()
    )
    strength_map = {
        "strong": "strong",
        "medium": "weak",
        "weak": "weak",
        "low": "weak",
        "high": "strong",
    }
    entry_bar["strength"] = strength_map.get(raw_strength, "weak")
    entry_bar["freshness"] = "fresh"
    entry_bar["follow_through"] = True
    entry_bar["still_valid"] = entry_bar.get("still_valid", True)
    return True


def _normalize_signal_entry_bar_chain(
    bar_analysis: dict[str, Any],
    decision: dict[str, Any],
) -> bool:
    if decision.get("order_type") not in TRADE_ORDER_TYPES:
        return False
    signal_bar = bar_analysis.get("signal_bar")
    entry_bar = bar_analysis.get("entry_bar")
    if not isinstance(signal_bar, dict) or not isinstance(entry_bar, dict):
        return False

    strength = str(entry_bar.get("strength", "") or "").strip().lower()
    freshness = str(entry_bar.get("freshness", "") or "").strip().lower()
    pending = (
        strength == "not_triggered"
        or not entry_bar.get("bar")
        or freshness in ("pending", "stale", "invalid")
    )
    if pending:
        entry_bar["bar"] = None
        entry_bar["strength"] = "not_triggered"
        entry_bar.setdefault("freshness", "pending")
        if entry_bar.get("follow_through") in (None, "", False):
            entry_bar["follow_through"] = "pending"
        return False

    signal_seq = parse_k_seq(signal_bar.get("bar"))
    entry_seq = parse_k_seq(entry_bar.get("bar"))
    if signal_seq is None or entry_seq is None or signal_seq > entry_seq:
        return False

    signal_bar["bar"] = f"K{entry_seq + 1}"
    return True


def _fix_background_limit_trace(out: dict[str, Any]) -> bool:
    """Ensure §9.0P=是 when a planned limit order follows §9.0=否/等待."""
    try:
        from pa_agent.ai.decision_nodes import is_planned_limit_order
    except ImportError:
        return False
    if not is_planned_limit_order(out):
        return False
    trace = out.get("decision_trace")
    if not isinstance(trace, list):
        return False

    node_90: dict[str, Any] | None = None
    node_90p: dict[str, Any] | None = None
    for item in trace:
        if not isinstance(item, dict):
            continue
        nid = str(item.get("node_id", "")).strip()
        if nid == "9.0":
            node_90 = item
        elif nid == "9.0P":
            node_90p = item

    changed = False
    if node_90 is not None:
        ans = str(node_90.get("answer", "") or "").strip()
        if ans in ("否", "等待"):
            if node_90p is None:
                trace.insert(
                    trace.index(node_90) + 1,
                    {
                        "node_id": "9.0P",
                        "section": "入场信号",
                        "question": "背景驱动限价单评估（§9.0=否 时必须评估）",
                        "answer": "是",
                        "reason": (
                            "程序校正：计划型限价单，周期/结构位支持挂限价，"
                            "继续 §10 定三价。"
                        ),
                        "skipped": False,
                        "bar_range": "K10-K1",
                    },
                )
                changed = True
            elif str(node_90p.get("answer", "") or "").strip() in ("否", "等待"):
                node_90p["answer"] = "是"
                base = str(node_90p.get("reason", "") or "").strip()
                suffix = "（程序校正：背景限价路径，非信号棒路径。）"
                node_90p["reason"] = f"{base}{suffix}".strip() if base else suffix.strip()
                changed = True
    return changed


def _fix_9_0_for_planned_limit(out: dict[str, Any]) -> bool:
    """When model outputs a valid planned limit but §9.0=否/等待, upgrade to 是."""
    try:
        from pa_agent.ai.decision_nodes import is_planned_limit_order
    except ImportError:
        return False
    if not is_planned_limit_order(out):
        return False
    trace = out.get("decision_trace")
    if not isinstance(trace, list):
        return False
    for item in trace:
        if not isinstance(item, dict):
            continue
        if str(item.get("node_id", "")).strip() != "9.0":
            continue
        ans = str(item.get("answer", "") or "").strip()
        if ans not in ("否", "等待"):
            return False
        item["answer"] = "是"
        base = str(item.get("reason", "") or "").strip()
        suffix = (
            "（程序校正：计划型限价单，接受 weak/invalid 或无信号棒，"
            "等待回撤/反弹到位入场，非等下一根确认棒后放弃。）"
        )
        item["reason"] = f"{base}{suffix}".strip() if base else suffix.strip()
        return True
    return False


def _coerce_decision_when_trade_metrics_fail(
    out: dict[str, Any],
    *,
    decision_stance: str | None = None,
    kline_frame: Any = None,
) -> bool:
    decision = out.get("decision")
    if not isinstance(decision, dict) or decision.get("order_type") not in TRADE_ORDER_TYPES:
        return False
    if decision.get("entry_price") is None:
        return False

    metric_errors = validate_order_trade_metrics(
        decision,
        decision_stance=decision_stance,
        kline_frame=kline_frame,
        bar_analysis=out.get("bar_analysis")
        if isinstance(out.get("bar_analysis"), dict)
        else None,
    )
    if not metric_errors:
        return False

    summary = metric_errors[0]
    out.setdefault("decision_adjustments", []).append(
        {
            "from": decision.get("order_type"),
            "to": "不下单",
            "reason": summary,
            "check": "trade_metrics",
            "errors": list(metric_errors),
        }
    )
    _clear_decision_to_no_order(decision, reason=summary)
    _set_trace_node_answer(
        out.get("decision_trace"),
        "10.3",
        "否",
        reason_suffix=f"（程序按 decision 三价校验未通过：{summary}，已改为不下单。）",
    )
    terminal = out.get("terminal")
    if isinstance(terminal, dict):
        terminal["outcome"] = "reject"
        terminal["node_id"] = "10.3"
        terminal.setdefault("label", "交易者方程/盈亏比未达标，不下单")
    return True


def _repair_stage2_decision_trace_questions(trace: list[Any]) -> None:
    canonical_q = canonical_tree_questions()
    for item in trace:
        if not isinstance(item, dict):
            continue
        nid = str(item.get("node_id", "") or "").strip()
        if nid in canonical_q:
            item["question"] = canonical_q[nid]


def _repair_stage2_terminal(out: dict[str, Any]) -> None:
    trace = out.get("decision_trace")
    terminal = out.get("terminal")
    decision = out.get("decision")
    if not isinstance(trace, list) or not isinstance(terminal, dict):
        return
    if not isinstance(decision, dict) or decision.get("order_type") != "不下单":
        return
    if terminal.get("outcome") not in ("wait", "reject"):
        return
    for item in trace:
        if not isinstance(item, dict) or str(item.get("node_id")) != "10.3":
            continue
        if item.get("answer") != "否":
            return
        if str(terminal.get("node_id", "") or "") != "10.3":
            terminal["node_id"] = "10.3"
        return


def _normalize_stage2_traces(
    out: dict[str, Any],
    *,
    normalization_mode: str = "strict",
    default_max_seq: int | None = None,
) -> None:
    trace = out.get("decision_trace")
    if isinstance(trace, list):
        normalize_trace_list(
            trace,
            default_max_seq=default_max_seq,
            normalization_mode=normalization_mode,
        )
        _repair_stage2_decision_trace_questions(trace)
    _repair_stage2_terminal(out)


def _trace_documents_direction_override(trace: Any, new_value: str) -> bool:
    if not isinstance(trace, list):
        return False
    for item in trace:
        if not isinstance(item, dict):
            continue
        if str(item.get("node_id", "")).strip() != "2.3":
            continue
        branch = str(item.get("branch", "") or "").strip().lower()
        reason = str(item.get("reason", "") or "").lower()
        if branch == new_value or new_value in reason:
            return True
    return False


def _inject_direction_override_node_23(
    out: dict[str, Any],
    stage1: Mapping[str, Any] | None,
) -> bool:
    """Auto-inject node 2.3 into decision_trace when Stage 2 overrides Stage 1 direction.

    Moved strictly into Phase 2 normalization so Phase 3 coherence rules remain
    100% read-only. Never overwrites an existing node 2.3 in decision_trace.
    """
    if not isinstance(stage1, Mapping):
        return False
    if out.get("gate_shortcircuited") or out.get("_auto_stub"):
        return False
    trace = out.get("decision_trace")
    if not isinstance(trace, list):
        return False

    s1_dir = str(stage1.get("direction", "") or "").strip().lower()
    if not s1_dir:
        return False

    injected = False
    already_23 = any(
        isinstance(x, dict) and str(x.get("node_id", "")).strip() == "2.3"
        for x in trace
    )

    summary = out.get("diagnosis_summary")
    if isinstance(summary, dict) and not already_23:
        s2_cycle = str(summary.get("cycle_position", "") or "").strip().lower()
        s2_dir = str(summary.get("direction", "") or "").strip().lower()
        if (
            s2_dir
            and s1_dir != s2_dir
            and not (s2_dir == "neutral" and s2_cycle in RANGE_CYCLES)
            and s1_dir != "neutral"
            and not _trace_documents_direction_override(trace, s2_dir)
        ):
            trace.insert(
                0,
                {
                    "node_id": "2.3",
                    "section": "方向重判",
                    "question": "阶段二是否重新判定市场方向？",
                    "answer": "是",
                    "branch": s2_dir,
                    "reason": (
                        f"阶段一程序判定 direction={s1_dir}，"
                        f"阶段二结合市场结构重判为 {s2_dir}；"
                        "本节点由规范化阶段自动补全（模型推理中已有依据）。"
                    ),
                    "bar_range": "全局",
                    "skipped": False,
                    "_auto_injected": True,
                },
            )
            already_23 = True
            injected = True
            logger.info(
                "Auto-injected node 2.3 during Stage 2 normalization (direction %r -> %r)",
                s1_dir,
                s2_dir,
            )

    decision = out.get("decision")
    if isinstance(decision, dict) and not already_23:
        order_type = decision.get("order_type")
        order_dir = decision.get("order_direction")
        if order_type in TRADE_ORDER_TYPES and order_dir in ORDER_DIRECTIONS:
            needed_dir = "bearish" if order_dir == "做空" else "bullish"
            conflicts = (s1_dir == "bullish" and order_dir == "做空") or (
                s1_dir == "bearish" and order_dir == "做多"
            )
            if conflicts and not _trace_documents_direction_override(trace, needed_dir):
                trace.insert(
                    0,
                    {
                        "node_id": "2.3",
                        "section": "方向重判",
                        "question": "阶段二是否重新判定市场方向？",
                        "answer": "是",
                        "branch": needed_dir,
                        "reason": (
                            f"阶段一程序判定 direction={s1_dir}，"
                            f"阶段二下单方向为 {order_dir}，"
                            f"方向重判为 {needed_dir}；"
                            "本节点由规范化阶段自动补全。"
                        ),
                        "bar_range": "全局",
                        "skipped": False,
                        "_auto_injected": True,
                    },
                )
                injected = True
                logger.info(
                    "Auto-injected node 2.3 during Stage 2 normalization "
                    "for order_direction %r vs stage1 %r",
                    order_dir,
                    s1_dir,
                )

    return injected


# ── Prediction normalization & legacy display completion ─────────────────────


def _alias_bar_direction(raw: Any) -> str | None:
    text = str(raw or "").strip()
    if not text:
        return None
    for key in (text, text.lower()):
        if key in BAR_DIRECTION_ALIASES:
            return BAR_DIRECTION_ALIASES[key]
    return None


def _probabilities_from_singular(direction: str, value: Any) -> dict[str, int] | None:
    try:
        p = int(round(float(value)))
    except (TypeError, ValueError):
        return None
    p = max(0, min(100, p))
    dom = _alias_bar_direction(direction) or str(direction or "").strip().lower()
    if dom not in DIRECTIONS:
        return None
    probs = {"bullish": 0, "bearish": 0, "neutral": 0}
    probs[dom] = p
    rest = 100 - p
    others = [k for k in _BAR_PROB_KEYS if k != dom]
    probs[others[0]] = rest // 2
    probs[others[1]] = rest - rest // 2
    return probs


def _repair_next_bar_prediction_shape(prediction: dict[str, Any]) -> bool:
    if not isinstance(prediction, dict):
        return False
    changed = False
    aliased = _alias_bar_direction(prediction.get("direction"))
    if aliased and prediction.get("direction") != aliased:
        prediction["direction"] = aliased
        changed = True
    if not isinstance(prediction.get("probabilities"), dict):
        probs = _probabilities_from_singular(
            str(prediction.get("direction") or ""),
            prediction.get("probability"),
        )
        if probs is not None:
            prediction["probabilities"] = probs
            prediction.pop("probability", None)
            changed = True
    return changed


def _default_bar_probs(direction: str) -> dict[str, int]:
    d = (direction or "neutral").strip().lower()
    if d == "bullish":
        return {"bullish": 45, "bearish": 30, "neutral": 25}
    if d == "bearish":
        return {"bearish": 45, "bullish": 30, "neutral": 25}
    return {"neutral": 40, "bearish": 30, "bullish": 30}


def _default_cycle_probs(cycle: str) -> dict[str, int]:
    c = (cycle or "unknown").strip().lower()
    base = {k: 0 for k in CYCLE_ORDER}
    if c in base:
        base[c] = 55
        rest = 45 // max(len(CYCLE_ORDER) - 1, 1)
        for k in CYCLE_ORDER:
            if k != c:
                base[k] = rest
        diff = 100 - sum(base.values())
        base[c] = max(0, base[c] + diff)
    else:
        base["broad_channel"] = 30
        base["trading_range"] = 25
        base["normal_channel"] = 20
        base["trending_tr"] = 15
        base["spike"] = 10
    return base


def _normalize_features_used(prediction: dict[str, Any]) -> None:
    feats = prediction.get("features_used")
    if not isinstance(feats, list):
        feats = []
    feats = [f for f in feats if isinstance(f, str) and f in VALID_FEATURES_USED]
    if "stage1_diagnosis" not in feats:
        feats.insert(0, "stage1_diagnosis")
    seen: set[str] = set()
    deduped: list[str] = []
    for f in feats:
        if f not in seen:
            deduped.append(f)
            seen.add(f)
    prediction["features_used"] = deduped


def _normalize_next_cycle_prediction(
    prediction: dict[str, Any],
    *,
    stage1: Mapping[str, Any] | None = None,
) -> None:
    if not isinstance(prediction, dict):
        return

    for alt_key in ("predicted_next_cycle", "next_cycle"):
        alt_val = prediction.get(alt_key)
        if alt_val and not prediction.get("cycle"):
            prediction["cycle"] = str(alt_val).strip().lower()
    for stray in ("current_cycle", "predicted_next_cycle", "next_cycle", "confidence"):
        prediction.pop(stray, None)

    primary = prediction.pop("primary", None)
    prediction.pop("primary_probability", None)
    prediction.pop("secondary", None)
    prediction.pop("secondary_probability", None)
    if primary and not prediction.get("cycle"):
        prediction["cycle"] = str(primary).strip().lower()

    unpredictable = bool(prediction.get("unpredictable", False))
    prediction["unpredictable"] = unpredictable
    _normalize_features_used(prediction)

    reasoning = prediction.get("reasoning")
    if isinstance(reasoning, str) and len(reasoning) > 1500:
        prediction["reasoning"] = reasoning[:1499] + "…"
    elif not isinstance(reasoning, str):
        prediction["reasoning"] = ""

    if unpredictable:
        prediction["cycle"] = None
        prediction["direction"] = None
        prediction["probabilities"] = None
        return

    probs = prediction.get("probabilities")
    if not isinstance(probs, dict):
        cycle_guess = str(
            prediction.get("cycle")
            or (stage1 or {}).get("cycle_position")
            or "trading_range"
        ).strip().lower()
        prediction["probabilities"] = _default_cycle_probs(cycle_guess)
        probs = prediction["probabilities"]

    if isinstance(probs, dict):
        normalized: dict[str, int] = {}
        for key in CYCLE_ORDER:
            raw = probs.get(key)
            try:
                value = int(round(float(raw))) if raw is not None else 0
            except (TypeError, ValueError):
                value = 0
            normalized[key] = max(0, min(100, value))

        total = sum(normalized[k] for k in CYCLE_ORDER)
        if total > 0 and not (99 <= total <= 101):
            scale = 100.0 / total
            rescaled = {k: int(round(normalized[k] * scale)) for k in CYCLE_ORDER}
            diff = 100 - sum(rescaled[k] for k in CYCLE_ORDER)
            if diff != 0:
                biggest = max(CYCLE_ORDER, key=lambda k: rescaled[k])
                rescaled[biggest] = max(0, rescaled[biggest] + diff)
            normalized = rescaled

        prediction["probabilities"] = normalized
        max_value = max(normalized[k] for k in CYCLE_ORDER)
        argmax_cycle = next(k for k in CYCLE_ORDER if normalized[k] == max_value)
        if str(prediction.get("cycle") or "").strip().lower() != argmax_cycle:
            prediction["cycle"] = argmax_cycle

    direction = prediction.get("direction")
    if direction is not None and not isinstance(direction, str):
        prediction["direction"] = None


def _normalize_next_bar_prediction(prediction: dict[str, Any]) -> None:
    if not isinstance(prediction, dict):
        return

    probs_raw = prediction.get("probabilities")
    if isinstance(probs_raw, dict):
        probs_keys = set(probs_raw.keys())
        if probs_keys & _CYCLE_PROB_KEYS and not (probs_keys & set(_BAR_PROB_KEYS)):
            raw_dir = str(prediction.get("direction") or "neutral").strip().lower()
            prediction["probabilities"] = _default_bar_probs(raw_dir)
            prediction.pop("cycle", None)

    if not isinstance(prediction.get("probabilities"), dict):
        scenarios = prediction.get("scenarios")
        if isinstance(scenarios, dict):
            extracted: dict[str, int] = {}
            for key in _BAR_PROB_KEYS:
                s = scenarios.get(key)
                if isinstance(s, dict):
                    try:
                        extracted[key] = int(round(float(s.get("probability") or 0)))
                    except (TypeError, ValueError):
                        extracted[key] = 0
                else:
                    extracted[key] = 0
            if any(v > 0 for v in extracted.values()):
                prediction["probabilities"] = extracted

    unpredictable = bool(prediction.get("unpredictable", False))
    prediction["unpredictable"] = unpredictable
    _normalize_features_used(prediction)

    reasoning = prediction.get("reasoning")
    if isinstance(reasoning, str) and len(reasoning) > 1500:
        prediction["reasoning"] = reasoning[:1499] + "…"
    elif not isinstance(reasoning, str):
        prediction["reasoning"] = ""

    if unpredictable:
        prediction["direction"] = None
        prediction["probabilities"] = None
        for k in [k for k in list(prediction.keys()) if k not in _NEXT_BAR_ALLOWED_KEYS]:
            del prediction[k]
        return

    if not isinstance(prediction.get("probabilities"), dict):
        bp = prediction.get("bullish_probability")
        berp = prediction.get("bearish_probability")
        np_ = prediction.get("neutral_probability")
        if any(v is not None for v in (bp, berp, np_)):
            try:
                prediction["probabilities"] = {
                    "bullish": int(round(float(bp or 0))),
                    "bearish": int(round(float(berp or 0))),
                    "neutral": int(round(float(np_ or 0))),
                }
            except (TypeError, ValueError):
                pass

    if not isinstance(prediction.get("reasoning"), str) or not prediction["reasoning"]:
        analysis = prediction.get("analysis")
        if isinstance(analysis, str) and analysis:
            prediction["reasoning"] = analysis

    probs = prediction.get("probabilities")
    if isinstance(probs, dict):
        normalized: dict[str, int] = {}
        for key in _BAR_PROB_KEYS:
            raw = probs.get(key)
            try:
                value = int(round(float(raw))) if raw is not None else 0
            except (TypeError, ValueError):
                value = 0
            normalized[key] = max(0, min(100, value))

        total = sum(normalized[k] for k in _BAR_PROB_KEYS)
        if total > 0 and not (99 <= total <= 101):
            scale = 100.0 / total
            rescaled = {k: int(round(normalized[k] * scale)) for k in _BAR_PROB_KEYS}
            diff = 100 - sum(rescaled[k] for k in _BAR_PROB_KEYS)
            if diff != 0:
                biggest = max(_BAR_PROB_KEYS, key=lambda k: rescaled[k])
                rescaled[biggest] = max(0, rescaled[biggest] + diff)
            normalized = rescaled

        prediction["probabilities"] = normalized

        max_value = max(normalized[k] for k in _BAR_PROB_KEYS)
        tied_winners = [k for k in _BAR_PROB_KEYS if normalized[k] == max_value]
        model_direction = str(prediction.get("direction") or "").strip().lower()
        if len(tied_winners) > 1:
            if model_direction not in tied_winners:
                prediction["direction"] = tied_winners[0]
        else:
            expected = tied_winners[0]
            if model_direction != expected:
                prediction["direction"] = expected

    for k in [k for k in list(prediction.keys()) if k not in _NEXT_BAR_ALLOWED_KEYS]:
        del prediction[k]


def _ensure_stage2_predictions_inplace(
    out: dict[str, Any],
    *,
    stage1: Mapping[str, Any] | None = None,
    include_next_bar_prediction: bool = True,
) -> bool:
    changed = False
    diag = (
        out.get("diagnosis_summary")
        if isinstance(out.get("diagnosis_summary"), dict)
        else {}
    )
    s1 = stage1 or {}
    direction = str(diag.get("direction") or s1.get("direction") or "neutral")
    cycle = str(diag.get("cycle_position") or s1.get("cycle_position") or "unknown")
    decision = out.get("decision") if isinstance(out.get("decision"), dict) else {}
    reasoning = str(decision.get("reasoning") or "").strip()
    synth_note = "（程序根据阶段二诊断摘要补全，原模型未输出预测字段）"

    if include_next_bar_prediction and not isinstance(out.get("next_bar_prediction"), dict):
        probs = _default_bar_probs(direction)
        dom = max(probs, key=lambda k: probs[k])
        out["next_bar_prediction"] = {
            "direction": dom,
            "probabilities": probs,
            "unpredictable": False,
            "reasoning": (
                (reasoning[:400] + "…") if len(reasoning) > 400 else reasoning
            )
            or f"基于当前方向 {direction} 的参考预测{synth_note}",
            "features_used": ["stage1_diagnosis", "stage2_decision"],
        }
        changed = True

    if not isinstance(out.get("next_cycle_prediction"), dict):
        c_probs = _default_cycle_probs(cycle)
        dom_c = max(c_probs, key=lambda k: c_probs[k])
        out["next_cycle_prediction"] = {
            "cycle": dom_c,
            "direction": direction if direction in DIRECTIONS else "neutral",
            "probabilities": c_probs,
            "unpredictable": False,
            "reasoning": (
                f"当前周期 {cycle}，方向 {direction}。"
                f"下一周期概率为程序参考分布{synth_note}"
            ),
            "features_used": ["stage1_diagnosis", "stage2_decision"],
        }
        changed = True

    return changed


def complete_stage2_predictions(
    stage2_data: Mapping[str, Any],
    *,
    stage1_diagnosis: Mapping[str, Any] | None = None,
    include_next_bar_prediction: bool = True,
) -> dict[str, Any]:
    """Return a non-mutated copy of Stage 2 data with display predictions completed/stripped."""
    if not isinstance(stage2_data, Mapping):
        return {}
    out = copy.deepcopy(dict(stage2_data))
    if not include_next_bar_prediction:
        out.pop("next_bar_prediction", None)
    _ensure_stage2_predictions_inplace(
        out,
        stage1=stage1_diagnosis,
        include_next_bar_prediction=include_next_bar_prediction,
    )
    return out


def normalize_stage2(
    obj: Mapping[str, Any],
    request: Stage2Request,
    settings: Any,
) -> NormalizeResult:
    """Pure Phase-2 Stage 2 normalization on a fresh deep copy."""
    out = copy.deepcopy(dict(obj))
    stage1_copy = (
        copy.deepcopy(dict(request.stage1_diagnosis))
        if isinstance(request.stage1_diagnosis, Mapping)
        else None
    )
    normalization_mode = str(getattr(settings, "normalization_mode", "strict") or "strict")
    repairs: list[str] = []

    frame_max = max_bar_seq_from_frame(request.kline_frame)

    if _unwrap_flat_stage2_decision(out):
        repairs.append("unwrapped_flat_decision")
    if _hoist_terminal_from_decision(out):
        repairs.append("hoisted_terminal_from_decision")
    if _repair_diagnosis_summary_and_decision(out, stage1=stage1_copy):
        repairs.append("repaired_diagnosis_summary")

    decision = out.get("decision")
    if isinstance(decision, dict) and _normalize_order_type_aliases(decision):
        repairs.append("normalized_order_type_alias")
    if _ensure_decision_required_fields(out, stage1=stage1_copy):
        repairs.append("filled_decision_defaults")

    decision = out.get("decision")
    if isinstance(decision, dict) and _truncate_decision_reasoning(decision):
        repairs.append("truncated_decision_reasoning")

    if _normalize_stage2_enum_aliases(out):
        repairs.append("normalized_enum_aliases")
    if _normalize_stage2_bar_analysis_enums(out, stage1=stage1_copy):
        repairs.append("normalized_bar_analysis_enums")
    if _coerce_decision_no_order(out):
        repairs.append("coerced_no_order")
    if _repair_terminal_trade_node(out):
        repairs.append("repaired_terminal_trade_node")

    decision = out.get("decision")
    if isinstance(decision, dict) and normalize_breakout_basis_extreme(decision):
        repairs.append("aligned_breakout_basis_extreme")
    if isinstance(decision, dict) and normalize_breakout_entry_price(
        decision, kline_frame=request.kline_frame
    ):
        repairs.append("adjusted_breakout_entry_price")
    if isinstance(decision, dict) and adjust_decision_stop_for_tp1_rr_cap(
        decision, kline_frame=request.kline_frame
    ):
        repairs.append("widened_stop_for_tp1_rr_cap")

    # Planned-limit trace upgrades MUST run strictly BEFORE trade-metrics coercion,
    # because coercion replaces order_type with 不下单, making is_planned_limit_order() False.
    if _fix_background_limit_trace(out):
        repairs.append("ensured_9_0p_for_planned_limit")
    if _fix_9_0_for_planned_limit(out):
        repairs.append("upgraded_9_0_for_planned_limit")

    if _coerce_decision_when_trade_metrics_fail(
        out,
        decision_stance=request.decision_stance,
        kline_frame=request.kline_frame,
    ):
        repairs.append("coerced_no_order_on_trade_metrics")

    if request.kline_frame is not None:
        try:
            from pa_agent.ai.decision_nodes import DecisionNodeEngine

            DecisionNodeEngine.apply_stage2(out, request.kline_frame, stage1_copy)
        except Exception as exc:  # noqa: BLE001
            logger.warning("DecisionNodeEngine.apply_stage2 failed: %s", exc)

    if _coerce_breakout_without_basis(out):
        repairs.append("coerced_breakout_without_basis_to_limit")

    _normalize_stage2_traces(
        out,
        normalization_mode=normalization_mode,
        default_max_seq=frame_max,
    )

    decision = out.get("decision")
    if isinstance(decision, dict) and decision.get("order_type") == "不下单":
        for field_name in _NO_ORDER_PRICE_FIELDS:
            decision[field_name] = None
        decision["estimated_win_rate"] = None
        if decision.get("trade_confidence") is None:
            decision["trade_confidence"] = 0
        if (
            not isinstance(decision.get("trade_confidence_reasoning"), str)
            or not decision["trade_confidence_reasoning"]
        ):
            decision["trade_confidence_reasoning"] = "无入场计划，不存在交易信心"

    bar_analysis = out.get("bar_analysis")
    decision = out.get("decision")
    if isinstance(bar_analysis, dict) and isinstance(decision, dict):
        if _normalize_market_order_entry_bar(bar_analysis, decision):
            repairs.append("filled_market_order_entry_bar")
        if _normalize_signal_entry_bar_chain(bar_analysis, decision):
            repairs.append("adjusted_signal_bar_older_than_entry")

    if isinstance(bar_analysis, dict):
        signal_bar = bar_analysis.get("signal_bar")
        if isinstance(signal_bar, dict) and not signal_bar.get("bar"):
            signal_bar["bar"] = None
            signal_bar.setdefault("quality", "invalid")
            signal_bar.setdefault("pattern", "none")

        entry_bar = bar_analysis.get("entry_bar")
        if isinstance(entry_bar, dict):
            strength = str(entry_bar.get("strength", "") or "").strip().lower()
            has_bar = bool(entry_bar.get("bar"))
            if strength == "not_triggered" or not has_bar:
                entry_bar["strength"] = "not_triggered"
                entry_bar.setdefault("bar", None)
                fresh = str(entry_bar.get("freshness") or "").strip().lower()
                if fresh in ("stale", "invalid", "expired", ""):
                    entry_bar["freshness"] = "pending"
                else:
                    entry_bar.setdefault("freshness", "pending")
                if entry_bar.get("follow_through") in (None, "", "pending"):
                    entry_bar["follow_through"] = "pending"

    if not isinstance(out.get("diagnosis_summary"), dict):
        s1 = stage1_copy or {}
        out["diagnosis_summary"] = {
            "cycle_position": s1.get("cycle_position", "unknown"),
            "direction": s1.get("direction", "neutral"),
            "key_signals": [],
        }
        repairs.append("injected_missing_diagnosis_summary")

    # End-to-end include_next_bar_prediction handling
    if not request.include_next_bar_prediction:
        if "next_bar_prediction" in out:
            out.pop("next_bar_prediction", None)
            repairs.append("stripped_unsolicited_next_bar_prediction")
        _ensure_stage2_predictions_inplace(
            out,
            stage1=stage1_copy,
            include_next_bar_prediction=False,
        )
    else:
        _ensure_stage2_predictions_inplace(
            out,
            stage1=stage1_copy,
            include_next_bar_prediction=True,
        )
        pred = out.get("next_bar_prediction")
        if isinstance(pred, dict):
            _repair_next_bar_prediction_shape(pred)
            if not isinstance(pred.get("probabilities"), dict):
                bp = pred.get("bullish_probability")
                berp = pred.get("bearish_probability")
                np_ = pred.get("neutral_probability")
                if any(v is not None for v in (bp, berp, np_)):
                    try:
                        pred["probabilities"] = {
                            "bullish": int(round(float(bp or 0))),
                            "bearish": int(round(float(berp or 0))),
                            "neutral": int(round(float(np_ or 0))),
                        }
                    except (TypeError, ValueError):
                        pass

            has_probs = isinstance(pred.get("probabilities"), dict)
            has_unpredictable = "unpredictable" in pred
            direction_after_alias = str(pred.get("direction") or "").strip().lower()
            has_valid_direction = direction_after_alias in DIRECTIONS
            is_alien = not has_probs and not has_unpredictable and not has_valid_direction
            if is_alien:
                del out["next_bar_prediction"]
                _ensure_stage2_predictions_inplace(
                    out,
                    stage1=stage1_copy,
                    include_next_bar_prediction=True,
                )
                pred = out.get("next_bar_prediction")
                repairs.append("replaced_alien_next_bar_prediction")
            elif has_valid_direction and not has_probs and not has_unpredictable:
                pred["probabilities"] = _default_bar_probs(direction_after_alias)
                pred.setdefault("unpredictable", False)

        if isinstance(pred, dict):
            _normalize_next_bar_prediction(pred)

    pred_c = out.get("next_cycle_prediction")
    if isinstance(pred_c, dict):
        _normalize_next_cycle_prediction(pred_c, stage1=stage1_copy)

    if request.kline_frame is not None and stage1_copy:
        try:
            from pa_agent.ai.decision_continuity import (
                apply_continuity_guard,
                build_continuity_context,
            )

            ctx = build_continuity_context(
                frame=request.kline_frame,
                stage1_json=stage1_copy,
                previous_record=request.previous_record,
                cooldown_bars=request.structure_flip_cooldown_bars,
            )
            guarded = apply_continuity_guard(out, ctx)
            if guarded is not out:
                out = guarded
                repairs.append("applied_continuity_guard")
        except Exception as exc:  # noqa: BLE001
            logger.warning("apply_continuity_guard failed: %s", exc)

    # Direction-override node 2.3 auto-injection moved strictly into Normalize
    # (runs after trace normalization and continuity guard so order_type is final
    # and node 2.3 sits cleanly at index 0 in chapter order).
    if _inject_direction_override_node_23(out, stage1_copy):
        repairs.append("injected_direction_override_node_23")

    decision = out.get("decision")
    if isinstance(decision, dict) and _truncate_decision_reasoning(decision):
        repairs.append("retruncated_decision_reasoning")

    return NormalizeResult(payload=out, repairs=tuple(repairs))
