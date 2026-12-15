"""Qt-free JSON projection adapter for PA Agent Web analysis results.

Reuses :mod:`pa_agent.gui.analysis_presenter` (strictly Qt-free) to project both
two-stage :class:`~pa_agent.records.schema.AnalysisRecord` runs and single-stage
:class:`~pa_agent.scanner.models.FastScanResult` runs into one unified, strictly
JSON-serializable view model consumed by the Web Workbench (T3) and History
Replay (T4).
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Literal

from pa_agent.ai.cycle_enums import (
    format_cycle_position,
    format_cycle_with_direction,
    format_trend_label,
)
from pa_agent.ai.decision_stance import DecisionStance, normalize_stance, stance_label_zh
from pa_agent.ai.decision_tree import (
    format_trace_answer,
    load_decision_tree,
    merge_traces,
    node_label,
    normalize_bar_range,
    plain_trace_question,
)
from pa_agent.data.datetime_ts import ts_open_to_ms
from pa_agent.gui.analysis_presenter import AnalysisResultProjection, project_analysis_result
from pa_agent.gui.support_resistance import chart_levels_from_stage1_diagnosis
from pa_agent.kronos import (
    KronosBias,
    KronosForecastResult,
    compute_kronos_alignment,
)
from pa_agent.scanner.models import FastScanResult
from pa_agent.util.trade_metrics import (
    compute_risk_reward,
    format_estimated_win_rate,
    passes_trader_equation,
)
from pa_agent.web.errors import sanitize_error_text
from pa_agent.web.formatting import clean_float, sanitize_json_value

AnalysisMode = Literal["two_stage", "fast"]
TracePhase = Literal["gate", "decision"]
TraceNodeSource = Literal["program", "ai", "ai_override", "program_override"]
TerminalOutcome = Literal["trade", "wait", "reject", "proceed", "unknown"]
OverlayLevelKind = Literal["entry", "stop_loss", "tp1", "tp2"]

ACTIONABLE_ORDER_TYPES: frozenset[str] = frozenset({"限价单", "突破单", "市价单"})
LONG_ONLY_SUPPRESSION_NOTE = "当前已启用仅做多 (long_only) 约束, 已屏蔽空头下单计划。"
_SHORT_DIRECTION_VALUES: frozenset[str] = frozenset({"做空", "short", "bearish", "sell"})

_MARKET_PHASE_ZH: dict[str, str] = {
    "stable": "稳定",
    "transitioning": "过渡",
}

_OUTCOME_ZH: dict[str, str] = {
    "trade": "交易",
    "wait": "等待",
    "reject": "放弃",
    "proceed": "继续评估",
    "unknown": "未定",
}

_FAST_ACTION_LABELS: dict[str, str] = {
    "deep_dive": "建议精析",
    "watch": "观察等待",
    "skip": "跳过",
}

_SECTION_NUM_RE = re.compile(r"^(\d+)")


def is_actionable_order_type(order_type: Any) -> bool:
    """Return True when *order_type* represents an active executable order."""
    return str(order_type or "").strip() in ACTIONABLE_ORDER_TYPES


def is_short_order_decision(order_type: Any, order_direction: Any) -> bool:
    """Return True when the decision represents an executable short order."""
    norm_type = str(order_type or "").strip()
    norm_dir = str(order_direction or "").strip().lower()
    if norm_type == "做空":
        return True
    return is_actionable_order_type(norm_type) and norm_dir in _SHORT_DIRECTION_VALUES


def _clean_int(value: Any) -> int | None:
    num = clean_float(value)
    if num is None:
        return None
    return round(num)


def _clean_score_100(value: Any) -> int | None:
    num = _clean_int(value)
    if num is None:
        return None
    return max(0, min(100, num))


def _str_list(raw: Any, *, limit: int = 12) -> list[str]:
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[str] = []
    for item in raw:
        text = str(item or "").strip()
        if text:
            out.append(text)
        if len(out) >= limit:
            break
    return out


def _section_number(node_id: str) -> int:
    match = _SECTION_NUM_RE.match(str(node_id or "").strip())
    if not match:
        return 0
    return int(match.group(1))


def _classify_trace_source(item: dict[str, Any]) -> tuple[TraceNodeSource, bool, bool]:
    """Return ``(source, program_adjudicated, is_program_override)`` for a trace node."""
    overridden_by_ai = bool(item.get("overridden_by_ai"))
    raw_source = str(item.get("source") or "").strip().lower()
    reason = str(item.get("reason") or "")
    has_program_orig = item.get("program_answer") is not None

    if overridden_by_ai:
        return "ai_override", True, True

    if raw_source in ("program_override", "adjudicator_override", "adjudicator") or any(
        marker in reason
        for marker in ("【程序覆盖】", "【程序改判】", "【Stage Adjudicator", "程序自动补写", "程序改判")
    ):
        return "program_override", True, True

    if raw_source in ("local_rules", "program", "deterministic") or has_program_orig:
        return "program", True, False

    return "ai", False, False


def _normalize_terminal_outcome(raw: Any) -> TerminalOutcome:
    val = str(raw or "").strip().lower()
    if val in ("trade", "order"):
        return "trade"
    if val in ("wait", "watch"):
        return "wait"
    if val == "reject":
        return "reject"
    if val == "proceed":
        return "proceed"
    return "unknown"


def _collect_decision_adjustments(stage2_full: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(stage2_full, dict):
        return []
    out: list[dict[str, Any]] = []
    plural = stage2_full.get("decision_adjustments")
    if isinstance(plural, list):
        for entry in plural:
            if isinstance(entry, dict):
                out.append(sanitize_json_value(entry))
            elif entry:
                out.append({"summary": str(entry)})
    singular = stage2_full.get("decision_adjustment")
    if isinstance(singular, dict) and singular:
        cleaned = sanitize_json_value(singular)
        if cleaned not in out:
            out.append(cleaned)
    elif isinstance(singular, str) and singular.strip():
        out.append({"summary": singular.strip()})
    return out


def extract_bar_seq_markers(
    *,
    frame: Any = None,
    kline_data: list[dict[str, Any]] | None = None,
    max_seq: int = 20,
) -> list[dict[str, Any]]:
    """Build ascending ``K1-K20`` bar sequence marker items from *frame* or *kline_data*."""
    items: list[dict[str, Any]] = []
    seen_seqs: set[int] = set()

    bars = getattr(frame, "bars", None) if frame is not None else None
    if bars:
        for bar in bars:
            seq = _clean_int(getattr(bar, "seq", None))
            if seq is None or seq < 1 or seq > max_seq or seq in seen_seqs:
                continue
            ts_ms = ts_open_to_ms(getattr(bar, "ts_open", 0))
            seen_seqs.add(seq)
            items.append({"seq": seq, "time": int(ts_ms // 1000), "label": f"K{seq}"})
    elif kline_data:
        for idx, row in enumerate(kline_data):
            if not isinstance(row, dict):
                continue
            seq = _clean_int(row.get("seq")) or (idx + 1)
            if seq < 1 or seq > max_seq or seq in seen_seqs:
                continue
            ts_raw = row.get("ts_open", row.get("time"))
            if ts_raw is None:
                continue
            ts_ms = ts_open_to_ms(ts_raw)
            seen_seqs.add(seq)
            items.append({"seq": seq, "time": int(ts_ms // 1000), "label": f"K{seq}"})

    items.sort(key=lambda it: (it["time"], -it["seq"]))
    return items


def _build_price_lines(
    chart_decision: dict[str, Any] | None,
    *,
    include_trade_lines: bool,
    continuity: bool = False,
    fast_hint: bool = False,
) -> list[dict[str, Any]]:
    if not include_trade_lines or not isinstance(chart_decision, dict):
        return []

    order_dir = chart_decision.get("order_direction")
    order_dir_str = str(order_dir).strip() if order_dir else None
    suffix = " (延续)" if continuity else (" (参考)" if fast_hint else "")

    specs: tuple[tuple[OverlayLevelKind, str, str], ...] = (
        ("entry", "entry_price", f"入场{suffix}"),
        ("stop_loss", "stop_loss_price", f"止损{suffix}"),
        ("tp1", "take_profit_price", f"TP1{suffix}"),
        ("tp2", "take_profit_price_2", f"TP2{suffix}"),
    )
    lines: list[dict[str, Any]] = []
    for kind, key, label in specs:
        price = clean_float(chart_decision.get(key))
        if price is None:
            continue
        lines.append(
            {
                "id": kind,
                "kind": kind,
                "price": price,
                "label": label,
                "order_direction": order_dir_str,
                "continuity": continuity,
            }
        )
    return lines


def _serialize_zones(levels: Any) -> list[dict[str, Any]]:
    zones: list[dict[str, Any]] = []
    if not levels:
        return zones
    for idx, lvl in enumerate(levels):
        kind_raw = str(getattr(lvl, "kind", "") or "").strip().lower()
        if kind_raw not in ("support", "resistance"):
            continue
        low = clean_float(getattr(lvl, "low", None))
        high = clean_float(getattr(lvl, "high", None))
        if low is None or high is None:
            continue
        lo, hi = (low, high) if low <= high else (high, low)
        label = str(getattr(lvl, "label", "") or "").strip() or (
            "支撑" if kind_raw == "support" else "阻力"
        )
        zones.append(
            {
                "id": f"{kind_raw}_{idx}",
                "kind": kind_raw,
                "low": lo,
                "high": hi,
                "price": round((lo + hi) / 2.0, 6),
                "is_zone": abs(hi - lo) > 1e-9,
                "label": label,
            }
        )
    return zones


def project_trace_timeline(
    *,
    gate_trace: list[dict[str, Any]] | None,
    decision_trace: list[dict[str, Any]] | None,
    terminal: dict[str, Any] | None,
    gate_result: str | None = None,
    gate_shortcircuited: bool = False,
    decision_adjustments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build collapsible ``§1-§14`` trace timeline items and section groups."""
    try:
        tree = load_decision_tree()
    except Exception:
        tree = {"node_index": {}, "sections": []}

    node_index: dict[str, dict[str, Any]] = tree.get("node_index", {})
    section_titles: dict[int, str] = {}
    for sec in tree.get("sections", []):
        sid = _clean_int(sec.get("id"))
        if sid is not None:
            section_titles[sid] = str(sec.get("title") or "").strip()

    term_dict = terminal if isinstance(terminal, dict) else {}
    term_node_id = str(term_dict.get("node_id") or "").strip()
    term_outcome = _normalize_terminal_outcome(term_dict.get("outcome"))
    term_label = str(term_dict.get("label") or "").strip()

    merged = merge_traces(gate_trace, decision_trace)
    nodes: list[dict[str, Any]] = []
    override_count = 0
    program_count = 0

    for step, item in enumerate(merged, start=1):
        nid = str(item.get("node_id") or "").strip()
        phase: TracePhase = "gate" if item.get("phase") == "gate" else "decision"
        sec_num = _section_number(nid)
        tree_entry = node_index.get(nid, {})
        sec_title = (
            str(item.get("section") or "").strip()
            or str(tree_entry.get("section_title") or "").strip()
            or section_titles.get(sec_num, "")
        )
        question = plain_trace_question(item)
        if not question or question == nid:
            question = node_label(nid, tree)

        source, program_adjudicated, is_override = _classify_trace_source(item)
        if program_adjudicated:
            program_count += 1
        if is_override:
            override_count += 1

        is_terminal = bool(term_node_id and nid == term_node_id)
        if (
            is_terminal
            and not gate_shortcircuited
            and phase == "gate"
            and decision_trace
            and any(
                str(d.get("node_id") or "").strip() == term_node_id
                for d in decision_trace
                if isinstance(d, dict)
            )
        ):
            # Prefer matching the Stage 2 decision node when the same id appears in both phases.
            is_terminal = False

        answer_raw = str(item.get("answer") or "").strip()
        answer_display = format_trace_answer(item) or answer_raw
        branch_raw = item.get("branch")
        branch = str(branch_raw).strip() if branch_raw is not None and str(branch_raw).strip() else None

        nodes.append(
            {
                "step": step,
                "phase": phase,
                "node_id": nid,
                "section_num": sec_num,
                "section_label": f"§{sec_num}" if sec_num > 0 else "§0",
                "section_title": sec_title,
                "question": question,
                "answer": answer_raw,
                "answer_display": answer_display,
                "branch": branch,
                "bar_range": normalize_bar_range(item),
                "reason": str(item.get("reason") or "").strip(),
                "skipped": bool(item.get("skipped")),
                "source": source,
                "program_adjudicated": program_adjudicated,
                "is_program_override": is_override,
                "overridden_by_ai": bool(item.get("overridden_by_ai")),
                "program_answer": (
                    str(item["program_answer"]).strip()
                    if item.get("program_answer") is not None
                    else None
                ),
                "program_branch": (
                    str(item["program_branch"]).strip()
                    if item.get("program_branch") is not None
                    else None
                ),
                "override_reason": (
                    str(item["override_reason"]).strip()
                    if item.get("override_reason")
                    else None
                ),
                "is_terminal": is_terminal,
            }
        )

    # Group into collapsible §1-§14 sections preserving natural walk / section order.
    sections_map: dict[int, dict[str, Any]] = {}
    section_order: list[int] = []
    for node in nodes:
        snum = int(node["section_num"])
        if snum not in sections_map:
            section_order.append(snum)
            sections_map[snum] = {
                "section_num": snum,
                "section_label": f"§{snum}" if snum > 0 else "§0",
                "title": node["section_title"] or section_titles.get(snum, f"章节 {snum}"),
                "phase": node["phase"],
                "node_count": 0,
                "program_count": 0,
                "override_count": 0,
                "has_terminal": False,
                "nodes": [],
            }
        bucket = sections_map[snum]
        bucket["nodes"].append(node)
        bucket["node_count"] += 1
        if node["program_adjudicated"]:
            bucket["program_count"] += 1
        if node["is_program_override"]:
            bucket["override_count"] += 1
        if node["is_terminal"]:
            bucket["has_terminal"] = True

    section_order.sort()
    sections = [sections_map[snum] for snum in section_order]

    terminal_view: dict[str, Any] | None = None
    if term_node_id or term_label or term_dict:
        terminal_view = {
            "node_id": term_node_id,
            "outcome": term_outcome,
            "outcome_label": _OUTCOME_ZH.get(term_outcome, term_outcome),
            "label": term_label,
        }

    return {
        "gate_result": str(gate_result).strip() if gate_result else None,
        "gate_shortcircuited": bool(gate_shortcircuited),
        "total_nodes": len(nodes),
        "program_count": program_count,
        "override_count": override_count,
        "terminal": terminal_view,
        "decision_adjustments": list(decision_adjustments or []),
        "nodes": nodes,
        "sections": sections,
    }


def _build_usage_payload(
    *,
    usage_total: dict[str, Any] | None,
    cache_hits: Mapping[Literal["stage1", "stage2"], float],
    token_display: dict[str, Any] | None,
) -> dict[str, Any]:
    raw = usage_total if isinstance(usage_total, dict) else {}
    prompt_tokens = _clean_int(raw.get("prompt_tokens")) or 0
    cached_tokens = _clean_int(raw.get("cached_prompt_tokens")) or 0
    completion_tokens = _clean_int(raw.get("completion_tokens")) or 0
    total_tokens = _clean_int(raw.get("total_tokens")) or (prompt_tokens + completion_tokens)
    hit_rate = round((cached_tokens / prompt_tokens) * 100.0, 1) if prompt_tokens > 0 else 0.0

    context_used = (
        _clean_int(token_display.get("context_used")) if isinstance(token_display, dict) else None
    ) or total_tokens
    context_window = (
        _clean_int(token_display.get("context_window"))
        if isinstance(token_display, dict)
        else None
    )

    s1_hit = clean_float(cache_hits.get("stage1"))
    s2_hit = clean_float(cache_hits.get("stage2"))

    return {
        "prompt_tokens": prompt_tokens,
        "cached_prompt_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cache_hit_rate_pct": hit_rate,
        "stage1_cache_hit_pct": round(s1_hit, 1) if s1_hit is not None else None,
        "stage2_cache_hit_pct": round(s2_hit, 1) if s2_hit is not None else None,
        "context_used": context_used,
        "context_window": context_window,
        "cost_cny": None,
    }


def _resolve_kronos_projection(
    kronos_forecast: KronosForecastResult | Mapping[str, Any] | None,
    *,
    actionable: bool,
    order_direction: str | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Serialize optional Kronos forecast and compute deterministic PA-vs-Kronos alignment."""
    if kronos_forecast is None:
        return None, None
    if isinstance(kronos_forecast, KronosForecastResult):
        forecast_dict: dict[str, Any] = kronos_forecast.model_dump(mode="json")
    elif isinstance(kronos_forecast, Mapping):
        forecast_dict = dict(kronos_forecast)
    else:
        return None, None

    summary = forecast_dict.get("summary")
    raw_bias = (
        str(summary.get("bias") or "").strip().lower()
        if isinstance(summary, Mapping)
        else ""
    )
    kronos_bias: KronosBias
    if raw_bias == "bullish":
        kronos_bias = "bullish"
    elif raw_bias == "bearish":
        kronos_bias = "bearish"
    else:
        kronos_bias = "neutral"

    pa_dir_input = order_direction if actionable else None
    alignment = compute_kronos_alignment(pa_dir_input, kronos_bias)
    return forecast_dict, alignment.model_dump(mode="json")


def project_analysis_record(
    record: Any,
    *,
    settings: Any = None,
    frame: Any = None,
    previous_record: Any = None,
    long_only: bool = False,
    secrets: tuple[str, ...] = (),
    projection: AnalysisResultProjection | None = None,
    kronos_forecast: KronosForecastResult | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Project a two-stage ``AnalysisRecord`` into a JSON-serializable Web payload."""
    resolved_projection = projection or project_analysis_result(
        record,
        settings=settings,
        frame=frame,
        previous_record=previous_record,
    )

    stage1 = resolved_projection.stage1_diagnosis or {}
    stage2_full = resolved_projection.stage2_full
    decision_inner = dict(resolved_projection.decision_inner or {})
    chart_decision = (
        dict(resolved_projection.chart_decision) if resolved_projection.chart_decision else None
    )

    diag_src: dict[str, Any] = {}
    if isinstance(stage2_full, dict) and isinstance(stage2_full.get("diagnosis_summary"), dict):
        diag_src.update(stage2_full["diagnosis_summary"])
    for k, v in stage1.items():
        diag_src.setdefault(k, v)

    direction = str(diag_src.get("direction") or "").strip().lower()
    cycle_pos = str(diag_src.get("cycle_position") or "").strip().lower()
    alt_cycle = str(diag_src.get("alternative_cycle_position") or "").strip().lower() or None
    market_phase = str(diag_src.get("market_phase") or "").strip().lower()

    cycle_label = format_cycle_with_direction(cycle_pos, direction) if cycle_pos else "—"
    if alt_cycle:
        cycle_label = f"{cycle_label} (备选 {format_cycle_position(alt_cycle)})"
    trend_label = format_trend_label(direction, cycle_pos) if (direction or cycle_pos) else "—"
    phase_label = _MARKET_PHASE_ZH.get(market_phase, market_phase or "—")

    raw_order_type = str(decision_inner.get("order_type") or "不下单").strip() or "不下单"
    raw_order_dir_val = decision_inner.get("order_direction")
    raw_order_dir = (
        str(raw_order_dir_val).strip()
        if raw_order_dir_val is not None and str(raw_order_dir_val).strip()
        else None
    )

    stance: DecisionStance = normalize_stance(resolved_projection.decision_stance)
    order_type = raw_order_type
    order_direction = raw_order_dir
    reasoning = str(
        decision_inner.get("reasoning") or decision_inner.get("brief_reasoning") or ""
    ).strip()

    # Respect confidence_threshold from settings (matching DecisionPanel)
    conf_threshold = 0
    if settings is not None:
        general = getattr(settings, "general", None)
        conf_threshold = int(getattr(general, "decision_confidence_threshold", 0) or 0)
    trade_conf = _clean_score_100(decision_inner.get("trade_confidence"))
    diag_conf = _clean_score_100(
        decision_inner.get("diagnosis_confidence", stage1.get("diagnosis_confidence"))
    )

    confidence_suppressed = False
    if (
        conf_threshold > 0
        and is_actionable_order_type(order_type)
        and (trade_conf is None or trade_conf < conf_threshold)
    ):
        confidence_suppressed = True
        order_type = "不下单"
        prefix = (
            f"有入场机会, 但置信度 {trade_conf if trade_conf is not None else '—'} "
            f"低于阈值 {conf_threshold}, 本次按观望显示。"
        )
        reasoning = f"{prefix}\n\n{reasoning}" if reasoning else prefix

    # Enforce long_only guard at Web presentation layer without mutating persisted AnalysisRecord,
    # while also honoring persisted long_only_suppressed metadata on /history replay.
    persisted_long_only = bool(
        decision_inner.get("long_only_suppressed")
        or (isinstance(stage2_full, dict) and stage2_full.get("long_only_suppressed"))
    )
    persisted_long_only_note = (
        str(
            decision_inner.get("long_only_note")
            or decision_inner.get("no_order_reason")
            or (stage2_full.get("long_only_note") if isinstance(stage2_full, dict) else "")
            or ""
        ).strip()
        or None
    )
    long_only_suppressed = persisted_long_only
    long_only_note: str | None = (
        (persisted_long_only_note or LONG_ONLY_SUPPRESSION_NOTE)
        if persisted_long_only
        else None
    )
    if persisted_long_only:
        order_type = "不下单"
    elif long_only and is_short_order_decision(order_type, order_direction):
        long_only_suppressed = True
        long_only_note = LONG_ONLY_SUPPRESSION_NOTE
        order_type = "不下单"
        reasoning = f"{long_only_note}\n\n{reasoning}" if reasoning else long_only_note

    actionable = is_actionable_order_type(order_type) and not long_only_suppressed
    continuity_active = bool(
        chart_decision
        and chart_decision.get("chart_overlay_active")
        and not long_only_suppressed
        and not (
            long_only
            and str(chart_decision.get("order_direction") or "").strip() == "做空"
        )
    )

    entry_price = clean_float(decision_inner.get("entry_price"))
    stop_loss_price = clean_float(decision_inner.get("stop_loss_price"))
    tp1_price = clean_float(decision_inner.get("take_profit_price"))
    tp2_price = clean_float(decision_inner.get("take_profit_price_2"))

    rr_info = compute_risk_reward(entry_price, tp1_price, stop_loss_price, order_direction)
    tp2_rr_info = compute_risk_reward(entry_price, tp2_price, stop_loss_price, order_direction)
    win_rate_int = _clean_score_100(decision_inner.get("estimated_win_rate"))
    win_rate_text = format_estimated_win_rate(decision_inner)

    risk_val = clean_float(rr_info["risk"]) if rr_info else None
    reward_val = clean_float(rr_info["reward"]) if rr_info else None
    rr_ratio = round(float(rr_info["ratio"]), 3) if rr_info else None
    rr_text = str(rr_info["ratio_text"]) if rr_info else None
    tp2_rr_ratio = round(float(tp2_rr_info["ratio"]), 3) if tp2_rr_info else None

    trader_eq_ok: bool | None = None
    if win_rate_int is not None and risk_val is not None and reward_val is not None:
        trader_eq_ok = passes_trader_equation(win_rate_int, risk_val, reward_val)

    adjustments = _collect_decision_adjustments(stage2_full)
    decision_view: dict[str, Any] | None = None
    if resolved_projection.has_decision or stage1:
        decision_view = {
            "mode": "two_stage",
            "has_decision": resolved_projection.has_decision,
            "actionable": actionable,
            "order_type": order_type,
            "order_direction": order_direction,
            "order_badge_text": f"决策: {order_type}",
            "decision_stance": stance,
            "decision_stance_label": stance_label_zh(stance),
            "market_cycle": cycle_pos,
            "market_cycle_label": cycle_label,
            "direction": direction,
            "trend_label": trend_label,
            "market_phase": market_phase,
            "market_phase_label": phase_label,
            "next_cycle_label": resolved_projection.summary_metrics.get("下一个市场周期", "—"),
            "summary_metrics": dict(resolved_projection.summary_metrics),
            "diagnosis_confidence": diag_conf,
            "diagnosis_confidence_reasoning": str(
                decision_inner.get("diagnosis_confidence_reasoning") or ""
            ).strip(),
            "trade_confidence": trade_conf,
            "trade_confidence_reasoning": str(
                decision_inner.get("trade_confidence_reasoning") or ""
            ).strip(),
            "entry_price": entry_price,
            "stop_loss_price": stop_loss_price,
            "take_profit_price": tp1_price,
            "take_profit_price_2": tp2_price,
            "risk": round(risk_val, 6) if risk_val is not None else None,
            "reward": round(reward_val, 6) if reward_val is not None else None,
            "risk_reward_ratio": rr_ratio,
            "risk_reward_text": rr_text,
            "tp2_risk_reward_ratio": tp2_rr_ratio,
            "trader_equation_passed": trader_eq_ok,
            "estimated_win_rate": win_rate_int,
            "estimated_win_rate_text": win_rate_text,
            "estimated_win_rate_reasoning": str(
                decision_inner.get("estimated_win_rate_reasoning") or ""
            ).strip(),
            "reasoning": reasoning,
            "key_factors": _str_list(
                decision_inner.get("key_factors") or diag_src.get("key_signals")
            ),
            "watch_points": _str_list(decision_inner.get("watch_points")),
            "invalidation_condition": (
                str(decision_inner["invalidation_condition"]).strip()
                if decision_inner.get("invalidation_condition")
                else None
            ),
            "risk_assessment": str(decision_inner.get("risk_assessment") or "").strip(),
            "next_cycle_prediction": sanitize_json_value(decision_inner.get("next_cycle_prediction")),
            "next_bar_prediction": sanitize_json_value(decision_inner.get("next_bar_prediction")),
            "chart_overlay_active": continuity_active,
            "confidence_suppressed": confidence_suppressed,
            "long_only_suppressed": long_only_suppressed,
            "long_only_note": long_only_note,
            "gate_result": str(stage1.get("gate_result") or "").strip() or None,
            "gate_shortcircuited": bool(stage2_full and stage2_full.get("gate_shortcircuited")),
            "decision_adjustments": adjustments,
            "setup_type": None,
            "fast_action": None,
            "fast_action_label": None,
            "fast_score": None,
        }

    sr_levels = resolved_projection.support_resistance_levels
    if not sr_levels and stage1:
        try:
            sr_levels = tuple(chart_levels_from_stage1_diagnosis(stage1))
        except Exception:
            sr_levels = ()

    include_lines = (actionable or continuity_active) and not long_only_suppressed
    price_lines = _build_price_lines(
        chart_decision if include_lines else None,
        include_trade_lines=include_lines,
        continuity=continuity_active,
    )
    zones = _serialize_zones(sr_levels)
    bar_seq_markers = extract_bar_seq_markers(
        frame=frame,
        kline_data=getattr(record, "kline_data", None),
        max_seq=20,
    )

    trace_kwargs = resolved_projection.decision_trace_kwargs or {
        "gate_trace": stage1.get("gate_trace"),
        "decision_trace": stage2_full.get("decision_trace") if isinstance(stage2_full, dict) else None,
        "terminal": stage2_full.get("terminal") if isinstance(stage2_full, dict) else None,
        "gate_result": stage1.get("gate_result"),
        "gate_shortcircuited": bool(stage2_full and stage2_full.get("gate_shortcircuited")),
    }
    trace = project_trace_timeline(
        gate_trace=trace_kwargs.get("gate_trace"),
        decision_trace=trace_kwargs.get("decision_trace"),
        terminal=trace_kwargs.get("terminal"),
        gate_result=trace_kwargs.get("gate_result"),
        gate_shortcircuited=bool(trace_kwargs.get("gate_shortcircuited")),
        decision_adjustments=adjustments,
    )

    usage = _build_usage_payload(
        usage_total=getattr(record, "usage_total", None),
        cache_hits=resolved_projection.cache_hits,
        token_display=resolved_projection.token_display,
    )

    strategy_files_used = list(getattr(record, "strategy_files_used", None) or [])
    prompt_files = {
        "stage1_files": list(resolved_projection.prompt_files.stage1_files),
        "stage2_files": list(resolved_projection.prompt_files.stage2_files),
        "strategy_files_used": strategy_files_used,
        "experience_count": resolved_projection.prompt_files.experience_count,
    }

    stream_stages = [
        {
            "stage": "stage1" if "一" in s.title or idx == 0 else "stage2",
            "title": s.title,
            "reasoning": sanitize_error_text(s.reasoning, secrets=secrets),
            "content_json": sanitize_error_text(s.content_json, secrets=secrets),
        }
        for idx, s in enumerate(resolved_projection.stream_stage_results)
    ]

    exception_view: dict[str, Any] | None = None
    if resolved_projection.exception_dialog is not None:
        ed = resolved_projection.exception_dialog
        exception_view = {
            "title": sanitize_error_text(ed.title, secrets=secrets),
            "headline": sanitize_error_text(ed.headline, secrets=secrets),
            "detail": sanitize_error_text(ed.detail, secrets=secrets),
            "status_message": (
                sanitize_error_text(ed.status_message, secrets=secrets)
                if ed.status_message
                else None
            ),
            "is_truncation_hint": ed.is_truncation_hint,
            "truncation_key": ed.truncation_key,
            "debug_bundle": sanitize_error_text(ed.debug_bundle, secrets=secrets),
        }

    meta = getattr(record, "meta", None)
    record_id = getattr(record, "record_id", None)

    effective_kronos = (
        kronos_forecast
        if kronos_forecast is not None
        else getattr(record, "kronos_forecast", None)
    )
    kronos_forecast_dict, kronos_alignment_dict = _resolve_kronos_projection(
        effective_kronos,
        actionable=actionable,
        order_direction=order_direction,
    )

    return sanitize_json_value(
        {
            "mode": "two_stage",
            "record_id": str(record_id) if record_id else None,
            "symbol": str(getattr(meta, "symbol", "") or ""),
            "timeframe": str(getattr(meta, "timeframe", "") or ""),
            "bar_count": _clean_int(getattr(meta, "bar_count", None)) or 0,
            "timestamp_local_iso": str(getattr(meta, "timestamp_local_iso", "") or ""),
            "timestamp_local_ms": _clean_int(getattr(meta, "timestamp_local_ms", None)) or 0,
            "decision_stance": stance,
            "long_only": bool(long_only),
            "decision": decision_view,
            "chart_overlays": {
                "price_lines": price_lines,
                "zones": zones,
                "bar_seq_markers": bar_seq_markers,
            },
            "trace": trace,
            "usage": usage,
            "prompt_files": prompt_files,
            "stream_stages": stream_stages,
            "exception": exception_view,
            "kronos_forecast": kronos_forecast_dict,
            "kronos_alignment": kronos_alignment_dict,
        }
    )


def project_fast_scan_result(
    fast_result: FastScanResult,
    *,
    frame: Any = None,
    decision_stance: str | None = None,
    long_only: bool = True,
    reasoning: str = "",
    raw_content: str = "",
    secrets: tuple[str, ...] = (),
    kronos_forecast: KronosForecastResult | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Project a single-stage ``FastScanResult`` into the unified Web analysis payload."""
    stance = normalize_stance(decision_stance)
    cycle_pos = str(fast_result.cycle_position or "unknown").strip().lower()
    direction = str(fast_result.direction or "neutral").strip().lower()
    cycle_label = format_cycle_with_direction(cycle_pos, direction)
    trend_label = format_trend_label(direction, cycle_pos)

    entry_price = clean_float(fast_result.entry_hint)
    stop_loss_price = clean_float(fast_result.stop_hint)
    tp1_price = clean_float(fast_result.tp1_hint)
    order_dir = fast_result.order_direction

    has_three_prices = (
        entry_price is not None
        and stop_loss_price is not None
        and tp1_price is not None
        and order_dir in ("做多", "做空")
    )
    actionable = fast_result.action == "deep_dive" and has_three_prices and not fast_result.error

    if actionable:
        order_type = "限价单"
        badge = "快扫候选: 限价单"
    elif fast_result.action == "deep_dive":
        order_type = "不下单"
        badge = "快扫建议: 深度精析"
    elif fast_result.action == "watch":
        order_type = "不下单"
        badge = "快扫建议: 观察等待"
    else:
        order_type = "不下单"
        badge = "快扫建议: 跳过"

    rr_info = compute_risk_reward(entry_price, tp1_price, stop_loss_price, order_dir)
    risk_val = clean_float(rr_info["risk"]) if rr_info else None
    reward_val = clean_float(rr_info["reward"]) if rr_info else None
    rr_ratio = round(float(rr_info["ratio"]), 3) if rr_info else None
    rr_text = str(rr_info["ratio_text"]) if rr_info else None

    chart_decision = (
        {
            "order_direction": order_dir,
            "entry_price": entry_price,
            "stop_loss_price": stop_loss_price,
            "take_profit_price": tp1_price,
        }
        if has_three_prices and fast_result.action != "skip"
        else None
    )
    price_lines = _build_price_lines(
        chart_decision,
        include_trade_lines=chart_decision is not None,
        fast_hint=True,
    )
    bar_seq_markers = extract_bar_seq_markers(frame=frame, max_seq=20)

    prompt_tokens = int(fast_result.prompt_tokens or 0)
    cached_tokens = int(fast_result.cached_prompt_tokens or 0)
    completion_tokens = int(fast_result.completion_tokens or 0)
    total_tokens = prompt_tokens + completion_tokens
    hit_rate = round((cached_tokens / prompt_tokens) * 100.0, 1) if prompt_tokens > 0 else 0.0

    term_outcome: TerminalOutcome = (
        "proceed"
        if fast_result.action == "deep_dive"
        else ("wait" if fast_result.action == "watch" else "reject")
    )
    action_label = _FAST_ACTION_LABELS.get(fast_result.action, fast_result.action)

    exception_view: dict[str, Any] | None = None
    if fast_result.error:
        clean_err = sanitize_error_text(fast_result.error, secrets=secrets)
        exception_view = {
            "title": "单阶段极速分析失败",
            "headline": "极速筛查返回错误",
            "detail": clean_err,
            "status_message": clean_err,
            "is_truncation_hint": False,
            "truncation_key": None,
            "debug_bundle": clean_err,
        }

    decision_view: dict[str, Any] = {
        "mode": "fast",
        "has_decision": not bool(fast_result.error),
        "actionable": actionable,
        "order_type": order_type,
        "order_direction": order_dir,
        "order_badge_text": badge,
        "decision_stance": stance,
        "decision_stance_label": stance_label_zh(stance),
        "market_cycle": cycle_pos,
        "market_cycle_label": cycle_label,
        "direction": direction,
        "trend_label": trend_label,
        "market_phase": "",
        "market_phase_label": "—",
        "next_cycle_label": "—",
        "summary_metrics": {
            "当前趋势": trend_label,
            "当前市场周期": cycle_label,
            "下一个市场周期": "—",
            "支撑区": "—",
            "阻力区": "—",
        },
        "diagnosis_confidence": fast_result.score,
        "diagnosis_confidence_reasoning": "",
        "trade_confidence": fast_result.score,
        "trade_confidence_reasoning": f"快扫综合评分 {fast_result.score}/100 · {action_label}",
        "entry_price": entry_price,
        "stop_loss_price": stop_loss_price,
        "take_profit_price": tp1_price,
        "take_profit_price_2": None,
        "risk": round(risk_val, 6) if risk_val is not None else None,
        "reward": round(reward_val, 6) if reward_val is not None else None,
        "risk_reward_ratio": rr_ratio,
        "risk_reward_text": rr_text,
        "tp2_risk_reward_ratio": None,
        "trader_equation_passed": None,
        "estimated_win_rate": None,
        "estimated_win_rate_text": None,
        "estimated_win_rate_reasoning": "",
        "reasoning": fast_result.summary,
        "key_factors": list(fast_result.key_signals),
        "watch_points": (
            ["单阶段极速模式仅输出候选参考价, 建议切换两阶段精析确认完整 §1-§14 规则"]
            if fast_result.action == "deep_dive"
            else []
        ),
        "invalidation_condition": None,
        "risk_assessment": "",
        "next_cycle_prediction": None,
        "next_bar_prediction": None,
        "chart_overlay_active": False,
        "confidence_suppressed": False,
        "long_only_suppressed": False,
        "long_only_note": None,
        "gate_result": None,
        "gate_shortcircuited": False,
        "decision_adjustments": [],
        "setup_type": fast_result.setup_type,
        "fast_action": fast_result.action,
        "fast_action_label": action_label,
        "fast_score": fast_result.score,
    }

    stream_stages = [
        {
            "stage": "stage1",
            "title": "单阶段极速筛查",
            "reasoning": sanitize_error_text(reasoning, secrets=secrets),
            "content_json": sanitize_error_text(raw_content, secrets=secrets),
        }
    ]

    kronos_forecast_dict, kronos_alignment_dict = _resolve_kronos_projection(
        kronos_forecast,
        actionable=actionable,
        order_direction=order_dir,
    )

    bar_count = len(getattr(frame, "bars", ()) or ())
    return sanitize_json_value(
        {
            "mode": "fast",
            "record_id": None,
            "symbol": fast_result.symbol,
            "timeframe": fast_result.timeframe,
            "bar_count": bar_count,
            "timestamp_local_iso": "",
            "timestamp_local_ms": int(fast_result.last_bar_ts_ms or 0),
            "decision_stance": stance,
            "long_only": bool(long_only),
            "decision": decision_view,
            "chart_overlays": {
                "price_lines": price_lines,
                "zones": [],
                "bar_seq_markers": bar_seq_markers,
            },
            "trace": {
                "gate_result": None,
                "gate_shortcircuited": False,
                "total_nodes": 0,
                "program_count": 0,
                "override_count": 0,
                "terminal": {
                    "node_id": "FAST",
                    "outcome": term_outcome,
                    "outcome_label": action_label,
                    "label": fast_result.summary or action_label,
                },
                "decision_adjustments": [],
                "nodes": [],
                "sections": [],
            },
            "usage": {
                "prompt_tokens": prompt_tokens,
                "cached_prompt_tokens": cached_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "cache_hit_rate_pct": hit_rate,
                "stage1_cache_hit_pct": hit_rate if prompt_tokens > 0 else None,
                "stage2_cache_hit_pct": None,
                "context_used": total_tokens,
                "context_window": None,
                "cost_cny": round(float(fast_result.cost_cny or 0.0), 6),
            },
            "prompt_files": {
                "stage1_files": ["FAST_SCAN_SYSTEM_PROMPT"],
                "stage2_files": [],
                "strategy_files_used": [],
                "experience_count": 0,
            },
            "stream_stages": stream_stages,
            "exception": exception_view,
            "kronos_forecast": kronos_forecast_dict,
            "kronos_alignment": kronos_alignment_dict,
        }
    )
