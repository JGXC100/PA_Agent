"""Pure Phase-2 canonical normalization for Stage 1 (Market Diagnosis)."""
from __future__ import annotations

import copy
import logging
import re
from collections.abc import Mapping
from typing import Any

from pa_agent.ai.adjudicator._aliases import (
    BAR_BY_BAR_TARGET_COUNT,
    CYCLE_POSITIONS,
    GATE_12_GENERIC_BRANCHES,
    GATE_END_NODE_IDS,
    GATE_RESULT_ANSWER_ALIASES,
    PATTERN_MISPLACED_AS_CYCLE,
    PROCEED_FINAL_TOKENS,
    STRATEGY_FILE_ALIASES,
    TRANSITION_RISK_ALIASES,
    TRAPPED_SIDES,
    normalize_bar_role,
    normalize_bar_type,
    normalize_context_effect,
    normalize_cycle_branch,
    normalize_direction_branch,
    normalize_signal_bar_quality,
    strip_enum_suffix,
)
from pa_agent.ai.adjudicator._trace_common import (
    canonical_tree_questions,
    max_bar_seq_from_frame,
    normalize_trace_list,
    parse_k_seq,
)
from pa_agent.ai.adjudicator._types import NormalizeResult, Stage1Request
from pa_agent.ai.pattern_routing import ensure_detected_patterns_coherent

logger = logging.getLogger(__name__)

_PROG_REF_BLOCK_RE = re.compile(r"【程序参考数据（[^】]*）：.*?】", re.DOTALL)
_SCALE_CONFLICT_CONF_CAP = 55

_OPPOSITE_BAR_TYPES: frozenset[tuple[str, str]] = frozenset(
    {
        ("trend_bull", "trend_bear"),
        ("trend_bear", "trend_bull"),
        ("outside_bull", "outside_bear"),
        ("outside_bear", "outside_bull"),
    }
)

_INCREMENTAL_TRACKED_FIELDS: tuple[str, ...] = (
    "cycle_position",
    "alternative_cycle_position",
    "direction",
    "diagnosis_confidence",
    "market_phase",
    "transition_risk",
    "gate_result",
    "entry_setup",
    "spike_stage",
    "support_levels",
    "resistance_levels",
)


def _unwrap_stage1_diagnosis(out: dict[str, Any], repairs: list[str]) -> dict[str, Any]:
    """Unwrap nested ``{"stage1_diagnosis": {...}}`` envelope while preserving top-level delta."""
    if "stage1_diagnosis" in out and isinstance(out["stage1_diagnosis"], dict):
        inner = out["stage1_diagnosis"]
        if "cycle_position" in inner and "cycle_position" not in out:
            delta_top = out.get("incremental_delta")
            out = inner
            if delta_top is not None and "incremental_delta" not in out:
                out["incremental_delta"] = delta_top
            repairs.append("unwrapped_stage1_diagnosis")
            logger.debug("Unwrapped stage1_diagnosis nested wrapper")
    return out


def _rescue_pattern_from_cycle_position(
    out: dict[str, Any], repairs: list[str]
) -> bool:
    """Rescue pattern tags misplaced in cycle_position into detected_patterns."""
    cp = str(out.get("cycle_position", "") or "").strip().lower()
    if cp in CYCLE_POSITIONS:
        return False

    entry = PATTERN_MISPLACED_AS_CYCLE.get(cp)
    if entry is None:
        return False

    pattern_tag, fallback_cp = entry
    patterns: list[str] = list(out.get("detected_patterns") or [])
    if pattern_tag not in patterns:
        patterns.insert(0, pattern_tag)
        out["detected_patterns"] = patterns

    logger.warning(
        "cycle_position %r is a pattern name, not a market state — "
        "rescued tag %r into detected_patterns and replaced cycle_position with %r",
        cp,
        pattern_tag,
        fallback_cp,
    )
    out["cycle_position"] = fallback_cp
    repairs.append(f"rescued_cycle_pattern:{cp}->{fallback_cp}")
    return True


def _normalize_strategy_file_names(files: Any) -> list[str]:
    if not isinstance(files, list):
        return []
    out: list[str] = []
    for item in files:
        if not isinstance(item, str):
            continue
        name = STRATEGY_FILE_ALIASES.get(item.strip(), item.strip())
        if name and name not in out:
            out.append(name)
    return out


def _normalize_strategy_files(out: dict[str, Any], repairs: list[str]) -> None:
    if "strategy_files_needed" not in out or out.get("strategy_files_needed") is None:
        alt = out.pop("recommended_strategy_files", None)
        if alt is not None:
            out["strategy_files_needed"] = _normalize_strategy_file_names(alt)
            repairs.append("mapped_recommended_strategy_files")
            logger.debug("Mapped recommended_strategy_files -> strategy_files_needed")
        elif out.get("cycle_position") and out.get("direction"):
            try:
                from pa_agent.ai.router import route_strategy_files

                out["strategy_files_needed"] = route_strategy_files(out)
                repairs.append("routed_strategy_files")
                logger.debug("Filled strategy_files_needed from router")
            except Exception as exc:  # noqa: BLE001
                logger.debug("router fallback for strategy_files_needed failed: %s", exc)
                out.setdefault("strategy_files_needed", [])
    else:
        raw_files = out.get("strategy_files_needed")
        normalized = _normalize_strategy_file_names(raw_files)
        if normalized != raw_files:
            repairs.append("normalized_strategy_file_aliases")
        out["strategy_files_needed"] = normalized


def _derive_climax_risk(out: dict[str, Any]) -> None:
    if out.get("climax_risk"):
        return
    patterns = out.get("detected_patterns") or []
    if isinstance(patterns, list):
        if "climax_triggered" in patterns:
            out["climax_risk"] = "triggered"
            return
        if "climax_warning" in patterns:
            out["climax_risk"] = "warning"
            return
    out["climax_risk"] = "none"


def _hoist_bar_by_bar_summary(out: dict[str, Any], repairs: list[str]) -> None:
    """Move bar_by_bar_summary from bar_analysis to root when the model nests it."""
    root = out.get("bar_by_bar_summary")
    if isinstance(root, list) and root:
        return
    ba = out.get("bar_analysis")
    if not isinstance(ba, dict):
        return
    nested = ba.get("bar_by_bar_summary")
    if not isinstance(nested, list) or not nested:
        return
    out["bar_by_bar_summary"] = nested
    ba.pop("bar_by_bar_summary", None)
    repairs.append("hoisted_bar_by_bar_summary")
    logger.debug(
        "Hoisted bar_by_bar_summary from bar_analysis to root (%s items)", len(nested)
    )


def _normalize_bar_by_bar_roles(out: dict[str, Any]) -> None:
    summary = out.get("bar_by_bar_summary")
    if not isinstance(summary, list):
        return
    for item in summary:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        if not isinstance(role, str):
            continue
        normalized = normalize_bar_role(role)
        if normalized and normalized != role:
            item["role"] = normalized
            logger.debug("Mapped bar_by_bar_summary role %r -> %s", role, normalized)


def _normalize_bar_by_bar_context_effects(out: dict[str, Any]) -> None:
    summary = out.get("bar_by_bar_summary")
    if not isinstance(summary, list):
        return
    for item in summary:
        if not isinstance(item, dict):
            continue
        effect = item.get("context_effect")
        if not isinstance(effect, str):
            continue
        normalized = normalize_context_effect(effect)
        if normalized and normalized != effect:
            item["context_effect"] = normalized
            logger.debug(
                "Mapped bar_by_bar_summary context_effect %r -> %s",
                effect,
                normalized,
            )


def _normalize_bar_by_bar_trapped_side(out: dict[str, Any]) -> None:
    summary = out.get("bar_by_bar_summary")
    if not isinstance(summary, list):
        return
    for item in summary:
        if not isinstance(item, dict):
            continue
        side = item.get("trapped_side")
        if side is None or (isinstance(side, str) and not side.strip()):
            item["trapped_side"] = "none"
            logger.debug("Mapped bar_by_bar_summary trapped_side null/empty -> none")
            continue
        if isinstance(side, str):
            key = side.strip().lower()
            if key in TRAPPED_SIDES:
                if key != side:
                    item["trapped_side"] = key
            else:
                item["trapped_side"] = "unknown"
                logger.debug(
                    "Mapped bar_by_bar_summary trapped_side %r -> unknown", side
                )


def _bar_type_from_summary(out: dict[str, Any], bar_label: str) -> str | None:
    summary = out.get("bar_by_bar_summary")
    if not isinstance(summary, list):
        return None
    target = str(bar_label or "K1").strip().upper()
    for item in summary:
        if not isinstance(item, dict):
            continue
        if str(item.get("bar", "")).strip().upper() != target:
            continue
        return normalize_bar_type(item.get("bar_type"))
    return None


def _normalize_bar_types(out: dict[str, Any]) -> None:
    """Fix truncated/annotated bar_type tokens before schema validation."""
    summary = out.get("bar_by_bar_summary")
    if isinstance(summary, list):
        for item in summary:
            if not isinstance(item, dict):
                continue
            raw = item.get("bar_type")
            norm = normalize_bar_type(raw)
            if norm and norm != raw:
                item["bar_type"] = norm
                logger.debug("Mapped bar_by_bar_summary bar_type %r -> %s", raw, norm)

    bar_analysis = out.get("bar_analysis")
    if not isinstance(bar_analysis, dict):
        return
    raw_bt = bar_analysis.get("bar_type")
    norm_bt = normalize_bar_type(raw_bt)
    if norm_bt is None:
        last_bar = str(bar_analysis.get("last_closed_bar") or "K1")
        norm_bt = _bar_type_from_summary(out, last_bar)
    if norm_bt and norm_bt != raw_bt:
        bar_analysis["bar_type"] = norm_bt
        logger.debug("Mapped bar_analysis.bar_type %r -> %s", raw_bt, norm_bt)


def _infer_signal_bar_from_summary(summary: object) -> dict[str, Any] | None:
    """Build signal_bar from the newest bar_by_bar_summary item with role=signal."""
    if not isinstance(summary, list):
        return None
    for item in summary:
        if not isinstance(item, dict):
            continue
        if str(item.get("role", "")).strip().lower() != "signal":
            continue
        bar_type = str(item.get("bar_type", "")).strip().lower()
        if bar_type in ("trend_bull", "trend_bear"):
            quality = "strong"
        elif bar_type in ("outside_bull", "outside_bear"):
            quality = "medium"
        elif bar_type in ("doji", "inside", "flat", "other"):
            quality = "weak"
        else:
            quality = "invalid"
        reason = str(item.get("reason", "") or "").strip()
        if not reason:
            reason = "从 bar_by_bar_summary（role=signal）推断"
        return {
            "bar": item.get("bar"),
            "quality": quality,
            "reason": reason,
        }
    return None


def _normalize_signal_bar_object(out: dict[str, Any]) -> bool:
    """Ensure ``bar_analysis.signal_bar`` is a schema-valid object."""
    bar_analysis = out.get("bar_analysis")
    if not isinstance(bar_analysis, dict):
        return False

    signal_bar = bar_analysis.get("signal_bar")
    if isinstance(signal_bar, dict):
        if not str(signal_bar.get("reason", "") or "").strip():
            signal_bar["reason"] = "见 bar_by_bar_summary"
        if "bar" not in signal_bar:
            signal_bar["bar"] = None
        q = signal_bar.get("quality")
        if q is None or not isinstance(q, str) or not str(q).strip():
            signal_bar["quality"] = "invalid" if signal_bar.get("bar") is None else "weak"
        return False

    inferred = _infer_signal_bar_from_summary(out.get("bar_by_bar_summary"))
    if inferred is None:
        last_bar = str(bar_analysis.get("last_closed_bar", "K1") or "K1").strip()
        bar_type = str(bar_analysis.get("bar_type", "") or "").strip().lower()
        quality = "weak" if bar_type in ("doji", "inside", "flat", "other") else "invalid"
        inferred = {
            "bar": None,
            "quality": quality,
            "reason": (
                f"模型 signal_bar=null；最近收盘棒 {last_bar}（{bar_type or 'unknown'}），"
                "无独立已确认信号棒，见 bar_by_bar_summary"
            ),
        }
    bar_analysis["signal_bar"] = inferred
    logger.debug("Normalized bar_analysis.signal_bar null -> %r", inferred.get("bar"))
    return True


def _normalize_signal_bar_quality(out: dict[str, Any]) -> None:
    """Normalize signal_bar.quality via the single canonical alias table."""
    bar_analysis = out.get("bar_analysis")
    if not isinstance(bar_analysis, dict):
        return
    signal_bar = bar_analysis.get("signal_bar")
    if not isinstance(signal_bar, dict):
        return
    quality = signal_bar.get("quality")
    if quality is None or not isinstance(quality, str) or not str(quality).strip():
        signal_bar["quality"] = "invalid" if signal_bar.get("bar") is None else "weak"
        return
    normalized = normalize_signal_bar_quality(quality)
    if normalized and normalized != quality:
        signal_bar["quality"] = normalized
        logger.debug("Mapped signal_bar.quality %r -> %s", quality, normalized)


def _normalize_transition_risk(out: dict[str, Any]) -> None:
    """Normalize transition_risk via canonical aliases."""
    risk = out.get("transition_risk")
    if not isinstance(risk, str):
        return
    key = strip_enum_suffix(risk).strip().lower().replace(" ", "_")
    normalized = TRANSITION_RISK_ALIASES.get(key)
    if normalized and normalized != risk:
        out["transition_risk"] = normalized
        logger.debug("Mapped transition_risk %r -> %s", risk, normalized)


def _strip_ai_gate_14(gate_trace: list[Any]) -> None:
    """Keep the first 14.1 in gate_trace and drop duplicates."""
    if not gate_trace:
        return
    kept: list[Any] = []
    seen_14 = False
    removed = 0
    for item in gate_trace:
        if isinstance(item, dict) and str(item.get("node_id", "")) == "14.1":
            if not seen_14:
                seen_14 = True
                kept.append(item)
            else:
                removed += 1
        else:
            kept.append(item)
    if removed:
        gate_trace[:] = kept
        logger.debug("Stripped %s duplicate AI-written 14.1 from gate_trace", removed)


def _repair_gate_trace_answer_aliases(gate: list[Any]) -> None:
    """Map gate_result tokens mistakenly written as trace answer (e.g. proceed -> 是)."""
    for item in gate:
        if not isinstance(item, dict):
            continue
        raw = str(item.get("answer", "") or "").strip()
        mapped = GATE_RESULT_ANSWER_ALIASES.get(raw.lower())
        if mapped:
            item["answer"] = mapped
            branch = str(item.get("branch", "") or "").strip()
            if raw.lower() == "proceed" and not branch:
                item["branch"] = "proceed"


def _strip_gate_end_nodes(gate: list[Any]) -> None:
    """Drop model-invented gate_end / gate_summary / summary nodes."""
    gate[:] = [
        item
        for item in gate
        if not (
            isinstance(item, dict)
            and str(item.get("node_id", "") or "").strip().lower() in GATE_END_NODE_IDS
        )
    ]


def _strip_program_reference_blocks(text: str) -> str:
    cleaned = _PROG_REF_BLOCK_RE.sub("", text or "")
    return " ".join(cleaned.split()).strip()


def _infer_direction_from_reason(reason: str) -> str | None:
    blob = (reason or "").lower()
    if any(tok in blob for tok in ("空头", "bearish", "做空", "偏空")):
        return "bearish"
    if any(tok in blob for tok in ("多头", "bullish", "做多", "偏多")):
        return "bullish"
    if any(tok in blob for tok in ("中性", "震荡", "neutral", "横盘")):
        return "neutral"
    return None


def _sync_gate_23_answer_with_direction(out: dict[str, Any]) -> None:
    """Node 2.3: answer encodes certainty (是/否/中性); direction lives in branch."""
    gate = out.get("gate_trace")
    if not isinstance(gate, list):
        return
    top_dir = normalize_direction_branch(out.get("direction"))
    for item in gate:
        if not isinstance(item, dict) or str(item.get("node_id", "")).strip() != "2.3":
            continue
        if item.get("skipped"):
            return
        ans = str(item.get("answer", "") or "").strip()
        branch_dir = normalize_direction_branch(item.get("branch"))
        if not branch_dir:
            branch_dir = _infer_direction_from_reason(str(item.get("reason", "") or ""))
        if not branch_dir and top_dir:
            branch_dir = top_dir
        if branch_dir and not item.get("branch"):
            item["branch"] = branch_dir

        if branch_dir in ("bullish", "bearish"):
            if ans == "中性":
                item["answer"] = "是"
                logger.debug(
                    "gate_trace 2.3 answer 中性 -> 是 (branch=%s)", branch_dir
                )
        elif branch_dir == "neutral" and ans in ("是", "否"):
            item["answer"] = "中性"
            logger.debug("gate_trace 2.3 answer %s -> 中性 (branch=neutral)", ans)
        return


def _repair_gate_result(out: dict[str, Any], repairs: list[str]) -> None:
    """Force wait/unknown -> proceed when neither §1.2 nor §1.3 blocks."""
    gate_result = str(out.get("gate_result", "")).strip().lower()
    if gate_result not in ("wait", "unknown"):
        return
    gate = out.get("gate_trace")
    if not isinstance(gate, list) or not gate:
        return
    node_12_block = any(
        isinstance(item, dict)
        and str(item.get("node_id", "")) == "1.2"
        and str(item.get("answer", "")).strip() != "是"
        for item in gate
    )
    node_13_block = any(
        isinstance(item, dict)
        and str(item.get("node_id", "")) == "1.3"
        and str(item.get("answer", "")).strip() == "是"
        for item in gate
    )
    node_auto_stub = any(
        isinstance(item, dict) and str(item.get("node_id", "")).strip().upper() == "AUTO"
        for item in gate
    )
    if not node_12_block and not node_13_block and not node_auto_stub:
        out["gate_result"] = "proceed"
        repairs.append(f"repaired_gate_result:{gate_result}->proceed")
        logger.debug(
            "gate_result %r -> proceed (no valid blocking condition found)",
            gate_result,
        )


def _sync_gate_12_branch_with_cycle(out: dict[str, Any]) -> None:
    """Node 1.2 branch must identify the cycle rather than generic yes/no (lenient)."""
    gate = out.get("gate_trace")
    cycle = normalize_cycle_branch(out.get("cycle_position"))
    if not cycle or not isinstance(gate, list):
        return
    alt = normalize_cycle_branch(out.get("alternative_cycle_position"))

    for item in gate:
        if not isinstance(item, dict) or str(item.get("node_id", "")).strip() != "1.2":
            continue
        ans = str(item.get("answer", "")).strip()
        br_raw = item.get("branch")
        br = normalize_cycle_branch(br_raw)
        if br_raw is not None and br and br not in GATE_12_GENERIC_BRANCHES:
            if br != str(br_raw).strip().lower().replace(" ", "_"):
                item["branch"] = br
            return

        if ans == "是" and (br is None or br in GATE_12_GENERIC_BRANCHES):
            item["branch"] = cycle
            logger.debug("gate_trace 1.2 branch -> cycle_position %s", cycle)
            return
        if ans == "否" and (br is None or br in GATE_12_GENERIC_BRANCHES):
            item["branch"] = "unknown"
            logger.debug("gate_trace 1.2 branch -> unknown (answer=否)")
            return
        if br and cycle and br not in (cycle, alt or ""):
            if br in GATE_12_GENERIC_BRANCHES:
                item["branch"] = cycle if ans == "是" else "unknown"
                logger.debug(
                    "gate_trace 1.2 generic branch %r -> %s", br_raw, item["branch"]
                )
        return


def _normalize_stage1_gate_trace(
    out: dict[str, Any],
    *,
    normalization_mode: str,
    kline_frame: Any,
    repairs: list[str],
) -> None:
    gate = out.get("gate_trace")
    if isinstance(gate, list):
        _strip_ai_gate_14(gate)
    normalize_trace_list(
        gate,
        default_max_seq=None,
        normalization_mode=normalization_mode,
    )

    if not isinstance(gate, list) or not gate:
        return

    _repair_gate_trace_answer_aliases(gate)
    _strip_gate_end_nodes(gate)

    canonical_q = canonical_tree_questions()
    for item in gate:
        if not isinstance(item, dict):
            continue
        nid = str(item.get("node_id", "") or "").strip()
        if nid in canonical_q:
            item["question"] = canonical_q[nid]
        if nid in ("1.3", "2.5"):
            reason = str(item.get("reason", "") or "")
            stripped = _strip_program_reference_blocks(reason)
            if stripped != reason.strip():
                item["reason"] = stripped

    _sync_gate_23_answer_with_direction(out)
    _repair_gate_result(out, repairs)

    if str(out.get("gate_result", "")).lower() == "proceed" and gate:
        last = gate[-1]
        if isinstance(last, dict):
            blob = str(last.get("reason", "") or "")
            if not any(tok in blob for tok in PROCEED_FINAL_TOKENS):
                last["reason"] = (
                    blob.rstrip("。") + "，闸门通过，可进入阶段二。"
                ).strip()

    if normalization_mode == "lenient":
        _sync_gate_12_branch_with_cycle(out)


def _pad_bar_by_bar_summary_to_minimum(
    out: dict[str, Any],
    *,
    kline_frame: Any,
    repairs: list[str],
) -> None:
    """Pad bar_by_bar_summary to min(BAR_BY_BAR_TARGET_COUNT, n_bars) using geometry stubs."""
    summary = out.get("bar_by_bar_summary")
    if not isinstance(summary, list) or kline_frame is None:
        return

    n_bars = max_bar_seq_from_frame(kline_frame) or 0
    if n_bars < 1:
        return

    expected_min = min(BAR_BY_BAR_TARGET_COUNT, n_bars)
    if len(summary) >= expected_min:
        return

    present = {
        seq
        for item in summary
        if isinstance(item, dict)
        for seq in (parse_k_seq(item.get("bar")),)
        if seq is not None
    }
    missing = [seq for seq in range(expected_min, 0, -1) if seq not in present]
    if not missing:
        return

    from pa_agent.ai.kline_features import compute_kline_geometry_features

    features = {f.seq: f for f in compute_kline_geometry_features(kline_frame, limit=12)}
    padded: list[dict[str, Any]] = []
    for seq in missing:
        feat = features.get(seq)
        bar_type = feat.bar_type if feat else "doji"
        padded.append(
            {
                "bar": f"K{seq}",
                "role": "structure",
                "bar_type": bar_type,
                "context_effect": "neutral",
                "follow_through": "pending" if seq == 1 else "no",
                "trapped_side": "none",
                "reason": (
                    f"程序补全K{seq}（模型仅写了{len(summary)}条摘要，窗口需至少{expected_min}根）；"
                    f"几何分类={bar_type}，细节见K线几何特征表。"
                ),
            }
        )

    merged = padded + [x for x in summary if isinstance(x, dict)]
    merged.sort(key=lambda x: parse_k_seq(x.get("bar")) or 0, reverse=True)
    out["bar_by_bar_summary"] = merged
    repairs.append(f"padded_bar_by_bar_summary:{len(summary)}->{len(merged)}")
    logger.debug(
        "bar_by_bar_summary padded %s -> %s items (expected_min=%s)",
        len(summary),
        len(merged),
        expected_min,
    )


def _auto_fix_bar_by_bar_types(
    out: dict[str, Any],
    *,
    kline_frame: Any,
    repairs: list[str],
) -> None:
    """Auto-correct opposite bull/bear bar_type values against geometry features in Phase 2."""
    if kline_frame is None:
        return
    summary = out.get("bar_by_bar_summary")
    if not isinstance(summary, list):
        return

    from pa_agent.ai.kline_features import compute_kline_geometry_features

    features = {f.seq: f for f in compute_kline_geometry_features(kline_frame)}
    for item in summary:
        if not isinstance(item, dict):
            continue
        seq = parse_k_seq(item.get("bar"))
        if seq is None:
            continue
        feat = features.get(seq)
        if feat is None:
            continue
        declared = str(item.get("bar_type", "") or "").strip().lower()
        computed = str(feat.bar_type or "").strip().lower()
        if declared and computed and (declared, computed) in _OPPOSITE_BAR_TYPES:
            item["bar_type"] = computed
            repairs.append(f"auto_fixed_bar_type:K{seq}:{declared}->{computed}")
            logger.info(
                "stage1 auto-fixed bar_by_bar_summary K%d.bar_type: %r -> %r",
                seq,
                declared,
                computed,
            )


def _incremental_summary_from_risk_warning(risk_warning: str) -> str | None:
    text = (risk_warning or "").strip()
    if not text:
        return None
    for marker in ("相对上一轮", "相对上轮", "本轮", "新增K"):
        idx = text.find(marker)
        if idx >= 0:
            chunk = text[idx:].split("。", 1)[0].strip()
            if chunk:
                return chunk + ("。" if not chunk.endswith("。") else "")
    return None


def _fill_incremental_delta(
    out: dict[str, Any],
    *,
    new_bar_count: int,
    previous_stage1: Mapping[str, Any] | None,
    repairs: list[str],
) -> None:
    """Synthesize incremental_delta when new_bar_count > 0 without mutating previous_stage1."""
    if new_bar_count <= 0:
        return

    delta = out.get("incremental_delta")
    synthesized = False
    if not isinstance(delta, dict):
        delta = {}
        out["incremental_delta"] = delta
        synthesized = True

    expected_bars = [f"K{i}" for i in range(1, new_bar_count + 1)]
    bars = delta.get("new_closed_bars")
    if not isinstance(bars, list) or len(bars) != new_bar_count:
        delta["new_closed_bars"] = expected_bars
        synthesized = True
        logger.debug("incremental_delta.new_closed_bars filled -> %s", expected_bars)

    summary = str(delta.get("summary", "") or "").strip()
    if len(summary) < 1:
        from_rw = _incremental_summary_from_risk_warning(
            str(out.get("risk_warning", "") or "")
        )
        if from_rw:
            delta["summary"] = from_rw
        else:
            delta["summary"] = (
                f"本轮新增{new_bar_count}根已收盘K线（{', '.join(expected_bars)}），"
                "已结合完整K线窗口更新阶段一诊断与闸门判断。"
            )
        synthesized = True
        logger.debug("incremental_delta.summary synthesized")

    changed = delta.get("changed_fields")
    if not isinstance(changed, list):
        changed = []
        delta["changed_fields"] = changed
    if previous_stage1 and not changed:
        for key in _INCREMENTAL_TRACKED_FIELDS:
            cur = str(out.get(key, "") or "").strip().lower()
            prev = str(previous_stage1.get(key, "") or "").strip().lower()
            if cur != prev:
                changed.append(key)
        if changed:
            synthesized = True

    if synthesized:
        repairs.append("synthesized_incremental_delta")


def _apply_empiric_risk_caps(out: dict[str, Any]) -> None:
    """Cap confidence and annotate risk_warning from program empiric features."""
    pf = out.get("program_features") if isinstance(out.get("program_features"), dict) else {}
    tc = out.get("trend_context") if isinstance(out.get("trend_context"), dict) else {}
    scale_conflict = bool(pf.get("scale_conflict")) or bool(tc.get("conflict"))
    spike_hint = str(pf.get("spike_aftermath_hint") or "none")
    bo_q = str(pf.get("breakout_quality") or "none")
    mm_ok = bool(pf.get("mm_as_tp_ok"))

    notes: list[str] = []
    if scale_conflict:
        try:
            conf = int(out.get("diagnosis_confidence") or 50)
        except (TypeError, ValueError):
            conf = 50
        if conf > _SCALE_CONFLICT_CONF_CAP:
            out["diagnosis_confidence"] = _SCALE_CONFLICT_CONF_CAP
            notes.append(
                f"多尺度方向冲突：diagnosis_confidence 已封顶 {_SCALE_CONFLICT_CONF_CAP}"
            )
        else:
            notes.append("多尺度方向冲突：执行跟近期窗口，长程仅作风险参考")

    if spike_hint == "sticky_reversal_risk":
        notes.append("尖峰起点失守且仍在错边（粘性反转风险）—仅诊断，禁止逆势三价")
        patterns = list(out.get("detected_patterns") or [])
        if "reversal_attempt" not in patterns:
            patterns.append("reversal_attempt")
            out["detected_patterns"] = patterns
    elif spike_hint == "pullback":
        notes.append("尖峰后正常回撤≠反转，默认按通道/旗形处理")
    elif spike_hint == "origin_break_risk":
        notes.append("尖峰起点受威胁—观察是否站回，勿抢先当反转下单")

    if bo_q in ("wick_probe", "close_breakout", "failed"):
        notes.append(
            f"突破质量={bo_q}：不宜把区间高度 MM 当主目标"
            + ("（非存活突破）" if not mm_ok else "")
        )
    elif bo_q == "surviving" and mm_ok:
        notes.append("存活突破：区间高度 MM 可作 TP2 候选")

    if not notes:
        return
    existing = str(out.get("risk_warning") or "").strip()
    joined = "；".join(notes)
    out["risk_warning"] = f"{existing}；{joined}" if existing else joined


def normalize_stage1_payload(
    obj: dict[str, Any],
    request: Stage1Request,
    settings: Any,
) -> NormalizeResult:
    """Return a freshly deep-copied, normalized Stage 1 payload without mutating inputs."""
    out = copy.deepcopy(obj)
    repairs: list[str] = []
    kline_frame = request.kline_frame
    new_bar_count = int(request.incremental_new_bar_count or 0)
    previous_stage1 = request.previous_stage1 if new_bar_count > 0 else None
    normalization_mode = str(getattr(settings, "normalization_mode", "strict") or "strict")

    out = _unwrap_stage1_diagnosis(out, repairs)
    _rescue_pattern_from_cycle_position(out, repairs)

    # DecisionNodeEngine fills §1.1/§2.3/§2.4 before strategy_files routing
    if kline_frame is not None:
        try:
            from pa_agent.ai.decision_nodes import DecisionNodeEngine

            DecisionNodeEngine.apply_stage1(out, kline_frame)
        except Exception as exc:  # noqa: BLE001
            logger.warning("DecisionNodeEngine.apply_stage1 failed: %s", exc)

    _normalize_strategy_files(out, repairs)

    if kline_frame is not None:
        try:
            from pa_agent.ai.market_features import build_program_features_dict

            out["program_features"] = build_program_features_dict(kline_frame)
        except Exception as exc:  # noqa: BLE001
            logger.warning("build_program_features_dict failed: %s", exc)

    if ensure_detected_patterns_coherent(out, kline_frame=kline_frame):
        repairs.append("synced_detected_patterns")
    _derive_climax_risk(out)
    _hoist_bar_by_bar_summary(out, repairs)
    _normalize_stage1_gate_trace(
        out,
        normalization_mode=normalization_mode,
        kline_frame=kline_frame,
        repairs=repairs,
    )
    _normalize_bar_by_bar_roles(out)
    _normalize_bar_by_bar_context_effects(out)
    _normalize_bar_by_bar_trapped_side(out)
    _normalize_bar_types(out)
    _normalize_signal_bar_object(out)
    _normalize_signal_bar_quality(out)
    _normalize_transition_risk(out)
    _pad_bar_by_bar_summary_to_minimum(out, kline_frame=kline_frame, repairs=repairs)
    _auto_fix_bar_by_bar_types(out, kline_frame=kline_frame, repairs=repairs)
    _fill_incremental_delta(
        out,
        new_bar_count=new_bar_count,
        previous_stage1=previous_stage1,
        repairs=repairs,
    )

    if kline_frame is not None:
        try:
            from pa_agent.ai.structure_levels import refresh_stage1_support_resistance

            refresh_stage1_support_resistance(out, kline_frame)
        except Exception as exc:  # noqa: BLE001
            logger.warning("refresh_stage1_support_resistance failed: %s", exc)

    _apply_empiric_risk_caps(out)
    return NormalizeResult(payload=out, repairs=tuple(repairs))
