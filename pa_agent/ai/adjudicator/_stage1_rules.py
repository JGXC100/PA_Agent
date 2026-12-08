"""Strictly read-only Phase-3 rule evaluation for Stage 1 (Market Diagnosis)."""
from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any

import jsonschema

from pa_agent.ai.adjudicator._aliases import (
    BAR_BY_BAR_TARGET_COUNT,
    BOILERPLATE_TRACE_REASONS,
    GATE_RESULTS,
    PROCEED_FINAL_TOKENS,
    RANGE_CYCLES,
    STAGE1_MANDATORY_GATE_NODES,
    TRACE_ANSWERS,
    normalize_cycle_branch,
    normalize_direction_branch,
)
from pa_agent.ai.adjudicator._trace_common import (
    bar_seqs_from_range_text,
    bar_seqs_from_reason_text,
    canonical_tree_questions,
    find_trace_item,
    max_bar_seq_from_frame,
    parse_k_seq,
    trace_node_ids,
)
from pa_agent.ai.adjudicator._types import (
    Retryability,
    Stage1Request,
    StageDiagnostic,
)
from pa_agent.ai.decision_tree import (
    STAGE1_FORBIDDEN_GATE_NODES,
    normalize_bar_range,
    validate_bar_range_field,
)
from pa_agent.ai.pattern_routing import validate_detected_patterns_vs_key_signals
from pa_agent.ai.prompts.schemas import STAGE1_SCHEMA

logger = logging.getLogger(__name__)

_STAGE1_VALIDATOR = jsonschema.Draft7Validator(STAGE1_SCHEMA)

_FORMAT_RETRY_PATH_TOKENS: tuple[str, ...] = (
    "gate_trace",
    "bar_by_bar_summary",
    "node_overrides",
    "bar_range",
    "incremental",
)

_STAGE1_IMMUTABLE_TARGETS: frozenset[str] = frozenset(
    {"direction", "cycle_position", "gate_result"}
)

_CANONICAL_TRACE_ANSWERS_TUPLE: tuple[str, ...] = ("是", "否", "中性", "等待", "不适用")
_CANONICAL_GATE_RESULTS_TUPLE: tuple[str, ...] = ("proceed", "wait", "unknown")

_STRUCTURAL_BAR_TYPES: frozenset[str] = frozenset(
    {"inside", "outside_bull", "outside_bear"}
)
_MOMENTUM_BAR_TYPES: frozenset[str] = frozenset({"trend_bull", "trend_bear"})
_THRESHOLD_SENSITIVE_BAR_TYPES: frozenset[str] = frozenset(
    {"doji", "trend_bull", "trend_bear", "other"}
)
_ALL_CHECKED_BAR_TYPES: frozenset[str] = (
    _STRUCTURAL_BAR_TYPES | _THRESHOLD_SENSITIVE_BAR_TYPES
)
_OPPOSITE_BAR_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("trend_bull", "trend_bear"),
        ("trend_bear", "trend_bull"),
        ("outside_bull", "outside_bear"),
        ("outside_bear", "outside_bull"),
    }
)
_COMPATIBLE_BAR_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("outside_bull", "trend_bull"),
        ("trend_bull", "outside_bull"),
        ("outside_bear", "trend_bear"),
        ("trend_bear", "outside_bear"),
        ("inside", "doji"),
        ("doji", "inside"),
    }
)


def _schema_retryability(field_path: str) -> Retryability:
    if any(
        field_path.startswith(tok) or tok in field_path
        for tok in _FORMAT_RETRY_PATH_TOKENS
    ):
        return "format"
    return "never"


def _schema_hint_key(field_path: str) -> str | None:
    if "gate_trace" in field_path and "answer" in field_path:
        return "stage1_gate_trace_answer"
    if "node_overrides" in field_path and "answer" in field_path:
        return "stage1_node_overrides_answer"
    if "bar_by_bar_summary" in field_path and "role" in field_path:
        return "stage1_bar_role"
    if "bar_by_bar_summary" in field_path and "trapped_side" in field_path:
        return "stage1_bar_trapped_side"
    if "bar_by_bar_summary" in field_path and "context_effect" in field_path:
        return "stage1_bar_context_effect"
    return None


def _feedback_target_for_path(field_path: str | None) -> str | None:
    if not field_path:
        return None
    root = field_path.split(".", 1)[0]
    if root in _STAGE1_IMMUTABLE_TARGETS:
        return root
    return None


def _gate_trace_sort_key(node_id: str) -> tuple[int, int, str]:
    parts = str(node_id or "").split(".", 1)
    try:
        major = int(parts[0])
    except (ValueError, IndexError):
        return (999, 999, node_id)
    if len(parts) == 1:
        return (major, 0, node_id)
    try:
        return (major, int(parts[1]), node_id)
    except ValueError:
        return (major, 999, node_id)


def _evaluate_stage1_schema(payload: Mapping[str, Any]) -> list[StageDiagnostic]:
    diagnostics: list[StageDiagnostic] = []
    for err in _STAGE1_VALIDATOR.iter_errors(payload):
        raw_path = ".".join(str(p) for p in err.absolute_path)
        if err.validator == "required":
            missing_name = (
                err.message.split("'")[1]
                if "'" in err.message
                else (raw_path or str(err.schema_path[-1]))
            )
            field_path = f"{raw_path}.{missing_name}" if raw_path else missing_name
            diagnostics.append(
                StageDiagnostic(
                    kind="missing_field",
                    detail=field_path,
                    retryability="format",
                    field_path=field_path,
                    missing=True,
                    feedback_target=_feedback_target_for_path(field_path),
                )
            )
            continue

        path = raw_path or (str(err.schema_path[-1]) if err.schema_path else "")
        allowed: tuple[Any, ...] = (
            tuple(err.schema["enum"])
            if isinstance(err.schema, Mapping) and "enum" in err.schema
            else ()
        )
        diagnostics.append(
            StageDiagnostic(
                kind="schema",
                detail=err.message[:120],
                retryability=_schema_retryability(path),
                field_path=path or None,
                missing=False,
                allowed_values=allowed,
                hint_key=_schema_hint_key(path),
                feedback_target=_feedback_target_for_path(path),
            )
        )
    return diagnostics


def _evaluate_gate_consistency(payload: Mapping[str, Any]) -> list[StageDiagnostic]:
    """Read-only gate_result & gate_trace structural consistency checks."""
    diagnostics: list[StageDiagnostic] = []

    gate_result = payload.get("gate_result")
    if gate_result not in GATE_RESULTS:
        diagnostics.append(
            StageDiagnostic(
                kind="gate",
                detail=f"gate_result must be one of {sorted(GATE_RESULTS)}",
                retryability="semantic",
                field_path="gate_result",
                allowed_values=_CANONICAL_GATE_RESULTS_TUPLE,
                feedback_target="gate_result",
            )
        )
        return diagnostics

    trace = payload.get("gate_trace")
    if not isinstance(trace, list) or not trace:
        diagnostics.append(
            StageDiagnostic(
                kind="gate",
                detail="gate_trace must be a non-empty array",
                retryability="semantic",
                field_path="gate_trace",
            )
        )
        return diagnostics

    for i, item in enumerate(trace):
        if not isinstance(item, Mapping):
            diagnostics.append(
                StageDiagnostic(
                    kind="gate",
                    detail=f"gate_trace[{i}] must be an object",
                    retryability="format",
                    field_path=f"gate_trace.{i}",
                )
            )
            continue
        nid = str(item.get("node_id", ""))
        if nid in STAGE1_FORBIDDEN_GATE_NODES:
            diagnostics.append(
                StageDiagnostic(
                    kind="gate",
                    detail=(
                        f"gate_trace[{i}] node {nid}: 交易者方程不得在阶段一评估，"
                        "请在阶段二节点 10.3（止损止盈确定后）评估"
                    ),
                    retryability="semantic",
                    field_path=f"gate_trace.{i}.node_id",
                )
            )
        ans = item.get("answer")
        if ans not in TRACE_ANSWERS:
            diagnostics.append(
                StageDiagnostic(
                    kind="gate",
                    detail=f"gate_trace[{i}].answer invalid: {ans!r}",
                    retryability="format",
                    field_path=f"gate_trace.{i}.answer",
                    allowed_values=_CANONICAL_TRACE_ANSWERS_TUPLE,
                    hint_key="stage1_gate_trace_answer",
                )
            )
        for msg in validate_bar_range_field(dict(item), f"gate_trace[{i}]"):
            diagnostics.append(
                StageDiagnostic(
                    kind="gate",
                    detail=msg,
                    retryability="format",
                    field_path=f"gate_trace.{i}.bar_range",
                )
            )

    if gate_result in ("wait", "unknown"):
        last = trace[-1]
        if isinstance(last, Mapping) and last.get("answer") not in ("否", "等待"):
            diagnostics.append(
                StageDiagnostic(
                    kind="gate",
                    detail=(
                        "gate_result wait/unknown should end with answer "
                        "否 or 等待 on last gate node"
                    ),
                    retryability="semantic",
                    field_path="gate_result",
                    feedback_target="gate_result",
                )
            )

    node_ids = [
        str(item.get("node_id", ""))
        for item in trace
        if isinstance(item, Mapping) and item.get("node_id")
    ]
    terminal_exempt = gate_result in ("wait", "unknown") and len(node_ids) > 1
    check_up_to = len(node_ids) - 1 if terminal_exempt else len(node_ids)
    for idx in range(1, check_up_to):
        prev_key = _gate_trace_sort_key(node_ids[idx - 1])
        curr_key = _gate_trace_sort_key(node_ids[idx])
        if curr_key < prev_key:
            diagnostics.append(
                StageDiagnostic(
                    kind="gate",
                    detail=(
                        f"gate_trace node ordering error: {node_ids[idx - 1]} "
                        f"should come before {node_ids[idx]} "
                        "(章节顺序错乱，程序节点注入后未正确排序)"
                    ),
                    retryability="semantic",
                    field_path="gate_trace",
                )
            )

    return diagnostics


def _evaluate_skipped_nodes(
    trace: Sequence[Any],
    *,
    mandatory_nodes: tuple[str, ...],
) -> list[StageDiagnostic]:
    diagnostics: list[StageDiagnostic] = []
    for i, item in enumerate(trace):
        if not isinstance(item, Mapping) or not item.get("skipped"):
            continue
        nid = str(item.get("node_id", "") or "").strip()
        answer = str(item.get("answer", "") or "").strip()
        if answer and answer != "不适用":
            diagnostics.append(
                StageDiagnostic(
                    kind="stage1_coherence",
                    detail=(
                        f"gate_trace[{i}] node_id={nid!r}: skipped=true but "
                        f"answer={answer!r}, expected '不适用'"
                    ),
                    retryability="format",
                    field_path=f"gate_trace.{i}.answer",
                    allowed_values=("不适用",),
                )
            )

    for nid in mandatory_nodes:
        found = [
            item
            for item in trace
            if isinstance(item, Mapping)
            and str(item.get("node_id", "") or "").strip() == nid
        ]
        if not found:
            continue
        item = found[0]
        if item.get("skipped") and str(item.get("answer", "") or "").strip() == "不适用":
            reason = str(item.get("reason", "") or "").strip()
            if not reason or reason in ("—", "-"):
                diagnostics.append(
                    StageDiagnostic(
                        kind="stage1_coherence",
                        detail=(
                            f"gate_trace: mandatory node {nid} is skipped with "
                            "no explanation (reason is empty/dash); "
                            "mandatory gate nodes should be evaluated, not skipped"
                        ),
                        retryability="semantic",
                        field_path="gate_trace",
                    )
                )
    return diagnostics


def _evaluate_trace_bars_in_frame(
    trace: Sequence[Any],
    *,
    kline_frame: Any,
) -> list[StageDiagnostic]:
    max_seq = max_bar_seq_from_frame(kline_frame)
    if max_seq is None:
        return []
    diagnostics: list[StageDiagnostic] = []
    for i, item in enumerate(trace):
        if not isinstance(item, Mapping):
            continue
        if item.get("skipped") and item.get("answer") == "不适用":
            continue
        br = normalize_bar_range(dict(item))
        if not br or br in ("不适用", "—", "全局"):
            continue
        for seq in sorted(bar_seqs_from_range_text(br)):
            if seq == 0:
                continue
            if seq < 1 or seq > max_seq:
                diagnostics.append(
                    StageDiagnostic(
                        kind="stage1_coherence",
                        detail=(
                            f"gate_trace[{i}]: bar_range {br} references K{seq}, "
                            f"but frame only has K1..K{max_seq}"
                        ),
                        retryability="format",
                        field_path=f"gate_trace.{i}.bar_range",
                    )
                )
    return diagnostics


def _evaluate_duplicate_bar_ranges(
    trace: Sequence[Any],
    *,
    min_items: int = 4,
) -> list[StageDiagnostic]:
    ranges: list[str] = []
    for item in trace:
        if not isinstance(item, Mapping):
            continue
        if item.get("skipped") and item.get("answer") == "不适用":
            continue
        br = normalize_bar_range(dict(item))
        if br and br not in ("不适用", "—", "全局"):
            ranges.append(br)
    if len(ranges) >= min_items and len(set(ranges)) == 1:
        return [
            StageDiagnostic(
                kind="stage1_coherence",
                detail=(
                    f"gate_trace: {len(ranges)} nodes share identical bar_range "
                    f"{ranges[0]!r}; each node should cite the K-lines it actually used"
                ),
                retryability="format",
                field_path="gate_trace",
            )
        ]
    return []


def _evaluate_bar_by_bar_vs_features(
    payload: Mapping[str, Any],
    *,
    kline_frame: Any,
    strict: bool,
) -> list[StageDiagnostic]:
    if kline_frame is None:
        return []
    summary = payload.get("bar_by_bar_summary")
    if not isinstance(summary, list):
        return []

    from pa_agent.ai.kline_features import compute_kline_geometry_features

    features = {f.seq: f for f in compute_kline_geometry_features(kline_frame)}
    diagnostics: list[StageDiagnostic] = []

    for i, item in enumerate(summary):
        if not isinstance(item, Mapping):
            continue
        bar_label = str(item.get("bar", "") or "")
        seq = parse_k_seq(bar_label)
        if seq is None:
            continue
        feat = features.get(seq)
        if feat is None:
            diagnostics.append(
                StageDiagnostic(
                    kind="stage1_coherence",
                    detail=(
                        f"bar_by_bar_summary[{i}].bar {bar_label} not in "
                        "geometry feature table"
                    ),
                    retryability="format",
                    field_path=f"bar_by_bar_summary.{i}.bar",
                )
            )
            continue

        declared = str(item.get("bar_type", "") or "").strip().lower()
        computed = str(feat.bar_type or "").strip().lower()
        if not declared or not computed or declared == computed:
            continue
        if declared not in _ALL_CHECKED_BAR_TYPES or computed not in _ALL_CHECKED_BAR_TYPES:
            continue

        if (declared, computed) in _OPPOSITE_BAR_PAIRS:
            diagnostics.append(
                StageDiagnostic(
                    kind="stage1_coherence",
                    detail=(
                        f"bar_by_bar_summary[{i}].bar_type={declared!r} contradicts "
                        f"program feature K{seq} bar_type={computed!r}"
                    ),
                    retryability="format",
                    field_path=f"bar_by_bar_summary.{i}.bar_type",
                    allowed_values=(computed,),
                )
            )
        elif strict and (declared, computed) not in _COMPATIBLE_BAR_PAIRS:
            if (
                declared in _STRUCTURAL_BAR_TYPES and computed in _MOMENTUM_BAR_TYPES
            ) or (
                computed in _STRUCTURAL_BAR_TYPES and declared in _MOMENTUM_BAR_TYPES
            ):
                diagnostics.append(
                    StageDiagnostic(
                        kind="stage1_coherence",
                        detail=(
                            f"bar_by_bar_summary[{i}].bar_type={declared!r} contradicts "
                            f"program feature K{seq} bar_type={computed!r}"
                        ),
                        retryability="format",
                        field_path=f"bar_by_bar_summary.{i}.bar_type",
                        allowed_values=(computed,),
                    )
                )

    return diagnostics


def _evaluate_stage1_coherence(
    payload: Mapping[str, Any],
    *,
    kline_frame: Any,
    strict_bar_features: bool,
) -> list[StageDiagnostic]:
    diagnostics: list[StageDiagnostic] = []

    gate_result = str(payload.get("gate_result", "")).lower()
    gate_trace = payload.get("gate_trace")
    if not isinstance(gate_trace, list):
        return diagnostics

    present = trace_node_ids(gate_trace)
    if gate_result == "proceed":
        missing = [n for n in STAGE1_MANDATORY_GATE_NODES if n not in present]
        if missing:
            diagnostics.append(
                StageDiagnostic(
                    kind="stage1_coherence",
                    detail=(
                        "gate_result=proceed requires gate_trace nodes: "
                        + ", ".join(missing)
                    ),
                    retryability="semantic",
                    field_path="gate_trace",
                )
            )

    for i, item in enumerate(gate_trace):
        if isinstance(item, Mapping):
            for msg in validate_bar_range_field(dict(item), f"gate_trace[{i}]"):
                diagnostics.append(
                    StageDiagnostic(
                        kind="stage1_coherence",
                        detail=msg,
                        retryability="format",
                        field_path=f"gate_trace.{i}.bar_range",
                    )
                )

    diagnostics.extend(_evaluate_trace_bars_in_frame(gate_trace, kline_frame=kline_frame))
    diagnostics.extend(_evaluate_duplicate_bar_ranges(gate_trace))

    mandatory = STAGE1_MANDATORY_GATE_NODES if gate_result == "proceed" else ()
    diagnostics.extend(_evaluate_skipped_nodes(gate_trace, mandatory_nodes=mandatory))

    cycle = str(payload.get("cycle_position", "") or "").strip().lower()
    alt_cycle = payload.get("alternative_cycle_position")
    alt_norm = str(alt_cycle).strip().lower() if alt_cycle else ""

    item_12 = find_trace_item(gate_trace, "1.2")
    if item_12 and not item_12.get("skipped"):
        branch_cycle = normalize_cycle_branch(item_12.get("branch"))
        if branch_cycle and cycle and branch_cycle not in (cycle, alt_norm):
            diagnostics.append(
                StageDiagnostic(
                    kind="stage1_coherence",
                    detail=(
                        f"gate_trace node 1.2 branch {branch_cycle!r} conflicts with "
                        f"cycle_position={cycle!r}"
                    ),
                    retryability="semantic",
                    field_path="gate_trace.1.2.branch",
                    feedback_target="cycle_position",
                )
            )

    direction = str(payload.get("direction", "") or "").strip().lower()
    item_23 = find_trace_item(gate_trace, "2.3")
    if item_23 and not item_23.get("skipped"):
        branch_dir = normalize_direction_branch(item_23.get("branch"))
        ans = str(item_23.get("answer", "") or "").strip()
        if branch_dir and direction and branch_dir != direction:
            if not (cycle in RANGE_CYCLES and branch_dir == "neutral"):
                diagnostics.append(
                    StageDiagnostic(
                        kind="stage1_coherence",
                        detail=(
                            f"gate_trace node 2.3 branch {branch_dir!r} conflicts with "
                            f"direction={direction!r}"
                        ),
                        retryability="semantic",
                        field_path="gate_trace.2.3.branch",
                        feedback_target="direction",
                    )
                )
        if ans == "中性" and direction not in ("neutral", ""):
            if cycle not in RANGE_CYCLES:
                diagnostics.append(
                    StageDiagnostic(
                        kind="stage1_coherence",
                        detail=(
                            "gate_trace node 2.3 answer=中性 but direction is not neutral"
                        ),
                        retryability="semantic",
                        field_path="gate_trace.2.3.answer",
                        feedback_target="direction",
                    )
                )

    summary = payload.get("bar_by_bar_summary")
    if isinstance(summary, list):
        n_bars = max_bar_seq_from_frame(kline_frame)
        count = len(summary)
        if n_bars is not None and n_bars > 0:
            expected = min(BAR_BY_BAR_TARGET_COUNT, n_bars)
            if count != expected:
                diagnostics.append(
                    StageDiagnostic(
                        kind="stage1_coherence",
                        detail=(
                            f"bar_by_bar_summary has {count} items; "
                            f"expected exactly {expected} for {n_bars} bars "
                            f"(K5–K1 when ≥{BAR_BY_BAR_TARGET_COUNT} bars)"
                        ),
                        retryability="format",
                        field_path="bar_by_bar_summary",
                    )
                )
        elif count < 1:
            diagnostics.append(
                StageDiagnostic(
                    kind="stage1_coherence",
                    detail="bar_by_bar_summary must not be empty",
                    retryability="format",
                    field_path="bar_by_bar_summary",
                )
            )

    diagnostics.extend(
        _evaluate_bar_by_bar_vs_features(
            payload,
            kline_frame=kline_frame,
            strict=strict_bar_features,
        )
    )

    for msg in validate_detected_patterns_vs_key_signals(
        dict(payload), kline_frame=kline_frame
    ):
        diagnostics.append(
            StageDiagnostic(
                kind="stage1_coherence",
                detail=msg,
                retryability="semantic",
                field_path="detected_patterns",
            )
        )

    return diagnostics


def _evaluate_incremental_coherence(
    payload: Mapping[str, Any],
    *,
    new_bar_count: int,
    previous_stage1: Mapping[str, Any] | None,
) -> list[StageDiagnostic]:
    if new_bar_count <= 0:
        return []

    diagnostics: list[StageDiagnostic] = []
    delta = payload.get("incremental_delta")
    if not isinstance(delta, Mapping):
        diagnostics.append(
            StageDiagnostic(
                kind="stage1_coherence",
                detail=(
                    "incremental stage1 requires incremental_delta "
                    "(new_closed_bars, changed_fields, summary)"
                ),
                retryability="format",
                field_path="incremental_delta",
            )
        )
        return diagnostics

    bars = delta.get("new_closed_bars")
    if not isinstance(bars, list) or len(bars) != new_bar_count:
        diagnostics.append(
            StageDiagnostic(
                kind="stage1_coherence",
                detail=(
                    f"incremental_delta.new_closed_bars must list exactly "
                    f"{new_bar_count} bar label(s)"
                ),
                retryability="format",
                field_path="incremental_delta.new_closed_bars",
            )
        )

    summary = str(delta.get("summary", "") or "").strip()
    if len(summary) < 1:
        diagnostics.append(
            StageDiagnostic(
                kind="stage1_coherence",
                detail="incremental_delta.summary must not be empty",
                retryability="format",
                field_path="incremental_delta.summary",
            )
        )

    changed = delta.get("changed_fields")
    if isinstance(changed, list) and previous_stage1 and not changed:
        for key in ("cycle_position", "direction"):
            if str(payload.get(key, "")).lower() != str(
                previous_stage1.get(key, "")
            ).lower():
                diagnostics.append(
                    StageDiagnostic(
                        kind="stage1_coherence",
                        detail=(
                            f"incremental_delta.changed_fields empty but {key} differs "
                            "from previous stage1"
                        ),
                        retryability="semantic",
                        field_path="incremental_delta.changed_fields",
                        feedback_target=key,
                    )
                )

    return diagnostics


def _normalize_question_text(text: str) -> str:
    s = (text or "").strip().lower()
    s = re.sub(r"\s+", "", s)
    s = s.replace("alwaysin", "always_in")
    s = s.replace("支撑", "支持")
    return s


def _question_matches_tree(expected: str, question: str) -> bool:
    if not expected or not question:
        return True
    if question.startswith("节点"):
        return True
    if expected in question or question in expected:
        return True
    exp_n = _normalize_question_text(expected)
    q_n = _normalize_question_text(question)
    if not exp_n or not q_n:
        return True
    if exp_n in q_n or q_n in exp_n:
        return True
    head = min(10, len(exp_n), len(q_n))
    return exp_n[:head] == q_n[:head]


def _evaluate_gate_trace_semantics(payload: Mapping[str, Any]) -> list[StageDiagnostic]:
    trace = payload.get("gate_trace")
    if not isinstance(trace, list):
        return []

    diagnostics: list[StageDiagnostic] = []
    node_questions = canonical_tree_questions()
    reasons_seen: list[str] = []

    for i, item in enumerate(trace):
        if not isinstance(item, Mapping):
            continue
        if item.get("_auto_injected"):
            continue
        if item.get("skipped") and item.get("answer") == "不适用":
            continue

        nid = str(item.get("node_id", "") or "").strip()
        reason = str(item.get("reason", "") or "").strip()
        if reason and reason in BOILERPLATE_TRACE_REASONS:
            diagnostics.append(
                StageDiagnostic(
                    kind="trace_semantic",
                    detail=f"gate_trace[{i}].reason: boilerplate text not allowed",
                    retryability="semantic",
                    field_path=f"gate_trace.{i}.reason",
                )
            )
        if reason:
            if reason in reasons_seen:
                diagnostics.append(
                    StageDiagnostic(
                        kind="trace_semantic",
                        detail=(
                            f"gate_trace[{i}].reason: duplicate reason text across "
                            "trace nodes"
                        ),
                        retryability="semantic",
                        field_path=f"gate_trace.{i}.reason",
                    )
                )
            reasons_seen.append(reason)

        br = str(item.get("bar_range", "") or "").strip()
        cited = bar_seqs_from_reason_text(reason)
        if cited and br and br not in ("不适用", "—", "全局"):
            allowed = bar_seqs_from_range_text(br)
            if allowed and not cited.issubset(allowed):
                outside = sorted(cited - allowed)
                diagnostics.append(
                    StageDiagnostic(
                        kind="trace_semantic",
                        detail=(
                            f"gate_trace[{i}]: reason cites K-lines outside "
                            f"bar_range {br!r} (extra: {', '.join(f'K{s}' for s in outside)})"
                        ),
                        retryability="semantic",
                        field_path=f"gate_trace.{i}.bar_range",
                    )
                )

        if nid and nid in node_questions:
            expected = node_questions[nid]
            question = str(item.get("question", "") or "").strip()
            if question and expected and not _question_matches_tree(expected, question):
                diagnostics.append(
                    StageDiagnostic(
                        kind="trace_semantic",
                        detail=(
                            f"gate_trace[{i}].question: should match decision tree "
                            f"node {nid} (canonical: {expected[:24]}…)"
                        ),
                        retryability="semantic",
                        field_path=f"gate_trace.{i}.question",
                    )
                )

    gate_result = str(payload.get("gate_result", "") or "").lower()
    if gate_result == "proceed" and trace:
        last = trace[-1] if isinstance(trace[-1], Mapping) else {}
        blob = str(last.get("reason", "") or "")
        if not any(tok in blob for tok in PROCEED_FINAL_TOKENS):
            diagnostics.append(
                StageDiagnostic(
                    kind="trace_semantic",
                    detail=(
                        "gate_trace: last gate_trace reason should state proceed/wait "
                        "rationale (e.g. 进入阶段二 / 闸门通过)"
                    ),
                    retryability="semantic",
                    field_path="gate_trace",
                )
            )

    return diagnostics


def evaluate_stage1_rules(
    payload: Mapping[str, Any],
    request: Stage1Request,
    settings: Any,
) -> tuple[StageDiagnostic, ...]:
    """Run all strictly read-only Stage 1 schema, gate, coherence, and trace-semantic checks."""
    diagnostics: list[StageDiagnostic] = []
    diagnostics.extend(_evaluate_stage1_schema(payload))

    if getattr(settings, "stage1_coherence_checks", False):
        diagnostics.extend(_evaluate_gate_consistency(payload))
        diagnostics.extend(
            _evaluate_stage1_coherence(
                payload,
                kline_frame=request.kline_frame,
                strict_bar_features=bool(
                    getattr(settings, "strict_bar_by_bar_features", False)
                ),
            )
        )
        new_bar_count = int(request.incremental_new_bar_count or 0)
        if new_bar_count > 0:
            diagnostics.extend(
                _evaluate_incremental_coherence(
                    payload,
                    new_bar_count=new_bar_count,
                    previous_stage1=request.previous_stage1,
                )
            )

    if getattr(settings, "trace_semantic_checks", False):
        diagnostics.extend(_evaluate_gate_trace_semantics(payload))

    return tuple(diagnostics)
