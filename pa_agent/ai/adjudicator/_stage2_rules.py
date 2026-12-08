"""Strictly read-only Phase-3 Stage 2 (Trading Decision) rule evaluators.

Every evaluator in this module is pure/read-only (never mutates payload or
request inputs) and returns typed ``StageDiagnostic`` items directly with zero
string-prefix encoding.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any

from pa_agent.ai.adjudicator._aliases import (
    BOILERPLATE_TRACE_REASONS,
    EXPLICIT_S9_TRADABLE_TOKENS,
    ORDER_DIRECTIONS,
    RANGE_CYCLES,
    SECTION_14_DENIAL_PHRASES,
    TRADE_ORDER_TYPES,
)
from pa_agent.ai.adjudicator._trace_common import (
    bar_by_seq,
    bar_seqs_from_range_text,
    bar_seqs_from_reason_text,
    canonical_tree_questions,
    max_bar_seq_from_frame,
    parse_k_seq,
)
from pa_agent.ai.adjudicator._types import (
    Retryability,
    Stage2Request,
    StageDiagnostic,
)
from pa_agent.ai.cycle_enums import CYCLE_ENUM, CYCLE_ORDER
from pa_agent.ai.decision_tree import (
    normalize_bar_range,
    validate_bar_range_field,
    validate_stage2_trace_consistency,
)
from pa_agent.ai.prompts.schemas import STAGE2_SCHEMA
from pa_agent.util.trade_metrics import validate_order_trade_metrics

logger = logging.getLogger(__name__)

# ── Precompiled Stage 2 dual-schema validators ───────────────────────────────

try:
    import jsonschema  # type: ignore[import-untyped]

    _STAGE2_SCHEMA_NO_NEXT_BAR: dict[str, Any] = {
        **STAGE2_SCHEMA,
        "required": [
            key
            for key in STAGE2_SCHEMA.get("required", ())
            if key != "next_bar_prediction"
        ],
    }
    _STAGE2_VALIDATOR_FULL: Any = jsonschema.Draft7Validator(STAGE2_SCHEMA)
    _STAGE2_VALIDATOR_NO_NEXT_BAR: Any = jsonschema.Draft7Validator(
        _STAGE2_SCHEMA_NO_NEXT_BAR
    )
except ImportError:  # pragma: no cover - jsonschema is a core dependency
    _STAGE2_VALIDATOR_FULL = None
    _STAGE2_VALIDATOR_NO_NEXT_BAR = None

_FORMAT_RETRY_PREFIXES: tuple[str, ...] = (
    "decision_trace",
    "node_overrides",
    "bar_range",
    "next_bar_prediction",
    "next_cycle_prediction",
    "decision.reasoning",
)

_PLANNED_LIMIT_BOUNDARY_PATTERNS: frozenset[str] = frozenset(
    {
        "tr_boundary",
        "breakout_pullback",
        "h1",
        "h2",
        "l1",
        "l2",
        "wedge",
        "mtr",
    }
)

_OVERRIDE_TRACE_NODES: frozenset[str] = frozenset({"1.2", "2.3"})
_REASON_REQUIRED_NODE_IDS: frozenset[str] = frozenset({"10.3"})
_PRICE_IN_REASON_RE = re.compile(r"\d+(?:\.\d+)?")
_NO_ORDER_CHECK_FIELDS: tuple[str, ...] = (
    "entry_price",
    "take_profit_price",
    "take_profit_price_2",
    "stop_loss_price",
    "order_direction",
)


def _schema_retryability(field_path: str) -> Retryability:
    if any(field_path.startswith(prefix) or prefix in field_path for prefix in _FORMAT_RETRY_PREFIXES):
        return "format"
    return "semantic"


def _schema_hint_key(field_path: str) -> str | None:
    if field_path == "decision.reasoning":
        return "decision_reasoning_length"
    if field_path.startswith("decision_trace") and field_path.endswith(".answer"):
        return "decision_trace_answer"
    return None


def _feedback_target_for_path(field_path: str) -> str | None:
    for key in (
        "diagnosis_summary.cycle_position",
        "diagnosis_summary.direction",
        "diagnosis_summary",
        "cycle_position",
        "direction",
        "order_type",
        "next_bar_prediction",
        "next_cycle_prediction",
    ):
        if key in field_path:
            return key
    return None


def _check_schema(
    payload: Mapping[str, Any],
    *,
    include_next_bar_prediction: bool,
) -> list[StageDiagnostic]:
    validator = (
        _STAGE2_VALIDATOR_FULL
        if include_next_bar_prediction
        else _STAGE2_VALIDATOR_NO_NEXT_BAR
    )
    if validator is None:
        return []

    diagnostics: list[StageDiagnostic] = []
    for err in validator.iter_errors(payload):
        path = ".".join(str(p) for p in err.absolute_path) or (
            str(err.schema_path[-1]) if err.schema_path else ""
        )
        if err.validator == "required":
            missing_name = (
                err.message.split("'")[1] if "'" in err.message else str(path)
            )
            full_ref = f"{path}.{missing_name}" if err.absolute_path else missing_name
            diagnostics.append(
                StageDiagnostic(
                    kind="missing_field",
                    detail=missing_name,
                    retryability="format",
                    field_path=missing_name,
                    missing=True,
                    feedback_target=_feedback_target_for_path(full_ref),
                )
            )
            continue

        allowed = tuple(err.schema["enum"]) if "enum" in err.schema else ()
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


def _check_no_order_invariant(payload: Mapping[str, Any]) -> list[StageDiagnostic]:
    decision = payload.get("decision")
    if not isinstance(decision, Mapping):
        return []

    order_type = decision.get("order_type")
    diagnostics: list[StageDiagnostic] = []
    if order_type == "不下单":
        for field_name in _NO_ORDER_CHECK_FIELDS:
            if decision.get(field_name) is not None:
                diagnostics.append(
                    StageDiagnostic(
                        kind="no_order_invariant",
                        detail=f"order_type=不下单 requires {field_name} to be null",
                        retryability="semantic",
                        field_path=field_name,
                        allowed_values=(None,),
                        feedback_target="order_type",
                    )
                )
    elif order_type in TRADE_ORDER_TYPES:
        allowed_map: dict[str, tuple[Any, ...]] = {
            "entry_price": ("<finite number>",),
            "take_profit_price": ("<finite number>",),
            "take_profit_price_2": ("<finite number>",),
            "stop_loss_price": ("<finite number>",),
            "order_direction": ("做多", "做空"),
        }
        for field_name in _NO_ORDER_CHECK_FIELDS:
            if decision.get(field_name) is None:
                diagnostics.append(
                    StageDiagnostic(
                        kind="no_order_invariant",
                        detail=f"order_type={order_type} requires non-null {field_name}",
                        retryability="semantic",
                        field_path=field_name,
                        allowed_values=allowed_map[field_name],
                        feedback_target="order_type",
                    )
                )
    return diagnostics


def _check_breakout_order_basis(payload: Mapping[str, Any]) -> list[StageDiagnostic]:
    decision = payload.get("decision")
    if not isinstance(decision, Mapping) or decision.get("order_type") != "突破单":
        return []

    diagnostics: list[StageDiagnostic] = []
    direction = decision.get("order_direction")
    extreme = decision.get("entry_basis_extreme")

    if not decision.get("entry_basis_bar"):
        diagnostics.append(
            StageDiagnostic(
                kind="breakout_basis",
                detail="突破单必须提供 entry_basis_bar (如 K2)",
                retryability="semantic",
                field_path="decision.entry_basis_bar",
                allowed_values=("K{n}",),
            )
        )
    if extreme not in ("high", "low"):
        diagnostics.append(
            StageDiagnostic(
                kind="breakout_basis",
                detail="突破单必须提供 entry_basis_extreme (high/low)",
                retryability="semantic",
                field_path="decision.entry_basis_extreme",
                allowed_values=("high", "low"),
            )
        )
    if not decision.get("entry_rule"):
        diagnostics.append(
            StageDiagnostic(
                kind="breakout_basis",
                detail="突破单必须提供 entry_rule",
                retryability="semantic",
                field_path="decision.entry_rule",
                allowed_values=(
                    "做多突破单=依据K线高点上方1跳动",
                    "做空突破单=依据K线低点下方1跳动",
                ),
            )
        )
    if direction == "做多" and extreme == "low":
        diagnostics.append(
            StageDiagnostic(
                kind="breakout_basis",
                detail="做多突破单必须使用 high",
                retryability="semantic",
                field_path="decision.entry_basis_extreme",
                allowed_values=("做多突破单必须使用 high",),
            )
        )
    if direction == "做空" and extreme == "high":
        diagnostics.append(
            StageDiagnostic(
                kind="breakout_basis",
                detail="做空突破单必须使用 low",
                retryability="semantic",
                field_path="decision.entry_basis_extreme",
                allowed_values=("做空突破单必须使用 low",),
            )
        )
    return diagnostics


def _check_breakout_price_extreme(
    payload: Mapping[str, Any],
    kline_frame: Any = None,
) -> list[StageDiagnostic]:
    if kline_frame is None:
        return []
    decision = payload.get("decision")
    if not isinstance(decision, Mapping) or decision.get("order_type") != "突破单":
        return []

    basis = parse_k_seq(decision.get("entry_basis_bar"))
    if basis is None:
        return []
    bar = bar_by_seq(kline_frame, basis)
    if bar is None:
        return [
            StageDiagnostic(
                kind="breakout_price",
                detail=f"entry_basis_bar K{basis} not found in current K-line frame",
                retryability="semantic",
                field_path="decision.entry_basis_bar",
            )
        ]

    try:
        entry = float(decision.get("entry_price"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return []

    direction = decision.get("order_direction")
    extreme = decision.get("entry_basis_extreme")
    if direction == "做多" and extreme == "high" and entry <= float(bar.high):
        return [
            StageDiagnostic(
                kind="breakout_price",
                detail=(
                    f"做多突破单 entry_price={entry:.6g} must be above "
                    f"K{basis}.high={float(bar.high):.6g}"
                ),
                retryability="semantic",
                field_path="decision.entry_price",
            )
        ]
    if direction == "做空" and extreme == "low" and entry >= float(bar.low):
        return [
            StageDiagnostic(
                kind="breakout_price",
                detail=(
                    f"做空突破单 entry_price={entry:.6g} must be below "
                    f"K{basis}.low={float(bar.low):.6g}"
                ),
                retryability="semantic",
                field_path="decision.entry_price",
            )
        ]
    return []


def _all_stage2_reasons(payload: Mapping[str, Any]) -> str:
    parts: list[str] = []
    decision = payload.get("decision")
    if isinstance(decision, Mapping):
        for key in ("reasoning", "trade_confidence_reasoning", "risk_assessment"):
            parts.append(str(decision.get(key, "") or ""))
    for item in payload.get("decision_trace") or ():
        if isinstance(item, Mapping):
            parts.append(str(item.get("reason", "") or ""))
    return "\n".join(parts)


def _check_signal_chain(
    payload: Mapping[str, Any],
    kline_frame: Any = None,
    *,
    lenient: bool = False,
) -> list[StageDiagnostic]:
    decision = payload.get("decision")
    if not isinstance(decision, Mapping):
        return []
    order_type = decision.get("order_type")
    if order_type not in TRADE_ORDER_TYPES:
        return []

    bar_analysis = payload.get("bar_analysis")
    if not isinstance(bar_analysis, Mapping):
        return [
            StageDiagnostic(
                kind="signal_chain",
                detail="bar_analysis is required when placing an order",
                retryability="semantic",
                field_path="bar_analysis",
            )
        ]

    signal_bar = bar_analysis.get("signal_bar")
    entry_bar = bar_analysis.get("entry_bar")
    missing_diags: list[StageDiagnostic] = []
    if not isinstance(signal_bar, Mapping):
        missing_diags.append(
            StageDiagnostic(
                kind="signal_chain",
                detail="bar_analysis.signal_bar is required when placing an order",
                retryability="semantic",
                field_path="bar_analysis.signal_bar",
            )
        )
    if not isinstance(entry_bar, Mapping):
        missing_diags.append(
            StageDiagnostic(
                kind="signal_chain",
                detail="bar_analysis.entry_bar is required when placing an order",
                retryability="semantic",
                field_path="bar_analysis.entry_bar",
            )
        )
    if missing_diags:
        return missing_diags

    assert isinstance(signal_bar, Mapping) and isinstance(entry_bar, Mapping)
    diagnostics: list[StageDiagnostic] = []

    sig_seq = parse_k_seq(signal_bar.get("bar"))
    entry_seq = parse_k_seq(entry_bar.get("bar"))
    strength = str(entry_bar.get("strength", "") or "").strip().lower()
    freshness = str(entry_bar.get("freshness", "fresh")).strip().lower()
    quality = str(signal_bar.get("quality", "")).strip().lower()
    pattern = str(signal_bar.get("pattern", "") or "").strip().lower()
    pending_entry = (
        strength == "not_triggered"
        or freshness == "pending"
        or entry_bar.get("bar") is None
    )

    planned_without_signal = (
        pending_entry
        and order_type in ("限价单", "突破单")
        and quality == "invalid"
        and pattern in ("", "none", "not_triggered", "pending")
        and signal_bar.get("bar") is None
    )
    planned_limit_weak = (
        pending_entry
        and order_type == "限价单"
        and quality == "weak"
        and (
            signal_bar.get("bar") is None
            or pattern in ("", "none")
            or pattern in _PLANNED_LIMIT_BOUNDARY_PATTERNS
        )
    )
    planned_limit_invalid_boundary = (
        pending_entry
        and order_type == "限价单"
        and quality == "invalid"
        and pattern in _PLANNED_LIMIT_BOUNDARY_PATTERNS
        and signal_bar.get("bar") is None
    )
    planned_entry = (
        planned_without_signal or planned_limit_weak or planned_limit_invalid_boundary
    )

    if sig_seq is None and not planned_entry:
        diagnostics.append(
            StageDiagnostic(
                kind="signal_chain",
                detail="bar_analysis.signal_bar.bar must be a K{n} reference",
                retryability="semantic",
                field_path="bar_analysis.signal_bar.bar",
            )
        )
    if entry_seq is None and not pending_entry:
        diagnostics.append(
            StageDiagnostic(
                kind="signal_chain",
                detail="bar_analysis.entry_bar.bar must be a K{n} reference",
                retryability="semantic",
                field_path="bar_analysis.entry_bar.bar",
            )
        )
    if pending_entry and order_type == "市价单":
        diagnostics.append(
            StageDiagnostic(
                kind="signal_chain",
                detail="market order requires a concrete entry_bar.bar",
                retryability="semantic",
                field_path="bar_analysis.entry_bar.bar",
            )
        )
    if sig_seq is not None and entry_seq is not None and sig_seq <= entry_seq:
        diagnostics.append(
            StageDiagnostic(
                kind="signal_chain",
                detail=(
                    "signal_bar must be older than entry_bar "
                    f"(expected signal K seq > entry K seq, got K{sig_seq} and K{entry_seq})"
                ),
                retryability="semantic",
                field_path="bar_analysis.signal_bar.bar",
            )
        )
    if kline_frame is not None:
        for label, seq in (("signal_bar", sig_seq), ("entry_bar", entry_seq)):
            if seq is not None and bar_by_seq(kline_frame, seq) is None:
                diagnostics.append(
                    StageDiagnostic(
                        kind="signal_chain",
                        detail=f"bar_analysis.{label}.bar K{seq} not found in current K-line frame",
                        retryability="semantic",
                        field_path=f"bar_analysis.{label}.bar",
                    )
                )

    if not lenient and quality in ("weak", "invalid") and not planned_entry:
        reasons = _all_stage2_reasons(payload)
        if not any(token in reasons for token in EXPLICIT_S9_TRADABLE_TOKENS):
            diagnostics.append(
                StageDiagnostic(
                    kind="signal_chain",
                    detail=(
                        "weak/invalid signal_bar requires explicit §9 reasoning "
                        "for why the setup remains tradable"
                    ),
                    retryability="semantic",
                    field_path="bar_analysis.signal_bar.quality",
                )
            )

    follow = entry_bar.get("follow_through")
    no_follow = follow is False or str(follow).strip().lower() in (
        "false",
        "no",
        "failed",
    )
    trade_conf = decision.get("trade_confidence")
    try:
        trade_conf_num = int(trade_conf)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        trade_conf_num = 0
    if freshness in ("stale", "invalid") and not (lenient and pending_entry):
        diagnostics.append(
            StageDiagnostic(
                kind="signal_chain",
                detail="entry_bar.freshness stale/invalid cannot support a new order",
                retryability="semantic",
                field_path="bar_analysis.entry_bar.freshness",
            )
        )
    if not lenient and no_follow and not pending_entry and trade_conf_num >= 50:
        diagnostics.append(
            StageDiagnostic(
                kind="signal_chain",
                detail="entry_bar.follow_through=false/failed cannot support trade_confidence >= 50",
                retryability="semantic",
                field_path="bar_analysis.entry_bar.follow_through",
            )
        )
    return diagnostics


def _check_next_bar_prediction(payload: Mapping[str, Any]) -> list[StageDiagnostic]:
    pred = payload.get("next_bar_prediction")
    if pred is None:
        return []
    if not isinstance(pred, Mapping):
        return [
            StageDiagnostic(
                kind="prediction",
                detail="must be an object when present",
                retryability="format",
                field_path="next_bar_prediction",
                feedback_target="next_bar_prediction",
            )
        ]

    diagnostics: list[StageDiagnostic] = []
    unpredictable = bool(pred.get("unpredictable", False))
    if unpredictable:
        if pred.get("direction") is not None:
            diagnostics.append(
                StageDiagnostic(
                    kind="prediction",
                    detail="must be null when unpredictable=true",
                    retryability="format",
                    field_path="next_bar_prediction.direction",
                    feedback_target="next_bar_prediction",
                )
            )
        if pred.get("probabilities") is not None:
            diagnostics.append(
                StageDiagnostic(
                    kind="prediction",
                    detail="must be null when unpredictable=true",
                    retryability="format",
                    field_path="next_bar_prediction.probabilities",
                    feedback_target="next_bar_prediction",
                )
            )
        return diagnostics

    probs = pred.get("probabilities")
    if not isinstance(probs, Mapping):
        return [
            StageDiagnostic(
                kind="prediction",
                detail="must be an object when unpredictable=false",
                retryability="format",
                field_path="next_bar_prediction.probabilities",
                feedback_target="next_bar_prediction",
            )
        ]

    order = ("bullish", "bearish", "neutral")
    for key in order:
        value = probs.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or not (0 <= value <= 100):
            diagnostics.append(
                StageDiagnostic(
                    kind="prediction",
                    detail="must be int in [0, 100]",
                    retryability="format",
                    field_path=f"next_bar_prediction.probabilities.{key}",
                    feedback_target="next_bar_prediction",
                )
            )
    if diagnostics:
        return diagnostics

    total = int(probs["bullish"]) + int(probs["bearish"]) + int(probs["neutral"])
    if not (99 <= total <= 101):
        diagnostics.append(
            StageDiagnostic(
                kind="prediction",
                detail=f"sum={total}, must satisfy 99 <= sum <= 101",
                retryability="format",
                field_path="next_bar_prediction.probabilities",
                feedback_target="next_bar_prediction",
            )
        )

    max_value = max(int(probs[k]) for k in order)
    tied_winners = [k for k in order if int(probs[k]) == max_value]
    direction = pred.get("direction")
    if direction not in tied_winners:
        diagnostics.append(
            StageDiagnostic(
                kind="prediction",
                detail=(
                    f"expected one of {tied_winners} "
                    f"(argmax of probabilities), got {direction!r}"
                ),
                retryability="format",
                field_path="next_bar_prediction.direction",
                allowed_values=tuple(tied_winners),
                feedback_target="next_bar_prediction",
            )
        )
    return diagnostics


def _check_next_cycle_prediction(payload: Mapping[str, Any]) -> list[StageDiagnostic]:
    pred = payload.get("next_cycle_prediction")
    if pred is None:
        return []
    if not isinstance(pred, Mapping):
        return [
            StageDiagnostic(
                kind="prediction",
                detail="must be an object when present",
                retryability="format",
                field_path="next_cycle_prediction",
                feedback_target="next_cycle_prediction",
            )
        ]

    diagnostics: list[StageDiagnostic] = []
    unpredictable = bool(pred.get("unpredictable", False))
    if unpredictable:
        for key in ("cycle", "direction", "probabilities"):
            if pred.get(key) is not None:
                diagnostics.append(
                    StageDiagnostic(
                        kind="prediction",
                        detail="must be null when unpredictable=true",
                        retryability="format",
                        field_path=f"next_cycle_prediction.{key}",
                        feedback_target="next_cycle_prediction",
                    )
                )
        return diagnostics

    cycle = pred.get("cycle")
    if cycle not in CYCLE_ENUM:
        diagnostics.append(
            StageDiagnostic(
                kind="prediction",
                detail=(
                    f"{cycle!r} is not a valid cycle enum value; "
                    f"expected one of {list(CYCLE_ENUM)}"
                ),
                retryability="format",
                field_path="next_cycle_prediction.cycle",
                allowed_values=tuple(CYCLE_ENUM),
                feedback_target="next_cycle_prediction",
            )
        )

    probs = pred.get("probabilities")
    if not isinstance(probs, Mapping):
        diagnostics.append(
            StageDiagnostic(
                kind="prediction",
                detail="must be an object when unpredictable=false",
                retryability="format",
                field_path="next_cycle_prediction.probabilities",
                feedback_target="next_cycle_prediction",
            )
        )
        return diagnostics

    for key in CYCLE_ORDER:
        value = probs.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or not (0 <= value <= 100):
            diagnostics.append(
                StageDiagnostic(
                    kind="prediction",
                    detail="must be int in [0, 100]",
                    retryability="format",
                    field_path=f"next_cycle_prediction.probabilities.{key}",
                    feedback_target="next_cycle_prediction",
                )
            )
    if diagnostics:
        return diagnostics

    total = sum(int(probs[k]) for k in CYCLE_ORDER)
    if not (99 <= total <= 101):
        diagnostics.append(
            StageDiagnostic(
                kind="prediction",
                detail=f"sum={total}, must satisfy 99 <= sum <= 101",
                retryability="format",
                field_path="next_cycle_prediction.probabilities",
                feedback_target="next_cycle_prediction",
            )
        )

    max_value = max(int(probs[k]) for k in CYCLE_ORDER)
    tied_winners = [k for k in CYCLE_ORDER if int(probs[k]) == max_value]
    if cycle not in tied_winners:
        diagnostics.append(
            StageDiagnostic(
                kind="prediction",
                detail=(
                    f"expected one of {tied_winners} "
                    f"(argmax of probabilities), got {cycle!r}"
                ),
                retryability="format",
                field_path="next_cycle_prediction.cycle",
                allowed_values=tuple(tied_winners),
                feedback_target="next_cycle_prediction",
            )
        )
    return diagnostics


def _check_trade_metrics(
    payload: Mapping[str, Any],
    *,
    decision_stance: str | None = None,
    kline_frame: Any = None,
) -> list[StageDiagnostic]:
    decision = payload.get("decision")
    if not isinstance(decision, Mapping):
        return []
    # Strictly read-only: apply_rr_cap_adjustment=False prevents any stop mutation!
    errors = validate_order_trade_metrics(
        dict(decision),
        decision_stance=decision_stance,
        kline_frame=kline_frame,
        bar_analysis=dict(payload["bar_analysis"])
        if isinstance(payload.get("bar_analysis"), Mapping)
        else None,
        apply_rr_cap_adjustment=False,
    )
    return [
        StageDiagnostic(
            kind="trade_metrics",
            detail=msg,
            retryability="never",
            field_path="decision",
        )
        for msg in errors
    ]


# ── Read-only Stage 2 trace consistency & cross-stage coherence ──────────────


def _stage2_trace_documents_override(
    decision_trace: Sequence[Any] | None,
    *,
    field: str,
    new_value: str,
) -> bool:
    if not isinstance(decision_trace, list):
        return False
    for item in decision_trace:
        if not isinstance(item, Mapping):
            continue
        nid = str(item.get("node_id", "")).strip()
        if nid not in _OVERRIDE_TRACE_NODES:
            continue
        branch = str(item.get("branch", "") or "").strip().lower()
        reason = str(item.get("reason", "") or "").lower()
        if field == "cycle_position" and nid == "1.2":
            if branch == new_value or new_value in reason:
                return True
        if field == "direction" and nid == "2.3":
            if branch == new_value or new_value in reason:
                return True
    return False


def _check_trace_bars_in_frame(
    trace: Sequence[Any],
    *,
    kline_frame: Any,
    path_prefix: str,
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
        br = normalize_bar_range(dict(item), default_max_seq=max_seq)
        if not br or br in ("不适用", "—", "全局"):
            continue
        for seq in sorted(bar_seqs_from_range_text(br)):
            if seq < 1 or seq > max_seq:
                diagnostics.append(
                    StageDiagnostic(
                        kind="stage2_coherence",
                        detail=(
                            f"{path_prefix}[{i}]: bar_range {br} references K{seq}, "
                            f"but frame only has K1..K{max_seq}"
                        ),
                        retryability="semantic",
                        field_path=f"{path_prefix}.{i}.bar_range",
                    )
                )
    return diagnostics


def _check_duplicate_bar_ranges(
    trace: Sequence[Any],
    *,
    path_prefix: str,
    min_items: int = 5,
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
    if len(ranges) < min_items:
        return []
    if len(set(ranges)) == 1:
        return [
            StageDiagnostic(
                kind="stage2_coherence",
                detail=(
                    f"{path_prefix}: {len(ranges)} nodes share identical bar_range "
                    f"{ranges[0]!r}; each node should cite the K-lines it actually used"
                ),
                retryability="semantic",
                field_path=path_prefix,
            )
        ]
    return []


def _check_stage2_section9(
    payload: Mapping[str, Any],
    decision_trace: Sequence[Any],
) -> list[StageDiagnostic]:
    decision = payload.get("decision")
    if not isinstance(decision, Mapping):
        return []
    if decision.get("order_type") not in TRADE_ORDER_TYPES:
        return []

    diagnostics: list[StageDiagnostic] = []
    node_ids = [
        str(x.get("node_id", ""))
        for x in decision_trace
        if isinstance(x, Mapping)
    ]
    has_section_9 = any(n.startswith("9.") for n in node_ids)
    if not has_section_9:
        diagnostics.append(
            StageDiagnostic(
                kind="stage2_coherence",
                detail="placing an order requires at least one decision_trace node in §9 (9.x)",
                retryability="semantic",
                field_path="decision_trace",
            )
        )

    idx_9 = next((i for i, n in enumerate(node_ids) if n.startswith("9.")), -1)
    idx_101 = next((i for i, n in enumerate(node_ids) if n == "10.1"), -1)
    if idx_9 >= 0 and idx_101 >= 0 and idx_9 > idx_101:
        diagnostics.append(
            StageDiagnostic(
                kind="stage2_coherence",
                detail="§9 入场信号 nodes must appear before §10.1 止损",
                retryability="semantic",
                field_path="decision_trace",
            )
        )

    bar_analysis = payload.get("bar_analysis")
    if isinstance(bar_analysis, Mapping):
        signal_bar = bar_analysis.get("signal_bar")
        if isinstance(signal_bar, Mapping):
            quality = str(signal_bar.get("quality", "") or "").strip().lower()
            if quality in ("weak", "invalid") and not has_section_9:
                diagnostics.append(
                    StageDiagnostic(
                        kind="stage2_coherence",
                        detail="weak/invalid signal_bar requires §9 decision_trace nodes",
                        retryability="semantic",
                        field_path="decision_trace",
                    )
                )
    return diagnostics


def _has_genuine_section14_violation(trace: Any) -> bool:
    if not isinstance(trace, list):
        return False
    for item in trace:
        if not isinstance(item, Mapping):
            continue
        if not str(item.get("node_id", "")).strip().startswith("14"):
            continue
        if str(item.get("answer", "")).strip() != "是":
            continue
        reason = str(item.get("reason", "") or "")
        if any(phrase in reason for phrase in SECTION_14_DENIAL_PHRASES):
            continue
        return True
    return False


def _check_stage2_trace_consistency(payload: Mapping[str, Any]) -> list[StageDiagnostic]:
    # decision_tree._node_sort_key only ranks chapters 3..14 (giving 1.x/2.x rank 999).
    # Build a read-only view excluding Stage-1 override reference nodes (1.x/2.x) when
    # other Stage-2 nodes are present so documented 1.2/2.3 overrides at the front of
    # decision_trace do not trigger a false chapter-order error.
    view: dict[str, Any] = dict(payload)
    raw_trace = payload.get("decision_trace")
    override_items: list[tuple[int, Mapping[str, Any]]] = []
    if isinstance(raw_trace, list):
        stage2_only = []
        for idx, item in enumerate(raw_trace):
            if isinstance(item, Mapping) and str(item.get("node_id", "")).strip().startswith(
                ("1.", "2.")
            ):
                override_items.append((idx, item))
            else:
                stage2_only.append(item)
        if override_items and stage2_only:
            view["decision_trace"] = stage2_only

    messages = validate_stage2_trace_consistency(view)
    for idx, item in override_items:
        if not item.get("_auto_injected"):
            messages.extend(validate_bar_range_field(dict(item), f"decision_trace[{idx}]"))

    sec14_violated = _has_genuine_section14_violation(raw_trace)
    diagnostics: list[StageDiagnostic] = []
    for msg in messages:
        is_section14 = "§14" in msg or (
            sec14_violated and 'cannot pair with terminal.outcome "trade"' in msg
        )
        retryability: Retryability = "never" if is_section14 else "semantic"
        field_path = "terminal" if "terminal" in msg else "decision_trace"
        diagnostics.append(
            StageDiagnostic(
                kind="trace_structure",
                detail=msg,
                retryability=retryability,
                field_path=field_path,
            )
        )
    return diagnostics


def _check_stage2_coherence_readonly(
    payload: Mapping[str, Any],
    stage1: Mapping[str, Any],
    *,
    kline_frame: Any = None,
) -> list[StageDiagnostic]:
    """Strictly read-only Stage 2 cross-stage coherence rules (ZERO mutation)."""
    if payload.get("gate_shortcircuited"):
        return []

    diagnostics: list[StageDiagnostic] = []
    is_auto_stub = bool(payload.get("_auto_stub"))
    trace = payload.get("decision_trace")

    summary = payload.get("diagnosis_summary")
    if isinstance(summary, Mapping) and not is_auto_stub:
        s1_cycle = str(stage1.get("cycle_position", "") or "").strip().lower()
        s2_cycle = str(summary.get("cycle_position", "") or "").strip().lower()
        if s1_cycle and s2_cycle and s1_cycle != s2_cycle:
            if not (s1_cycle in s2_cycle or s2_cycle in s1_cycle):
                if not _stage2_trace_documents_override(
                    trace if isinstance(trace, list) else None,
                    field="cycle_position",
                    new_value=s2_cycle,
                ):
                    diagnostics.append(
                        StageDiagnostic(
                            kind="stage2_coherence",
                            detail=(
                                f"diagnosis_summary.cycle_position={s2_cycle!r} differs from "
                                f"stage1 {s1_cycle!r}; decision_trace must include node 1.2 "
                                "documenting the change"
                            ),
                            retryability="semantic",
                            field_path="diagnosis_summary.cycle_position",
                            feedback_target="diagnosis_summary.cycle_position",
                        )
                    )

        s1_dir = str(stage1.get("direction", "") or "").strip().lower()
        s2_dir = str(summary.get("direction", "") or "").strip().lower()
        if (
            s1_dir
            and s2_dir
            and s1_dir != s2_dir
            and not (s2_dir == "neutral" and s2_cycle in RANGE_CYCLES)
            and s1_dir != "neutral"
            and not _stage2_trace_documents_override(
                trace if isinstance(trace, list) else None,
                field="direction",
                new_value=s2_dir,
            )
        ):
            diagnostics.append(
                StageDiagnostic(
                    kind="stage2_coherence",
                    detail=(
                        f"diagnosis_summary.direction={s2_dir!r} differs from "
                        f"stage1 {s1_dir!r}; decision_trace must include node 2.3 "
                        "documenting the change"
                    ),
                    retryability="semantic",
                    field_path="diagnosis_summary.direction",
                    feedback_target="diagnosis_summary.direction",
                )
            )

    decision = payload.get("decision")
    if isinstance(decision, Mapping) and not is_auto_stub:
        order_type = decision.get("order_type")
        order_dir = decision.get("order_direction")
        s1_dir = str(stage1.get("direction", "") or "").strip().lower()
        if order_type in TRADE_ORDER_TYPES and order_dir in ORDER_DIRECTIONS:
            needed_dir = "bearish" if order_dir == "做空" else "bullish"
            has_23_override = _stage2_trace_documents_override(
                trace if isinstance(trace, list) else None,
                field="direction",
                new_value=needed_dir,
            )
            if not has_23_override:
                if s1_dir == "bullish" and order_dir == "做空":
                    diagnostics.append(
                        StageDiagnostic(
                            kind="stage2_coherence",
                            detail=(
                                "order_direction 做空 conflicts with stage1 direction=bullish "
                                "(unless explicitly reversing; state in reasoning/trace)"
                            ),
                            retryability="never",
                            field_path="decision.order_direction",
                        )
                    )
                if s1_dir == "bearish" and order_dir == "做多":
                    diagnostics.append(
                        StageDiagnostic(
                            kind="stage2_coherence",
                            detail="order_direction 做多 conflicts with stage1 direction=bearish",
                            retryability="never",
                            field_path="decision.order_direction",
                        )
                    )

    if isinstance(trace, list):
        for i, item in enumerate(trace):
            if isinstance(item, Mapping):
                for msg in validate_bar_range_field(dict(item), f"decision_trace[{i}]"):
                    diagnostics.append(
                        StageDiagnostic(
                            kind="stage2_coherence",
                            detail=msg,
                            retryability="semantic",
                            field_path=f"decision_trace.{i}.bar_range",
                        )
                    )
        diagnostics.extend(
            _check_trace_bars_in_frame(
                trace, kline_frame=kline_frame, path_prefix="decision_trace"
            )
        )
        diagnostics.extend(
            _check_duplicate_bar_ranges(
                trace, path_prefix="decision_trace", min_items=5
            )
        )
        diagnostics.extend(_check_stage2_section9(payload, trace))

    return diagnostics


# ── Read-only Stage 2 trace & order-trace semantic checks ────────────────────


def _normalize_question_text(text: str) -> str:
    s = (text or "").strip().lower()
    s = re.sub(r"\s+", "", s)
    s = s.replace("alwaysin", "always_in").replace("always_in", "always_in")
    s = s.replace("支撑", "支持")
    return s


def _channel_direction_question_ok(question: str) -> bool:
    qn = _normalize_question_text(question)
    return "通道方向" in qn and ("上涨" in qn or "下跌" in qn)


def _question_matches_tree(expected: str, question: str, *, node_id: str = "") -> bool:
    if not expected or not question:
        return True
    if question.startswith("节点"):
        return True
    if node_id == "4.2" and _channel_direction_question_ok(question):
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


def _check_stage2_trace_semantics(trace: Sequence[Any]) -> list[StageDiagnostic]:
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
        if nid in _REASON_REQUIRED_NODE_IDS:
            if not reason:
                diagnostics.append(
                    StageDiagnostic(
                        kind="trace_semantic",
                        detail=f"decision_trace[{i}].reason: required non-empty string",
                        retryability="semantic",
                        field_path=f"decision_trace.{i}.reason",
                    )
                )
            elif reason in BOILERPLATE_TRACE_REASONS:
                diagnostics.append(
                    StageDiagnostic(
                        kind="trace_semantic",
                        detail=f"decision_trace[{i}].reason: boilerplate text not allowed",
                        retryability="semantic",
                        field_path=f"decision_trace.{i}.reason",
                    )
                )
        elif reason and reason in BOILERPLATE_TRACE_REASONS:
            diagnostics.append(
                StageDiagnostic(
                    kind="trace_semantic",
                    detail=f"decision_trace[{i}].reason: boilerplate text not allowed",
                    retryability="semantic",
                    field_path=f"decision_trace.{i}.reason",
                )
            )

        if reason:
            if reason in reasons_seen:
                diagnostics.append(
                    StageDiagnostic(
                        kind="trace_semantic",
                        detail=f"decision_trace[{i}].reason: duplicate reason text across trace nodes",
                        retryability="semantic",
                        field_path=f"decision_trace.{i}.reason",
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
                            f"decision_trace[{i}]: reason cites K-lines outside bar_range {br!r} "
                            f"(extra: {', '.join(f'K{s}' for s in outside)})"
                        ),
                        retryability="semantic",
                        field_path=f"decision_trace.{i}.bar_range",
                    )
                )

        if nid and nid in node_questions:
            expected = node_questions[nid]
            question = str(item.get("question", "") or "").strip()
            if question and expected and not _question_matches_tree(
                expected, question, node_id=nid
            ):
                diagnostics.append(
                    StageDiagnostic(
                        kind="trace_semantic",
                        detail=(
                            f"decision_trace[{i}].question: should match decision tree "
                            f"node {nid} (canonical: {expected[:24]}…)"
                        ),
                        retryability="semantic",
                        field_path=f"decision_trace.{i}.question",
                    )
                )

    return diagnostics


def _check_stage2_order_trace_semantics(payload: Mapping[str, Any]) -> list[StageDiagnostic]:
    decision = payload.get("decision")
    if not isinstance(decision, Mapping):
        return []
    order_type = decision.get("order_type")
    if order_type not in TRADE_ORDER_TYPES:
        return []

    trace = payload.get("decision_trace")
    if not isinstance(trace, list):
        return [
            StageDiagnostic(
                kind="trace_semantic",
                detail="decision_trace: required list when placing an order",
                retryability="semantic",
                field_path="decision_trace",
            )
        ]

    diagnostics: list[StageDiagnostic] = []
    node_ids = [
        str(x.get("node_id", ""))
        for x in trace
        if isinstance(x, Mapping) and x.get("node_id")
    ]
    if not any(n.startswith("9.") for n in node_ids):
        diagnostics.append(
            StageDiagnostic(
                kind="trace_semantic",
                detail="placing an order requires decision_trace nodes in §9 (9.x)",
                retryability="semantic",
                field_path="decision_trace",
            )
        )

    item_90 = next(
        (x for x in trace if isinstance(x, Mapping) and str(x.get("node_id")) == "9.0"),
        None,
    )
    item_90p = next(
        (x for x in trace if isinstance(x, Mapping) and str(x.get("node_id")) == "9.0P"),
        None,
    )
    if (
        order_type == "限价单"
        and isinstance(item_90, Mapping)
        and str(item_90.get("answer", "") or "").strip() in ("否", "等待")
        and not (
            isinstance(item_90p, Mapping)
            and str(item_90p.get("answer", "") or "").strip() == "是"
        )
    ):
        diagnostics.append(
            StageDiagnostic(
                kind="trace_semantic",
                detail="limit order with §9.0=否/等待 requires §9.0P=是 (background limit path)",
                retryability="semantic",
                field_path="decision_trace",
            )
        )

    for required in ("10.1", "10.2", "10.3"):
        if required not in node_ids:
            diagnostics.append(
                StageDiagnostic(
                    kind="trace_semantic",
                    detail=f"placing an order requires decision_trace node {required}",
                    retryability="semantic",
                    field_path="decision_trace",
                )
            )

    item_103 = next(
        (x for x in trace if isinstance(x, Mapping) and str(x.get("node_id")) == "10.3"),
        None,
    )
    if isinstance(item_103, Mapping):
        reason = str(item_103.get("reason", "") or "")
        if not _PRICE_IN_REASON_RE.search(reason):
            diagnostics.append(
                StageDiagnostic(
                    kind="trace_semantic",
                    detail=(
                        "decision_trace[10.3].reason must mention numeric "
                        "entry/stop/target or equation values used"
                    ),
                    retryability="semantic",
                    field_path="decision_trace",
                )
            )
    return diagnostics


# ── Public Phase-3 entry point ───────────────────────────────────────────────


def evaluate_stage2_rules(
    payload: Mapping[str, Any],
    request: Stage2Request,
    settings: Any,
) -> tuple[StageDiagnostic, ...]:
    """Run all strictly read-only Stage 2 rule evaluators and return typed diagnostics."""
    norm_mode = str(getattr(settings, "normalization_mode", "strict") or "strict")
    diagnostics: list[StageDiagnostic] = []

    diagnostics.extend(
        _check_schema(
            payload,
            include_next_bar_prediction=request.include_next_bar_prediction,
        )
    )
    diagnostics.extend(_check_no_order_invariant(payload))
    diagnostics.extend(_check_breakout_order_basis(payload))
    diagnostics.extend(_check_breakout_price_extreme(payload, request.kline_frame))
    diagnostics.extend(
        _check_signal_chain(
            payload,
            request.kline_frame,
            lenient=norm_mode == "lenient",
        )
    )
    if request.include_next_bar_prediction:
        diagnostics.extend(_check_next_bar_prediction(payload))
    diagnostics.extend(_check_next_cycle_prediction(payload))
    diagnostics.extend(
        _check_trade_metrics(
            payload,
            decision_stance=request.decision_stance,
            kline_frame=request.kline_frame,
        )
    )

    if getattr(settings, "stage2_coherence_checks", False):
        diagnostics.extend(_check_stage2_trace_consistency(payload))
        if isinstance(request.stage1_diagnosis, Mapping):
            diagnostics.extend(
                _check_stage2_coherence_readonly(
                    payload,
                    request.stage1_diagnosis,
                    kline_frame=request.kline_frame,
                )
            )

    if getattr(settings, "trace_semantic_checks", False):
        decision_trace = payload.get("decision_trace")
        if isinstance(decision_trace, list):
            diagnostics.extend(_check_stage2_trace_semantics(decision_trace))
        diagnostics.extend(_check_stage2_order_trace_semantics(payload))

    return tuple(diagnostics)
