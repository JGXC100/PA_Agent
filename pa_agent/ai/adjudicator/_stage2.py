"""Stage 2 (Trading Decision) single-shot adjudication and display helper."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pa_agent.ai.adjudicator._stage2_norm import (
    complete_stage2_predictions,
    normalize_stage2,
)
from pa_agent.ai.adjudicator._stage2_rules import evaluate_stage2_rules
from pa_agent.ai.adjudicator._syntax import SyntaxFailure, parse_stage_json
from pa_agent.ai.adjudicator._types import (
    AttemptResult,
    NormalizeResult,
    Stage2Request,
)


def normalize_stage2_payload(
    obj: dict[str, Any],
    request: Stage2Request,
    settings: Any,
) -> NormalizeResult:
    """Normalize a parsed Stage 2 dict on a fresh deep copy."""
    return normalize_stage2(obj, request, settings)


def adjudicate_stage2_attempt(
    raw_text: str,
    request: Stage2Request,
    settings: Any,
) -> AttemptResult:
    """Run one single-shot Stage 2 adjudication attempt (Phases 1 → 2 → 3)."""
    parsed = parse_stage_json(
        raw_text,
        stage="stage2",
        disable_truncation_repair=True,
    )
    if isinstance(parsed, SyntaxFailure):
        return AttemptResult(
            ok=False,
            stage="stage2",
            raw_text=parsed.raw_text,
            category=parsed.category,
            diagnostics=(parsed.diagnostic,),
            parse_position=parsed.parse_position,
            base_message=parsed.base_message,
        )

    norm = normalize_stage2_payload(parsed.obj, request, settings)
    all_repairs = (*parsed.repairs, *norm.repairs)
    diagnostics = evaluate_stage2_rules(norm.payload, request, settings)

    if not diagnostics:
        return AttemptResult(
            ok=True,
            stage="stage2",
            raw_text=parsed.raw_text,
            payload=norm.payload,
            parsed_raw=parsed.obj,
            repairs=all_repairs,
        )

    has_missing = any(d.missing for d in diagnostics)
    has_non_missing = any(not d.missing for d in diagnostics)
    category: Literal["b", "c"] = "b" if (has_missing and not has_non_missing) else "c"
    schema_count = sum(1 for d in diagnostics if d.kind in ("missing_field", "schema"))
    first_detail = diagnostics[0].detail[:120] if diagnostics else "custom validation failed"
    base_message = f"{schema_count} schema error(s): {first_detail}"

    return AttemptResult(
        ok=False,
        stage="stage2",
        raw_text=parsed.raw_text,
        payload=norm.payload,
        parsed_raw=parsed.obj,
        category=category,
        diagnostics=diagnostics,
        repairs=all_repairs,
        base_message=base_message,
    )


def complete_stage2_for_display(
    stage2_data: Mapping[str, Any],
    *,
    stage1_diagnosis: Mapping[str, Any] | None = None,
    include_next_bar_prediction: bool = True,
) -> dict[str, Any]:
    """Return a non-mutated copy of Stage 2 data with display predictions filled/stripped."""
    return complete_stage2_predictions(
        stage2_data,
        stage1_diagnosis=stage1_diagnosis,
        include_next_bar_prediction=include_next_bar_prediction,
    )
