"""Stage 2 (Trading Decision) single-shot adjudication pipeline."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from pa_agent.ai.adjudicator._stage2_norm import normalize_stage2
from pa_agent.ai.adjudicator._stage2_rules import evaluate_stage2_rules
from pa_agent.ai.adjudicator._syntax import SyntaxFailure, parse_stage_json
from pa_agent.ai.adjudicator._types import (
    AttemptResult,
    Stage2Request,
    StageDiagnostic,
)


def _build_base_message(diagnostics: Sequence[StageDiagnostic]) -> str:
    schema_count = sum(1 for d in diagnostics if d.kind in ("missing_field", "schema"))
    first_detail = diagnostics[0].detail[:120] if diagnostics else "validation failed"
    if schema_count > 0:
        return f"{schema_count} schema error(s): {first_detail}"
    return f"{len(diagnostics)} validation error(s): {first_detail}"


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

    norm = normalize_stage2(parsed.obj, request, settings)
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

    return AttemptResult(
        ok=False,
        stage="stage2",
        raw_text=parsed.raw_text,
        payload=norm.payload,
        parsed_raw=parsed.obj,
        category=category,
        diagnostics=diagnostics,
        repairs=all_repairs,
        base_message=_build_base_message(diagnostics),
    )
