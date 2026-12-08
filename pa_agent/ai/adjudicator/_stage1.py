"""Stage 1 (Market Diagnosis) single-shot adjudication pipeline."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pa_agent.ai.adjudicator._stage1_norm import normalize_stage1_payload
from pa_agent.ai.adjudicator._stage1_rules import evaluate_stage1_rules
from pa_agent.ai.adjudicator._syntax import SyntaxFailure, parse_stage_json
from pa_agent.ai.adjudicator._types import (
    AttemptResult,
    FailureCategory,
    NormalizeResult,
    Stage1Request,
    StageDiagnostic,
)

__all__ = ["normalize_stage1_payload", "adjudicate_stage1_attempt"]


def _build_base_message(diagnostics: Sequence[StageDiagnostic]) -> str:
    schema_count = sum(
        1 for d in diagnostics if d.kind in ("missing_field", "schema")
    )
    first = diagnostics[0].detail[:120] if diagnostics else "validation failed"
    if schema_count > 0:
        return f"{schema_count} schema error(s): {first}"
    return f"{len(diagnostics)} validation error(s): {first}"


def adjudicate_stage1_attempt(
    raw_text: str,
    request: Stage1Request,
    settings: Any,
) -> AttemptResult:
    """Run one single-shot Stage 1 adjudication attempt (Phases 1 -> 2 -> 3)."""
    parsed = parse_stage_json(
        raw_text,
        stage="stage1",
        disable_truncation_repair=bool(
            getattr(settings, "disable_truncation_repair", False)
        ),
    )
    if isinstance(parsed, SyntaxFailure):
        return AttemptResult(
            ok=False,
            stage="stage1",
            raw_text=parsed.raw_text,
            category=parsed.category,
            diagnostics=(parsed.diagnostic,),
            parse_position=parsed.parse_position,
            base_message=parsed.base_message,
        )

    norm_result: NormalizeResult = normalize_stage1_payload(
        parsed.obj,
        request,
        settings,
    )
    repairs = parsed.repairs + norm_result.repairs

    diagnostics = evaluate_stage1_rules(norm_result.payload, request, settings)
    if not diagnostics:
        return AttemptResult(
            ok=True,
            stage="stage1",
            raw_text=parsed.raw_text,
            payload=norm_result.payload,
            parsed_raw=parsed.obj,
            repairs=repairs,
        )

    category: FailureCategory = "b" if all(d.missing for d in diagnostics) else "c"
    return AttemptResult(
        ok=False,
        stage="stage1",
        raw_text=parsed.raw_text,
        payload=norm_result.payload,
        parsed_raw=parsed.obj,
        category=category,
        diagnostics=diagnostics,
        repairs=repairs,
        base_message=_build_base_message(diagnostics),
    )
