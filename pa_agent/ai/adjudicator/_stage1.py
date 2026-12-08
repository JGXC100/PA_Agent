"""Stage 1 (Market Diagnosis) single-shot adjudication entry point (stub for T2)."""
from __future__ import annotations

from typing import Any

from pa_agent.ai.adjudicator._syntax import SyntaxFailure, parse_stage_json
from pa_agent.ai.adjudicator._types import (
    AttemptResult,
    NormalizeResult,
    Stage1Request,
)


def normalize_stage1_payload(
    obj: dict[str, Any],
    request: Stage1Request,
    settings: Any,
) -> NormalizeResult:
    """Normalize a parsed Stage 1 dict on a fresh deep copy (implemented in T2)."""
    raise NotImplementedError("Stage 1 normalization is implemented in T2 (#13)")


def adjudicate_stage1_attempt(
    raw_text: str,
    request: Stage1Request,
    settings: Any,
) -> AttemptResult:
    """Run one single-shot Stage 1 adjudication attempt.

    Phase 1 (syntax / plain-text / quota classification) runs immediately;
    Phase 2/3 (normalization + read-only rules) plug in via T2 (#13).
    """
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
    raise NotImplementedError("Stage 1 normalization and rules are implemented in T2 (#13)")
