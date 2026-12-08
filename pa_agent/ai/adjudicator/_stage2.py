"""Stage 2 (Trading Decision) single-shot adjudication and display helper (stub for T3)."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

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
    """Normalize a parsed Stage 2 dict on a fresh deep copy (implemented in T3)."""
    raise NotImplementedError("Stage 2 normalization is implemented in T3 (#14)")


def adjudicate_stage2_attempt(
    raw_text: str,
    request: Stage2Request,
    settings: Any,
) -> AttemptResult:
    """Run one single-shot Stage 2 adjudication attempt.

    Phase 1 (syntax / plain-text / quota classification) runs immediately;
    Phase 2/3 (normalization + read-only rules) plug in via T3 (#14).
    """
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
    raise NotImplementedError("Stage 2 normalization and rules are implemented in T3 (#14)")


def complete_stage2_for_display(
    stage2_data: Mapping[str, Any],
    *,
    stage1_diagnosis: Mapping[str, Any] | None = None,
    include_next_bar_prediction: bool = True,
) -> dict[str, Any]:
    """Return a non-mutated copy of Stage 2 data with display predictions filled/stripped.

    Implemented in T3 (#14).
    """
    raise NotImplementedError("complete_stage2_for_display is implemented in T3 (#14)")
