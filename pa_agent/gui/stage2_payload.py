"""Helpers to merge stage-2 JSON for UI panels."""
from __future__ import annotations

import copy
from typing import Any


def merge_stage2_for_panels(s2_full: dict[str, Any] | None) -> dict[str, Any]:
    """Merge top-level prediction fields into the inner decision dict for panels."""
    if not isinstance(s2_full, dict):
        return {}
    inner = s2_full.get("decision")
    payload: dict[str, Any] = dict(inner) if isinstance(inner, dict) else {}
    for key in ("next_bar_prediction", "next_cycle_prediction", "trace_source", "diagnosis_summary", "model_decision", "decision_adjustment"):
        if key in s2_full:
            payload[key] = s2_full[key]
    return payload


def prepare_stage2_for_ui(
    s2_full: dict[str, Any] | None,
    *,
    stage1_json: dict[str, Any] | None = None,
    skip_next_bar: bool = False,
) -> dict[str, Any]:
    """Normalize / synthesize predictions for display (e.g. demo replay of old records)."""
    if not isinstance(s2_full, dict):
        return {}
    out = copy.deepcopy(s2_full)
    from pa_agent.ai.decision_display import repair_legacy_display

    repair_legacy_display(out)
    from pa_agent.ai.adjudicator import complete_stage2_for_display

    completed = complete_stage2_for_display(
        out,
        stage1_diagnosis=stage1_json,
        include_next_bar_prediction=not skip_next_bar,
    )
    return merge_stage2_for_panels(completed)
