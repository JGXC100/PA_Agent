"""Shared StageAdjudicator instances for integration and caller tests."""
from __future__ import annotations

from pa_agent.ai.adjudicator import FormatAssistantTurn, StageAdjudicator
from pa_agent.config.settings import ValidationSettings


def schema_test_adjudicator(
    validation_settings: ValidationSettings | None = None,
    *,
    format_assistant_turn: FormatAssistantTurn | None = None,
) -> StageAdjudicator:
    """Lenient normalization + no trace semantics (schema/coherence focus)."""
    if validation_settings is None:
        validation_settings = ValidationSettings(
            normalization_mode="lenient",
            trace_semantic_checks=False,
            strict_bar_by_bar_features=False,
            disable_truncation_repair=False,
        )
    return StageAdjudicator(
        validation_settings,
        format_assistant_turn=format_assistant_turn,
    )


def strict_test_adjudicator(
    *,
    format_assistant_turn: FormatAssistantTurn | None = None,
) -> StageAdjudicator:
    """Strict normalization with default production validation settings."""
    return StageAdjudicator(
        ValidationSettings(normalization_mode="strict"),
        format_assistant_turn=format_assistant_turn,
    )
