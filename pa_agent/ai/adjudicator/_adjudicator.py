"""StageAdjudicator facade dispatching Stage 1 / Stage 2 and continuation retry."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pa_agent.ai.adjudicator._retry import (
    adjudicate_with_retry,
    extract_reply_fields,
    outcome_from_attempt,
)
from pa_agent.ai.adjudicator._stage1 import adjudicate_stage1_attempt
from pa_agent.ai.adjudicator._stage2 import adjudicate_stage2_attempt
from pa_agent.ai.adjudicator._stage2_norm import complete_stage2_predictions
from pa_agent.ai.adjudicator._types import (
    AttemptResult,
    FormatAssistantTurn,
    ModelReply,
    RetrySession,
    Stage1Request,
    Stage2Request,
    StageOutcome,
    default_format_assistant_turn,
)
from pa_agent.config.settings import ValidationSettings


class StageAdjudicator:
    """Unified authority for Stage 1 and Stage 2 post-LLM adjudication."""

    def __init__(
        self,
        validation_settings: ValidationSettings | None = None,
        *,
        format_assistant_turn: FormatAssistantTurn | None = None,
    ) -> None:
        self._validation = (
            validation_settings if validation_settings is not None else ValidationSettings()
        )
        self._format_assistant_turn: FormatAssistantTurn = (
            format_assistant_turn or default_format_assistant_turn
        )

    def adjudicate(
        self,
        reply: str | ModelReply,
        request: Stage1Request | Stage2Request,
        *,
        retry: RetrySession | None = None,
    ) -> StageOutcome:
        """Adjudicate a Stage 1 or Stage 2 model reply (single-shot or with retry)."""
        if isinstance(request, Stage1Request):

            def run_attempt(raw_text: str) -> AttemptResult:
                return adjudicate_stage1_attempt(raw_text, request, self._validation)

        elif isinstance(request, Stage2Request):

            def run_attempt(raw_text: str) -> AttemptResult:
                return adjudicate_stage2_attempt(raw_text, request, self._validation)

        else:
            raise TypeError(
                f"Expected Stage1Request or Stage2Request, got {type(request).__name__}"
            )

        if retry is not None:
            turn_formatter = retry.format_assistant_turn or self._format_assistant_turn
            return adjudicate_with_retry(
                initial_reply=reply,
                request=request,
                retry=retry,
                settings=self._validation,
                run_attempt=run_attempt,
                format_assistant_turn=turn_formatter,
            )

        raw_text, _, _, reply_obj = extract_reply_fields(reply)
        attempt_result = run_attempt(raw_text)
        return outcome_from_attempt(
            attempt_result,
            reply=reply_obj,
            messages=[],
            attempts=1,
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
