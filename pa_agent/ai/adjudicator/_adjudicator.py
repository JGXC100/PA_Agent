"""StageAdjudicator facade dispatching Stage 1 / Stage 2 and continuation retry."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pa_agent.ai.adjudicator._diagnostics import enrich_rejected_message
from pa_agent.ai.adjudicator._retry import adjudicate_with_retry
from pa_agent.ai.adjudicator._stage1 import adjudicate_stage1_attempt
from pa_agent.ai.adjudicator._stage2 import (
    adjudicate_stage2_attempt,
    complete_stage2_for_display as _stage2_complete_for_display,
)
from pa_agent.ai.adjudicator._syntax import coalesce_reply_text
from pa_agent.ai.adjudicator._types import (
    AttemptResult,
    FormatAssistantTurn,
    ModelReply,
    RetrySession,
    Stage1Request,
    Stage2Request,
    StageAccepted,
    StageOutcome,
    StageRejected,
    default_format_assistant_turn,
)
from pa_agent.config.settings import ValidationSettings


def _extract_reply_parts(
    reply: str | ModelReply,
) -> tuple[str, ModelReply | None]:
    """Coalesce raw text from either a bare string or a ModelReply-like object."""
    if isinstance(reply, str):
        return reply, None
    content = str(getattr(reply, "content", None) or "")
    reasoning = str(getattr(reply, "reasoning_content", None) or "")
    return coalesce_reply_text(content, reasoning), reply


def outcome_from_attempt(
    attempt_result: AttemptResult,
    *,
    reply: ModelReply | None,
    messages: list[dict[str, Any]],
    attempts: int,
) -> StageOutcome:
    """Convert an internal AttemptResult into the public StageOutcome tagged union."""
    if attempt_result.ok and attempt_result.payload is not None:
        return StageAccepted(
            stage=attempt_result.stage,
            payload=attempt_result.payload,
            messages=messages,
            reply=reply,
            attempts=attempts,
            repairs=attempt_result.repairs,
        )

    category = attempt_result.category or "c"
    user_message = enrich_rejected_message(
        stage=attempt_result.stage,
        category=category,
        base_message=attempt_result.base_message,
        diagnostics=attempt_result.diagnostics,
        raw_text=attempt_result.raw_text,
        reply=reply,
        parse_position=attempt_result.parse_position,
    )
    return StageRejected(
        stage=attempt_result.stage,
        category=category,
        diagnostics=attempt_result.diagnostics,
        user_message=user_message,
        raw_text=attempt_result.raw_text,
        messages=messages,
        reply=reply,
        attempts=attempts,
        parse_position=attempt_result.parse_position,
        cheat_detected=attempt_result.cheat_detected,
    )


class StageAdjudicator:
    """Unified authority for Stage 1 and Stage 2 post-LLM adjudication."""

    def __init__(
        self,
        validation_settings: ValidationSettings | None = None,
        *,
        format_assistant_turn: FormatAssistantTurn | None = None,
    ) -> None:
        if validation_settings is None:
            self._validation = ValidationSettings()
        elif hasattr(validation_settings, "validation"):
            self._validation = validation_settings.validation  # type: ignore[assignment]
        else:
            self._validation = validation_settings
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

        raw_text, reply_obj = _extract_reply_parts(reply)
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
    """Public UI replay helper delegating to Stage 2 display completion."""
    return _stage2_complete_for_display(
        stage2_data,
        stage1_diagnosis=stage1_diagnosis,
        include_next_bar_prediction=include_next_bar_prediction,
    )
