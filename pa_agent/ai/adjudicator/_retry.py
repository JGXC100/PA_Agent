"""Continuation retry loop, feedback builder, and Retry Cheat enforcement (stub for T4)."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pa_agent.ai.adjudicator._types import (
    AttemptResult,
    FormatAssistantTurn,
    ModelReply,
    RetrySession,
    Stage1Request,
    Stage2Request,
    StageOutcome,
)


def adjudicate_with_retry(
    *,
    initial_reply: str | ModelReply,
    request: Stage1Request | Stage2Request,
    retry: RetrySession,
    settings: Any,
    run_attempt: Callable[[str], AttemptResult],
    format_assistant_turn: FormatAssistantTurn,
) -> StageOutcome:
    """Execute continuation retry loop with Retry Cheat enforcement (implemented in T4)."""
    raise NotImplementedError("Continuation retry loop is implemented in T4 (#15)")
