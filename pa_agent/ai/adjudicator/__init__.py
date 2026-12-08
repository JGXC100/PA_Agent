"""Stage Adjudicator public seam (3 entry points + public types)."""
from __future__ import annotations

from pa_agent.ai.adjudicator._adjudicator import (
    StageAdjudicator,
    complete_stage2_for_display,
)
from pa_agent.ai.adjudicator._diagnostics import format_exception_diagnostics
from pa_agent.ai.adjudicator._types import (
    DiagnosticKind,
    FailureCategory,
    FormatAssistantTurn,
    ModelCallAdapter,
    ModelReply,
    Retryability,
    RetrySession,
    Stage1Request,
    Stage2Request,
    StageAccepted,
    StageDiagnostic,
    StageName,
    StageOutcome,
    StageRejected,
)

__all__ = [
    # Entry points (3)
    "StageAdjudicator",
    "format_exception_diagnostics",
    "complete_stage2_for_display",
    # Public types
    "StageName",
    "FailureCategory",
    "Retryability",
    "DiagnosticKind",
    "ModelReply",
    "FormatAssistantTurn",
    "ModelCallAdapter",
    "Stage1Request",
    "Stage2Request",
    "RetrySession",
    "StageDiagnostic",
    "StageAccepted",
    "StageRejected",
    "StageOutcome",
]
