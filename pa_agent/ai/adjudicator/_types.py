"""Public and internal data types for the Stage Adjudicator package."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from pa_agent.config.settings import DecisionStance

StageName = Literal["stage1", "stage2"]
FailureCategory = Literal["a", "b", "c", "d", "e"]
Retryability = Literal["never", "format", "semantic"]
HintKey = Literal[
    "stage1_gate_trace_answer",
    "stage1_node_overrides_answer",
    "stage1_bar_role",
    "stage1_bar_trapped_side",
    "stage1_bar_context_effect",
    "decision_reasoning_length",
    "decision_trace_answer",
]
DiagnosticKind = Literal[
    "syntax",
    "plain_text",
    "provider_quota",
    "missing_field",
    "schema",
    "gate",
    "stage1_coherence",
    "stage2_coherence",
    "trace_structure",
    "trace_semantic",
    "no_order_invariant",
    "breakout_basis",
    "breakout_price",
    "signal_chain",
    "trade_metrics",
    "prediction",
    "retry_cheat",
]

_VALID_DIAGNOSTIC_KINDS: frozenset[str] = frozenset(
    {
        "syntax",
        "plain_text",
        "provider_quota",
        "missing_field",
        "schema",
        "gate",
        "stage1_coherence",
        "stage2_coherence",
        "trace_structure",
        "trace_semantic",
        "no_order_invariant",
        "breakout_basis",
        "breakout_price",
        "signal_chain",
        "trade_metrics",
        "prediction",
        "retry_cheat",
    }
)
_VALID_RETRYABILITIES: frozenset[str] = frozenset({"never", "format", "semantic"})
_VALID_HINT_KEYS: frozenset[str] = frozenset(
    {
        "stage1_gate_trace_answer",
        "stage1_node_overrides_answer",
        "stage1_bar_role",
        "stage1_bar_trapped_side",
        "stage1_bar_context_effect",
        "decision_reasoning_length",
        "decision_trace_answer",
    }
)


@runtime_checkable
class ModelReply(Protocol):
    """Structural protocol accepted for model replies across the adjudicator seam."""

    content: str
    reasoning_content: str
    raw: dict[str, Any]
    usage: Any


FormatAssistantTurn = Callable[[str, str], dict[str, Any]]
ModelCallAdapter = Callable[[list[dict[str, Any]]], ModelReply]


def default_format_assistant_turn(content: str, reasoning_content: str) -> dict[str, Any]:
    """Default provider-blind assistant turn encoder."""
    return {"role": "assistant", "content": content}


@dataclass(frozen=True, slots=True)
class Stage1Request:
    """Typed context for Stage 1 (Market Diagnosis) adjudication."""

    kline_frame: Any | None = None
    incremental_new_bar_count: int = 0
    previous_stage1: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.incremental_new_bar_count < 0:
            raise ValueError(
                f"incremental_new_bar_count must be >= 0, got {self.incremental_new_bar_count}"
            )


@dataclass(frozen=True, slots=True)
class Stage2Request:
    """Typed context for Stage 2 (Trading Decision) adjudication."""

    stage1_diagnosis: Mapping[str, Any] | None = None
    kline_frame: Any | None = None
    decision_stance: DecisionStance | None = None
    include_next_bar_prediction: bool = False
    previous_record: Any | None = None
    structure_flip_cooldown_bars: int = 3

    def __post_init__(self) -> None:
        if self.structure_flip_cooldown_bars < 1:
            raise ValueError(
                f"structure_flip_cooldown_bars must be >= 1, got {self.structure_flip_cooldown_bars}"
            )


@dataclass(frozen=True, slots=True)
class RetrySession:
    """Continuation retry context injected into StageAdjudicator.adjudicate."""

    messages: Sequence[dict[str, Any]]
    call_model: ModelCallAdapter
    format_assistant_turn: FormatAssistantTurn | None = None


_LEGACY_PREFIX_BY_KIND: dict[DiagnosticKind, str] = {
    "gate": "gate:",
    "stage1_coherence": "s1:",
    "stage2_coherence": "s2:",
    "trace_structure": "trace:",
    "trace_semantic": "trace_semantic:",
    "trade_metrics": "metrics:",
    "breakout_price": "breakout_price:",
    "signal_chain": "signal_chain:",
    "retry_cheat": "cheat:",
}


@dataclass(frozen=True, slots=True)
class StageDiagnostic:
    """Structured finding emitted by the Stage Adjudicator."""

    kind: DiagnosticKind
    detail: str
    retryability: Retryability
    field_path: str | None = None
    missing: bool = False
    allowed_values: tuple[Any, ...] = ()
    hint_key: HintKey | None = None
    feedback_target: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "detail": self.detail,
            "retryability": self.retryability,
            "field_path": self.field_path,
            "missing": self.missing,
            "allowed_values": list(self.allowed_values),
            "hint_key": self.hint_key,
            "feedback_target": self.feedback_target,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StageDiagnostic:
        raw_kind = str(data.get("kind") or "schema")
        kind: DiagnosticKind = (
            raw_kind if raw_kind in _VALID_DIAGNOSTIC_KINDS else "schema"  # type: ignore[assignment]
        )
        raw_retry = str(data.get("retryability") or "never")
        retryability: Retryability = (
            raw_retry if raw_retry in _VALID_RETRYABILITIES else "never"  # type: ignore[assignment]
        )
        raw_allowed = data.get("allowed_values")
        if isinstance(raw_allowed, (list, tuple)):
            allowed: tuple[Any, ...] = tuple(raw_allowed)
        else:
            allowed = ()
        field_path = data.get("field_path")
        raw_hint = data.get("hint_key")
        hint_str = str(raw_hint) if raw_hint is not None else None
        valid_hint: HintKey | None = (
            hint_str if hint_str in _VALID_HINT_KEYS else None  # type: ignore[assignment]
        )
        feedback_target = data.get("feedback_target")
        return cls(
            kind=kind,
            detail=str(data.get("detail") or ""),
            retryability=retryability,
            field_path=str(field_path) if field_path is not None else None,
            missing=bool(data.get("missing", False)),
            allowed_values=allowed,
            hint_key=valid_hint,
            feedback_target=str(feedback_target) if feedback_target is not None else None,
        )

    def format_zh(self) -> str:
        from pa_agent.ai.adjudicator._diagnostics import format_diagnostic_zh

        return format_diagnostic_zh(self)

    def to_legacy_field_token(self) -> str:
        if self.missing:
            return self.field_path or self.detail
        if self.kind == "provider_quota":
            return "provider:quota_exhausted"
        prefix = _LEGACY_PREFIX_BY_KIND.get(self.kind)
        if prefix is not None:
            return f"{prefix}{self.detail}"
        if self.kind in ("schema", "no_order_invariant", "breakout_basis"):
            return self.field_path or self.detail
        if self.kind == "prediction":
            if self.field_path and not self.detail.startswith(self.field_path):
                return f"{self.field_path}: {self.detail}"
            return self.detail
        return self.detail


@dataclass(frozen=True, slots=True)
class StageAccepted:
    """Accepted, normalized, rule-compliant stage adjudication outcome."""

    stage: StageName
    payload: dict[str, Any]
    messages: list[dict[str, Any]]
    reply: ModelReply | None
    attempts: int
    repairs: tuple[str, ...] = ()
    ok: Literal[True] = True


@dataclass(frozen=True, slots=True)
class StageRejected:
    """Rejected stage adjudication outcome with structured diagnostics."""

    stage: StageName
    category: FailureCategory
    diagnostics: tuple[StageDiagnostic, ...]
    user_message: str
    raw_text: str
    messages: list[dict[str, Any]]
    reply: ModelReply | None
    attempts: int
    parse_position: str | None = None
    cheat_detected: bool = False
    ok: Literal[False] = False

    @property
    def partial_record_reason(self) -> str:
        return f"{self.stage}_{self.category}"

    def to_record_exception(self) -> dict[str, Any]:
        from pa_agent.ai.adjudicator._diagnostics import build_record_exception

        return build_record_exception(self)


StageOutcome = StageAccepted | StageRejected


# ── Internal pipeline types (shared by T2 / T3 / T4, NOT in __all__) ─────────


@dataclass(frozen=True, slots=True)
class NormalizeResult:
    """Output of pure Phase-2 normalization on a fresh deep copy."""

    payload: dict[str, Any]
    repairs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AttemptResult:
    """Internal result of one single-shot adjudication attempt."""

    ok: bool
    stage: StageName
    raw_text: str
    payload: dict[str, Any] | None = None
    parsed_raw: dict[str, Any] | None = None
    category: FailureCategory | None = None
    diagnostics: tuple[StageDiagnostic, ...] = ()
    repairs: tuple[str, ...] = ()
    parse_position: str | None = None
    base_message: str = ""
    cheat_detected: bool = False
