"""Internal unified stage runner for TwoStageOrchestrator.

Private implementation module for the ``pa_agent.orchestrator`` package.
Encapsulates initial record creation, monotonic token usage aggregation,
buffered fallback streaming, provider call-error classification, and the
shared Stage 1 / Stage 2 execution lifecycle.
"""
from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, Optional

from pa_agent.ai.adjudicator import (
    RetrySession,
    Stage1Request,
    Stage2Request,
    StageAccepted,
    StageAdjudicator,
    StageName,
    StageRejected,
)
from pa_agent.ai.decision_stance import normalize_stance
from pa_agent.ai.provider import CancelledError
from pa_agent.ai.provider_errors import classify_call_error
from pa_agent.config.settings import ReasoningEffort
from pa_agent.data.base import KlineFrame
from pa_agent.records.schema import AnalysisRecord, RecordMeta
from pa_agent.util.threading import CancelToken, OrchestratorEvent
from pa_agent.util.timefmt import now_local_ms

if TYPE_CHECKING:
    from pa_agent.ai.provider import LLMClient
    from pa_agent.config.settings import Settings

logger = logging.getLogger(__name__)

# When the gateway buffers the full reply, emit pseudo-stream chunks to the UI.
_FALLBACK_STREAM_CHUNK = 48


def _latency_ms_label(latency_ms: Any) -> str:
    """Format API latency for console logs; tolerate mocks or missing values."""
    try:
        return f"{float(latency_ms):.0f}ms"
    except (TypeError, ValueError):
        return "?"


def emit_buffered_stream(
    text: str,
    on_token: Callable[[str], None] | None,
    *,
    chunk_size: int = _FALLBACK_STREAM_CHUNK,
) -> bool:
    """Push *text* through *on_token* in slices if the API did not stream deltas."""
    if on_token is None or not text:
        return False
    for i in range(0, len(text), chunk_size):
        on_token(text[i : i + chunk_size])
    return True


def build_initial_record(
    frame: KlineFrame,
    settings: Optional["Settings"],
) -> AnalysisRecord:
    """Build an initial partial AnalysisRecord with meta populated from *frame*."""
    ts_ms = now_local_ms()
    ts_iso = datetime.fromtimestamp(ts_ms / 1000).isoformat(timespec="milliseconds")

    # Masked provider snapshot — 不记录具体模型/渠道信息。
    ai_provider: dict[str, Any] = {}
    if settings is not None:
        p = settings.provider
        ai_provider = {
            "thinking": p.thinking,
            "reasoning_effort": p.reasoning_effort,
            "context_window": p.context_window,
        }

    kline_data: list[dict[str, Any]] = []
    for bar in frame.bars:
        if dataclasses.is_dataclass(bar) and not isinstance(bar, type):
            kline_data.append(dataclasses.asdict(bar))
        else:
            kline_data.append(dict(bar.__dict__))

    decision_stance = "conservative"
    if settings is not None:
        decision_stance = normalize_stance(
            getattr(settings.general, "decision_stance", "conservative")
        )

    meta = RecordMeta(
        timestamp_local_iso=ts_iso,
        timestamp_local_ms=ts_ms,
        symbol=frame.symbol,
        timeframe=frame.timeframe,
        bar_count=len(frame.bars),
        ai_provider=ai_provider,
        decision_stance=decision_stance,
    )

    return AnalysisRecord(
        meta=meta,
        kline_data=kline_data,
        htf_text="",
        stage1_messages=[],
        stage1_response=None,
        stage1_diagnosis=None,
        stage2_messages=[],
        stage2_response=None,
        stage2_decision=None,
        strategy_files_used=[],
        experience_loaded=[],
        exception=None,
        usage_total={},
    )


def _accumulate_usage(current: Mapping[str, int], reply_usage: Any) -> dict[str, int]:
    """Merge a single AIUsage object into the running usage_total dict."""
    result = dict(current)
    result["prompt_tokens"] = result.get("prompt_tokens", 0) + (
        getattr(reply_usage, "prompt_tokens", 0) or 0
    )
    result["cached_prompt_tokens"] = result.get("cached_prompt_tokens", 0) + (
        getattr(reply_usage, "cached_prompt_tokens", 0) or 0
    )
    result["completion_tokens"] = result.get("completion_tokens", 0) + (
        getattr(reply_usage, "completion_tokens", 0) or 0
    )
    result["total_tokens"] = result.get("total_tokens", 0) + (
        getattr(reply_usage, "total_tokens", 0) or 0
    )
    return result


def accumulate_usage_calls(
    current: Mapping[str, int],
    usage_calls: Sequence[Any],
) -> dict[str, int]:
    """Accumulate all non-None usage objects in *usage_calls* onto *current*."""
    total: dict[str, int] = dict(current)
    for usage in usage_calls:
        if usage is not None:
            total = _accumulate_usage(total, usage)
    return total


def classify_stage_call_error(
    exc: Exception,
    *,
    stage: StageName,
    settings: Optional["Settings"],
) -> dict[str, Any]:
    """Build structured exception fields for a failed provider call."""
    api_key = str(getattr(getattr(settings, "provider", None), "api_key", "") or "")
    failure = classify_call_error(exc, api_key=api_key)
    return {
        "type": failure.type,
        "stage": stage,
        "message": f"{failure.headline}：{failure.summary}",
        "error_summary": failure.summary,
        "status_code": failure.status_code,
    }


@dataclass(frozen=True, slots=True)
class StageRunContext:
    """Shared per-submission execution context passed into ``run_stage``."""

    client: "LLMClient"
    adjudicator: StageAdjudicator
    cancel_token: CancelToken
    on_event: Callable[[OrchestratorEvent], None]
    thinking: bool
    reasoning_effort: ReasoningEffort
    settings: Optional["Settings"] = None


@dataclass(frozen=True, slots=True)
class StageSpec:
    """Configuration for executing a single pipeline stage."""

    stage: StageName
    log_title: str
    messages_field: Literal["stage1_messages", "stage2_messages"]
    response_field: Literal["stage1_response", "stage2_response"]
    retry_event: OrchestratorEvent
    failed_event: OrchestratorEvent
    on_reasoning: Callable[[str], None] | None = None
    on_content: Callable[[str], None] | None = None
    on_stage_prompt: Callable[[StageName, str, str], None] | None = None


@dataclass(frozen=True, slots=True)
class StageRunAccepted:
    """Stage call and adjudication succeeded."""

    payload: dict[str, Any]
    messages: list[dict[str, Any]]
    reply: Any
    usage_calls: tuple[Any, ...]
    attempts: int


@dataclass(frozen=True, slots=True)
class StageRunRejected:
    """Stage adjudication rejected the model output after any allowed retries."""

    rejected: StageRejected
    messages: list[dict[str, Any]]
    reply: Any
    usage_calls: tuple[Any, ...]


@dataclass(frozen=True, slots=True)
class StageRunCancelled:
    """Cancellation token became set after an initial or retry stage call completed."""

    messages: list[dict[str, Any]]
    reply: Any
    usage_calls: tuple[Any, ...]


@dataclass(frozen=True, slots=True)
class StageRunCallError:
    """Provider API call failed on the initial attempt or a retry attempt."""

    error_fields: dict[str, Any]
    messages: list[dict[str, Any]]
    usage_calls: tuple[Any, ...]


class _RetryCancelled(Exception):
    """Internal control-flow signal when cancel_token is set during a retry call."""

    def __init__(self, *, messages: list[dict[str, Any]], reply: Any) -> None:
        super().__init__("retry cancelled")
        self.messages = messages
        self.reply = reply


StageRunOutcome = (
    StageRunAccepted
    | StageRunRejected
    | StageRunCancelled
    | StageRunCallError
)


def run_stage(
    ctx: StageRunContext,
    spec: StageSpec,
    messages: list[dict[str, Any]],
    request: Stage1Request | Stage2Request,
) -> StageRunOutcome:
    """Execute one complete analysis stage (prompt log, stream, cancel check, adjudicate)."""
    logger.debug("\n" + "=" * 80)
    logger.debug("【%s 发送的完整 Prompt】", spec.log_title)
    logger.debug("=" * 80)
    for msg in messages:
        role = msg.get("role", "?").upper()
        content = msg.get("content", "")
        logger.debug("\n--- [%s] ---\n%s", role, content)
    logger.debug("=" * 80 + "\n")

    # Notify conversation tab uniformly with the first system message and latest user message.
    if spec.on_stage_prompt is not None:
        sys_prompt = next(
            (m.get("content", "") for m in messages if m.get("role") == "system"),
            "",
        )
        user_prompt = next(
            (m.get("content", "") for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        spec.on_stage_prompt(spec.stage, sys_prompt, user_prompt)

    streamed_reasoning = False
    streamed_content = False

    def _on_reasoning(chunk: str) -> None:
        nonlocal streamed_reasoning
        streamed_reasoning = True
        if spec.on_reasoning is not None:
            spec.on_reasoning(chunk)

    def _on_content(chunk: str) -> None:
        nonlocal streamed_content
        streamed_content = True
        if spec.on_content is not None:
            spec.on_content(chunk)

    usage_calls: list[Any] = []

    def _invoke_stream(call_messages: list[dict[str, Any]]) -> Any:
        nonlocal streamed_reasoning, streamed_content
        streamed_reasoning = False
        streamed_content = False
        reply_obj = ctx.client.stream_chat(
            call_messages,
            on_reasoning_token=_on_reasoning,
            on_content_token=_on_content,
            cancel_token=ctx.cancel_token,
            thinking=ctx.thinking,
            reasoning_effort=ctx.reasoning_effort,
        )
        if not streamed_reasoning and reply_obj.reasoning_content:
            emit_buffered_stream(reply_obj.reasoning_content, spec.on_reasoning)
        if not streamed_content and reply_obj.content:
            emit_buffered_stream(reply_obj.content, spec.on_content)
        usage_calls.append(getattr(reply_obj, "usage", None))
        return reply_obj

    try:
        reply = _invoke_stream(messages)
    except CancelledError:
        raise
    except Exception as exc:
        logger.warning("%s call failed: %s", spec.log_title, exc)
        return StageRunCallError(
            error_fields=classify_stage_call_error(exc, stage=spec.stage, settings=ctx.settings),
            messages=messages,
            usage_calls=tuple(usage_calls),
        )

    if ctx.cancel_token.is_set():
        return StageRunCancelled(
            messages=messages,
            reply=reply,
            usage_calls=tuple(usage_calls),
        )

    logger.debug("\n" + "=" * 80)
    logger.debug("【%s AI 完整响应】", spec.log_title)
    logger.debug("=" * 80)
    logger.debug(reply.content)
    if reply.reasoning_content:
        logger.debug("\n--- [思考过程] ---\n%s", reply.reasoning_content)
    reply_usage = getattr(reply, "usage", None)
    logger.debug(
        "\n--- [Token 用量] prompt=%s completion=%s latency=%s ---",
        getattr(reply_usage, "prompt_tokens", "?"),
        getattr(reply_usage, "completion_tokens", "?"),
        _latency_ms_label(getattr(reply, "latency_ms", None)),
    )
    logger.debug("=" * 80 + "\n")

    retry_messages: list[dict[str, Any]] = messages

    def _call_retry(msgs: list[dict[str, Any]]) -> Any:
        nonlocal retry_messages
        ctx.on_event(spec.retry_event)
        retry_messages = msgs
        retry_reply = _invoke_stream(msgs)
        if ctx.cancel_token.is_set():
            raise _RetryCancelled(messages=msgs, reply=retry_reply)
        return retry_reply

    try:
        outcome = ctx.adjudicator.adjudicate(
            reply,
            request,
            retry=RetrySession(
                messages=messages,
                call_model=_call_retry,
            ),
        )
    except _RetryCancelled as cancelled:
        return StageRunCancelled(
            messages=cancelled.messages,
            reply=cancelled.reply,
            usage_calls=tuple(usage_calls),
        )
    except CancelledError:
        raise
    except Exception as exc:
        logger.warning("%s validation retry call failed: %s", spec.log_title, exc)
        return StageRunCallError(
            error_fields=classify_stage_call_error(exc, stage=spec.stage, settings=ctx.settings),
            messages=retry_messages,
            usage_calls=tuple(usage_calls),
        )

    final_messages = outcome.messages
    final_reply = outcome.reply if outcome.reply is not None else reply
    if outcome.attempts > 1:
        logger.info(
            "%s adjudication finished after %d attempt(s)",
            spec.log_title,
            outcome.attempts,
        )

    if isinstance(outcome, StageRejected):
        logger.warning(
            "%s validation failed: category=%s message=%s",
            spec.log_title,
            outcome.category,
            outcome.user_message,
        )
        return StageRunRejected(
            rejected=outcome,
            messages=final_messages,
            reply=final_reply,
            usage_calls=tuple(usage_calls),
        )

    assert isinstance(outcome, StageAccepted)
    return StageRunAccepted(
        payload=outcome.payload,
        messages=final_messages,
        reply=final_reply,
        usage_calls=tuple(usage_calls),
        attempts=outcome.attempts,
    )
