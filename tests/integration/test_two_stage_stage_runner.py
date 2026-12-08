"""Integration tests for TwoStageOrchestrator unified stage runner & monotonic usage accounting.

All tests exercise only the public ``TwoStageOrchestrator.submit()`` seam with
injected fakes — never importing private orchestrator internals.
"""
from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from pa_agent.ai.adjudicator import StageAdjudicator
from pa_agent.ai.provider import AIUsage, CancelledError
from pa_agent.ai.router import route_strategy_files
from pa_agent.config.settings import Settings, ValidationSettings
from pa_agent.orchestrator.two_stage import TwoStageOrchestrator
from pa_agent.records.pending_writer import PendingWriter
from pa_agent.records.schema import AnalysisRecord, RecordMeta
from pa_agent.util.mask_secret import mask_secret
from pa_agent.util.threading import CancelToken, OrchestratorEvent

from .conftest import VALID_STAGE1, VALID_STAGE2


def _make_usage_reply(
    content: str | dict,
    *,
    prompt_tokens: int,
    cached_prompt_tokens: int = 0,
    completion_tokens: int,
    total_tokens: int | None = None,
    reasoning_content: str = "",
) -> MagicMock:
    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    reply = MagicMock()
    reply.content = text
    reply.reasoning_content = reasoning_content
    reply.raw = {"content": text}
    reply.latency_ms = 12.0
    reply.usage = AIUsage(
        prompt_tokens=prompt_tokens,
        cached_prompt_tokens=cached_prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=(
            total_tokens if total_tokens is not None else prompt_tokens + completion_tokens
        ),
    )
    return reply


def _retry_adjudicator() -> StageAdjudicator:
    return StageAdjudicator(
        ValidationSettings(
            normalization_mode="lenient",
            trace_semantic_checks=False,
            retry_enabled=True,
            retry_max=2,
            retry_stage2=True,
        )
    )


def _make_orchestrator(
    client,
    *,
    assembler,
    pending_writer,
    exp_reader,
    settings: Settings | None = None,
    adjudicator: StageAdjudicator | None = None,
) -> TwoStageOrchestrator:
    return TwoStageOrchestrator(
        client=client,
        assembler=assembler,
        router=route_strategy_files,
        adjudicator=adjudicator or _retry_adjudicator(),
        pending_writer=pending_writer,
        exp_reader=exp_reader,
        settings=settings,
    )


def _make_blocked_stage1(gate_result: str = "wait") -> dict:
    stage1_blocked = copy.deepcopy(VALID_STAGE1)
    stage1_blocked["gate_result"] = gate_result
    stage1_blocked["cycle_position"] = "unknown"
    stage1_blocked["gate_trace"] = [
        {
            "node_id": "1.2",
            "question": "是否能识别市场周期？",
            "answer": "否",
            "action": "等待",
            "reason": "无法识别周期",
            "bar_range": "K5-K1",
        }
    ]
    return stage1_blocked


def _make_previous_record() -> AnalysisRecord:
    return AnalysisRecord(
        meta=RecordMeta(
            timestamp_local_iso="2026-12-08T10:00:00.000",
            timestamp_local_ms=1796724000000,
            symbol="XAUUSD",
            timeframe="1h",
            bar_count=20,
            ai_provider={},
            decision_stance="conservative",
        ),
        kline_data=[],
        htf_text="",
        stage1_messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "earlier turn prompt"},
        ],
        stage1_response={"content": "{}"},
        stage1_diagnosis=copy.deepcopy(VALID_STAGE1),
        stage2_messages=[],
        stage2_response=None,
        stage2_decision=None,
        strategy_files_used=[],
        experience_loaded=[],
        exception=None,
        usage_total={},
    )


def test_stage1_retry_then_pre_stage2_cancel_preserves_all_stage1_tokens(
    frame, pending_writer, assembler, exp_reader
) -> None:
    """Pre-Stage-2 cancel after Stage 1 retry keeps both Stage 1 attempt token counts."""
    bad_s1 = _make_usage_reply(
        "{broken json",
        prompt_tokens=100,
        cached_prompt_tokens=10,
        completion_tokens=40,
        total_tokens=140,
    )
    good_s1 = _make_usage_reply(
        VALID_STAGE1,
        prompt_tokens=200,
        cached_prompt_tokens=20,
        completion_tokens=60,
        total_tokens=260,
    )
    client = MagicMock()
    client.stream_chat.side_effect = [bad_s1, good_s1]

    cancel_token = CancelToken()
    events: list[OrchestratorEvent] = []

    def _on_event(ev: OrchestratorEvent) -> None:
        events.append(ev)
        if ev is OrchestratorEvent.Stage1Done:
            cancel_token.set()

    orch = _make_orchestrator(
        client,
        assembler=assembler,
        pending_writer=pending_writer,
        exp_reader=exp_reader,
    )
    record = orch.submit(frame=frame, cancel_token=cancel_token, on_event=_on_event)

    assert OrchestratorEvent.Stage1Retry in events
    assert OrchestratorEvent.Cancelled in events
    assert OrchestratorEvent.Stage2Started not in events
    assert client.stream_chat.call_count == 2
    assert record.usage_total == {
        "prompt_tokens": 300,
        "cached_prompt_tokens": 30,
        "completion_tokens": 100,
        "total_tokens": 400,
    }
    pending_writer.save_partial.assert_called_once()
    assert pending_writer.save_partial.call_args[0][1] == "user_cancelled"


@pytest.mark.parametrize("gate_result", ["wait", "unknown"])
def test_stage1_retry_then_gate_shortcircuit_preserves_all_stage1_tokens(
    gate_result: str, frame, pending_writer, assembler, exp_reader
) -> None:
    """Gate short-circuit (gate_result='wait'/'unknown') after Stage 1 retry preserves retry tokens."""
    bad_s1 = _make_usage_reply(
        "{broken json",
        prompt_tokens=110,
        cached_prompt_tokens=5,
        completion_tokens=30,
        total_tokens=140,
    )
    blocked_s1 = _make_usage_reply(
        _make_blocked_stage1(gate_result),
        prompt_tokens=220,
        cached_prompt_tokens=15,
        completion_tokens=50,
        total_tokens=270,
    )
    client = MagicMock()
    client.stream_chat.side_effect = [bad_s1, blocked_s1]

    events: list[OrchestratorEvent] = []
    orch = _make_orchestrator(
        client,
        assembler=assembler,
        pending_writer=pending_writer,
        exp_reader=exp_reader,
    )
    record = orch.submit(frame=frame, cancel_token=CancelToken(), on_event=events.append)

    assert OrchestratorEvent.Stage1Retry in events
    assert OrchestratorEvent.Stage2Done in events
    assert OrchestratorEvent.RecordSaved in events
    assert client.stream_chat.call_count == 2
    assert record.stage1_diagnosis is not None
    assert record.stage1_diagnosis["gate_result"] == gate_result
    assert record.stage2_decision is not None
    assert record.stage2_decision.get("gate_shortcircuited") is True
    assert record.usage_total == {
        "prompt_tokens": 330,
        "cached_prompt_tokens": 20,
        "completion_tokens": 80,
        "total_tokens": 410,
    }
    pending_writer.save_full.assert_called_once_with(record)


def test_stage1_retry_then_post_stage2_cancel_preserves_all_stage1_and_stage2_tokens(
    frame, pending_writer, assembler, exp_reader
) -> None:
    """Post-Stage-2 cancel preserves Stage 1 initial + retry tokens AND Stage 2 tokens."""
    bad_s1 = _make_usage_reply(
        "{broken json",
        prompt_tokens=100,
        cached_prompt_tokens=10,
        completion_tokens=25,
        total_tokens=125,
    )
    good_s1 = _make_usage_reply(
        VALID_STAGE1,
        prompt_tokens=180,
        cached_prompt_tokens=20,
        completion_tokens=45,
        total_tokens=225,
    )
    s2_reply = _make_usage_reply(
        VALID_STAGE2,
        prompt_tokens=300,
        cached_prompt_tokens=50,
        completion_tokens=80,
        total_tokens=380,
    )

    cancel_token = CancelToken()
    call_idx = 0

    def _stream_chat(messages, **kwargs):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return bad_s1
        if call_idx == 2:
            return good_s1
        cancel_token.set()
        return s2_reply

    client = MagicMock()
    client.stream_chat.side_effect = _stream_chat

    events: list[OrchestratorEvent] = []
    orch = _make_orchestrator(
        client,
        assembler=assembler,
        pending_writer=pending_writer,
        exp_reader=exp_reader,
    )
    record = orch.submit(frame=frame, cancel_token=cancel_token, on_event=events.append)

    assert OrchestratorEvent.Stage1Retry in events
    assert OrchestratorEvent.Stage2Started in events
    assert OrchestratorEvent.Cancelled in events
    assert OrchestratorEvent.Stage2Done not in events
    assert client.stream_chat.call_count == 3
    assert record.usage_total == {
        "prompt_tokens": 580,
        "cached_prompt_tokens": 80,
        "completion_tokens": 150,
        "total_tokens": 730,
    }
    pending_writer.save_partial.assert_called_once()
    assert pending_writer.save_partial.call_args[0][1] == "user_cancelled"


def test_stage1_post_retry_cancel_stops_before_stage2_and_preserves_tokens(
    frame, pending_writer, assembler, exp_reader
) -> None:
    """Setting cancel_token during Stage 1 retry cancels cleanly and preserves all Stage 1 tokens."""
    bad_s1 = _make_usage_reply(
        "{broken json",
        prompt_tokens=100,
        cached_prompt_tokens=10,
        completion_tokens=30,
        total_tokens=130,
    )
    retry_s1 = _make_usage_reply(
        VALID_STAGE1,
        prompt_tokens=180,
        cached_prompt_tokens=20,
        completion_tokens=50,
        total_tokens=230,
    )

    cancel_token = CancelToken()
    call_idx = 0

    def _stream_chat(messages, **kwargs):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return bad_s1
        cancel_token.set()
        return retry_s1

    client = MagicMock()
    client.stream_chat.side_effect = _stream_chat

    events: list[OrchestratorEvent] = []
    orch = _make_orchestrator(
        client,
        assembler=assembler,
        pending_writer=pending_writer,
        exp_reader=exp_reader,
    )
    record = orch.submit(frame=frame, cancel_token=cancel_token, on_event=events.append)

    assert OrchestratorEvent.Stage1Retry in events
    assert OrchestratorEvent.Cancelled in events
    assert OrchestratorEvent.Stage1Done not in events
    assert OrchestratorEvent.Stage2Started not in events
    assert client.stream_chat.call_count == 2
    assert record.stage1_response == retry_s1.raw
    assert record.usage_total == {
        "prompt_tokens": 280,
        "cached_prompt_tokens": 30,
        "completion_tokens": 80,
        "total_tokens": 360,
    }
    pending_writer.save_partial.assert_called_once_with(record, "user_cancelled")
    pending_writer.save_full.assert_not_called()


def test_stage2_post_retry_cancel_cancels_cleanly_and_preserves_all_tokens(
    frame, pending_writer, assembler, exp_reader
) -> None:
    """Setting cancel_token during Stage 2 retry cancels cleanly and preserves all tokens."""
    good_s1 = _make_usage_reply(
        VALID_STAGE1,
        prompt_tokens=120,
        cached_prompt_tokens=15,
        completion_tokens=40,
        total_tokens=160,
    )
    bad_s2 = _make_usage_reply(
        "{broken stage2",
        prompt_tokens=210,
        cached_prompt_tokens=25,
        completion_tokens=35,
        total_tokens=245,
    )
    retry_s2 = _make_usage_reply(
        VALID_STAGE2,
        prompt_tokens=260,
        cached_prompt_tokens=30,
        completion_tokens=65,
        total_tokens=325,
    )

    cancel_token = CancelToken()
    call_idx = 0

    def _stream_chat(messages, **kwargs):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return good_s1
        if call_idx == 2:
            return bad_s2
        cancel_token.set()
        return retry_s2

    client = MagicMock()
    client.stream_chat.side_effect = _stream_chat

    events: list[OrchestratorEvent] = []
    orch = _make_orchestrator(
        client,
        assembler=assembler,
        pending_writer=pending_writer,
        exp_reader=exp_reader,
    )
    record = orch.submit(frame=frame, cancel_token=cancel_token, on_event=events.append)

    assert OrchestratorEvent.Stage1Done in events
    assert OrchestratorEvent.Stage2Retry in events
    assert OrchestratorEvent.Cancelled in events
    assert OrchestratorEvent.Stage2Done not in events
    assert OrchestratorEvent.RecordSaved not in events
    assert client.stream_chat.call_count == 3
    assert record.stage2_response == retry_s2.raw
    assert record.usage_total == {
        "prompt_tokens": 590,
        "cached_prompt_tokens": 70,
        "completion_tokens": 140,
        "total_tokens": 730,
    }
    pending_writer.save_partial.assert_called_once_with(record, "user_cancelled")
    pending_writer.save_full.assert_not_called()


def test_incremental_stage1_on_stage_prompt_receives_latest_user_prompt(
    frame, pending_writer, assembler, exp_reader
) -> None:
    """Incremental Stage 1 forwards the latest user message, not the prior turn's user prompt."""
    assembler.build_incremental_stage1.return_value = [
        {"role": "system", "content": "stage1 system prompt"},
        {"role": "user", "content": "prior turn user prompt"},
        {"role": "assistant", "content": '{"cycle_position": "normal_channel"}'},
        {"role": "user", "content": "latest incremental user prompt"},
    ]

    client = MagicMock()
    client.stream_chat.side_effect = [
        _make_usage_reply(VALID_STAGE1, prompt_tokens=100, completion_tokens=50),
        _make_usage_reply(VALID_STAGE2, prompt_tokens=120, completion_tokens=60),
    ]

    prompts_seen: list[tuple[str, str, str]] = []
    orch = _make_orchestrator(
        client,
        assembler=assembler,
        pending_writer=pending_writer,
        exp_reader=exp_reader,
    )
    record = orch.submit(
        frame=frame,
        cancel_token=CancelToken(),
        on_event=lambda _ev: None,
        on_stage_prompt=lambda stage, sys_p, usr_p: prompts_seen.append((stage, sys_p, usr_p)),
        previous_record=_make_previous_record(),
        incremental_new_bar_count=2,
    )

    assert record.exception is None
    stage1_prompts = [p for p in prompts_seen if p[0] == "stage1"]
    assert stage1_prompts == [
        ("stage1", "stage1 system prompt", "latest incremental user prompt")
    ]


@pytest.mark.parametrize("stage", ["stage1_initial", "stage1_retry", "stage2_initial", "stage2_retry"])
def test_cancelled_error_from_stream_chat_propagates_unchanged(
    stage: str, frame, pending_writer, assembler, exp_reader
) -> None:
    """CancelledError raised by client.stream_chat propagates out of submit() unchanged."""
    bad = _make_usage_reply("{broken", prompt_tokens=10, completion_tokens=5)
    good_s1 = _make_usage_reply(VALID_STAGE1, prompt_tokens=10, completion_tokens=5)
    err = CancelledError(f"cancelled during {stage}")

    client = MagicMock()
    if stage == "stage1_initial":
        client.stream_chat.side_effect = [err]
    elif stage == "stage1_retry":
        client.stream_chat.side_effect = [bad, err]
    elif stage == "stage2_initial":
        client.stream_chat.side_effect = [good_s1, err]
    else:
        client.stream_chat.side_effect = [good_s1, bad, err]

    orch = _make_orchestrator(
        client,
        assembler=assembler,
        pending_writer=pending_writer,
        exp_reader=exp_reader,
    )
    with pytest.raises(CancelledError, match=f"cancelled during {stage}"):
        orch.submit(frame=frame, cancel_token=CancelToken(), on_event=lambda _ev: None)

    pending_writer.save_partial.assert_not_called()
    pending_writer.save_full.assert_not_called()


def test_stage1_retry_then_stage2_call_error_preserves_all_stage1_tokens(
    frame, pending_writer, assembler, exp_reader
) -> None:
    """Stage 2 network failure after Stage 1 retry preserves all Stage 1 attempt tokens."""
    bad_s1 = _make_usage_reply(
        "{broken json",
        prompt_tokens=90,
        cached_prompt_tokens=5,
        completion_tokens=20,
        total_tokens=110,
    )
    good_s1 = _make_usage_reply(
        VALID_STAGE1,
        prompt_tokens=150,
        cached_prompt_tokens=15,
        completion_tokens=40,
        total_tokens=190,
    )
    client = MagicMock()
    client.stream_chat.side_effect = [bad_s1, good_s1, httpx.ReadError("upstream reset")]

    events: list[OrchestratorEvent] = []
    orch = _make_orchestrator(
        client,
        assembler=assembler,
        pending_writer=pending_writer,
        exp_reader=exp_reader,
    )
    record = orch.submit(frame=frame, cancel_token=CancelToken(), on_event=events.append)

    assert OrchestratorEvent.Stage1Retry in events
    assert OrchestratorEvent.Stage2Failed in events
    assert record.exception is not None
    assert record.exception["type"] == "network_error"
    assert record.exception["stage"] == "stage2"
    assert record.usage_total == {
        "prompt_tokens": 240,
        "cached_prompt_tokens": 20,
        "completion_tokens": 60,
        "total_tokens": 300,
    }


def test_stage1_retry_call_error_emits_stage1_failed_and_preserves_initial_tokens(
    frame, pending_writer, assembler, exp_reader
) -> None:
    """TimeoutError during Stage 1 retry emits Stage1Failed, saves partial, and keeps initial tokens."""
    bad_s1 = _make_usage_reply(
        "{broken stage1",
        prompt_tokens=130,
        cached_prompt_tokens=12,
        completion_tokens=35,
        total_tokens=165,
    )
    client = MagicMock()
    client.stream_chat.side_effect = [bad_s1, TimeoutError("stage1 retry timed out")]

    events: list[OrchestratorEvent] = []
    orch = _make_orchestrator(
        client,
        assembler=assembler,
        pending_writer=pending_writer,
        exp_reader=exp_reader,
    )
    record = orch.submit(frame=frame, cancel_token=CancelToken(), on_event=events.append)

    assert OrchestratorEvent.Stage1Retry in events
    assert OrchestratorEvent.Stage1Failed in events
    assert OrchestratorEvent.Stage2Started not in events
    assert client.stream_chat.call_count == 2
    assert record.exception is not None
    assert record.exception["type"] == "network_error"
    assert record.exception["stage"] == "stage1"
    assert record.usage_total == {
        "prompt_tokens": 130,
        "cached_prompt_tokens": 12,
        "completion_tokens": 35,
        "total_tokens": 165,
    }
    pending_writer.save_partial.assert_called_once_with(record, "network_error")
    pending_writer.save_full.assert_not_called()


def test_stage2_retry_call_error_emits_stage2_failed_and_preserves_prior_tokens(
    frame, pending_writer, assembler, exp_reader
) -> None:
    """TimeoutError during Stage 2 retry emits Stage2Failed, saves partial, and keeps S1 + S2 initial tokens."""
    good_s1 = _make_usage_reply(
        VALID_STAGE1,
        prompt_tokens=150,
        cached_prompt_tokens=15,
        completion_tokens=45,
        total_tokens=195,
    )
    bad_s2 = _make_usage_reply(
        "{broken stage2",
        prompt_tokens=220,
        cached_prompt_tokens=25,
        completion_tokens=30,
        total_tokens=250,
    )
    client = MagicMock()
    client.stream_chat.side_effect = [good_s1, bad_s2, TimeoutError("stage2 retry timed out")]

    events: list[OrchestratorEvent] = []
    orch = _make_orchestrator(
        client,
        assembler=assembler,
        pending_writer=pending_writer,
        exp_reader=exp_reader,
    )
    record = orch.submit(frame=frame, cancel_token=CancelToken(), on_event=events.append)

    assert OrchestratorEvent.Stage1Done in events
    assert OrchestratorEvent.Stage2Retry in events
    assert OrchestratorEvent.Stage2Failed in events
    assert OrchestratorEvent.Stage2Done not in events
    assert client.stream_chat.call_count == 3
    assert record.exception is not None
    assert record.exception["type"] == "network_error"
    assert record.exception["stage"] == "stage2"
    assert record.usage_total == {
        "prompt_tokens": 370,
        "cached_prompt_tokens": 40,
        "completion_tokens": 75,
        "total_tokens": 445,
    }
    pending_writer.save_partial.assert_called_once_with(record, "network_error")
    pending_writer.save_full.assert_not_called()


def test_stage1_and_stage2_retries_accumulate_all_four_calls_on_completion(
    frame, pending_writer, assembler, exp_reader
) -> None:
    """Final completion accumulates initial + retry tokens from both Stage 1 and Stage 2."""
    bad_s1 = _make_usage_reply("{bad1", prompt_tokens=100, cached_prompt_tokens=10, completion_tokens=20)
    good_s1 = _make_usage_reply(VALID_STAGE1, prompt_tokens=150, cached_prompt_tokens=20, completion_tokens=30)
    bad_s2 = _make_usage_reply("{bad2", prompt_tokens=200, cached_prompt_tokens=30, completion_tokens=40)
    good_s2 = _make_usage_reply(VALID_STAGE2, prompt_tokens=250, cached_prompt_tokens=40, completion_tokens=50)

    client = MagicMock()
    client.stream_chat.side_effect = [bad_s1, good_s1, bad_s2, good_s2]

    events: list[OrchestratorEvent] = []
    orch = _make_orchestrator(
        client,
        assembler=assembler,
        pending_writer=pending_writer,
        exp_reader=exp_reader,
    )
    record = orch.submit(frame=frame, cancel_token=CancelToken(), on_event=events.append)

    assert record.exception is None
    assert OrchestratorEvent.Stage1Retry in events
    assert OrchestratorEvent.Stage2Retry in events
    assert OrchestratorEvent.RecordSaved in events
    assert record.usage_total == {
        "prompt_tokens": 700,
        "cached_prompt_tokens": 100,
        "completion_tokens": 140,
        "total_tokens": 840,
    }


def test_buffered_fallback_emits_only_when_provider_did_not_stream_tokens(
    frame, pending_writer, assembler, exp_reader
) -> None:
    """Non-streaming replies trigger buffered fallback; streamed replies are not duplicated."""
    s1_reply = _make_usage_reply(
        VALID_STAGE1,
        prompt_tokens=100,
        completion_tokens=50,
        reasoning_content="stage1 buffered reasoning",
    )
    s2_reply = _make_usage_reply(
        VALID_STAGE2,
        prompt_tokens=120,
        completion_tokens=60,
        reasoning_content="stage2 streamed reasoning",
    )

    call_idx = 0

    def _stream_chat(messages, *, on_reasoning_token, on_content_token, **kwargs):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            # Buffered gateway: does NOT invoke callbacks during stream_chat
            return s1_reply
        # Streaming gateway: invokes callbacks during stream_chat
        on_reasoning_token("stage2 streamed reasoning")
        on_content_token(s2_reply.content)
        return s2_reply

    client = MagicMock()
    client.stream_chat.side_effect = _stream_chat

    s1_reasoning: list[str] = []
    s1_content: list[str] = []
    s2_reasoning: list[str] = []
    s2_content: list[str] = []

    orch = _make_orchestrator(
        client,
        assembler=assembler,
        pending_writer=pending_writer,
        exp_reader=exp_reader,
    )
    record = orch.submit(
        frame=frame,
        cancel_token=CancelToken(),
        on_event=lambda _ev: None,
        on_stage1_reasoning=s1_reasoning.append,
        on_stage1_content=s1_content.append,
        on_stage2_reasoning=s2_reasoning.append,
        on_stage2_content=s2_content.append,
    )

    assert record.exception is None
    assert "".join(s1_reasoning) == "stage1 buffered reasoning"
    assert "".join(s1_content) == s1_reply.content
    assert "".join(s2_reasoning) == "stage2 streamed reasoning"
    assert "".join(s2_content) == s2_reply.content


def test_persist_program_error_saves_sanitized_partial_record(
    frame, pending_writer, assembler, exp_reader
) -> None:
    """persist_program_error writes a sanitized program_error partial record via pending_writer."""
    settings = Settings()
    settings.provider.api_key = "sk-secret-key-should-not-leak"
    settings.provider.base_url = "https://private.gateway.example/v1"
    settings.provider.model = "secret-model-id"
    settings.provider.thinking = True
    settings.provider.reasoning_effort = "high"
    settings.provider.context_window = 65536
    settings.general.decision_stance = "aggressive"

    orch = _make_orchestrator(
        MagicMock(),
        assembler=assembler,
        pending_writer=pending_writer,
        exp_reader=exp_reader,
        settings=settings,
    )

    record = orch.persist_program_error(frame, RuntimeError("unexpected crash"))

    assert isinstance(record, AnalysisRecord)
    assert record.exception == {
        "type": "program_error",
        "stage": "unknown",
        "message": "unexpected crash",
    }
    assert record.meta.symbol == frame.symbol
    assert record.meta.timeframe == frame.timeframe
    assert record.meta.bar_count == len(frame.bars)
    assert record.meta.decision_stance == "aggressive"
    assert record.meta.ai_provider == {
        "thinking": True,
        "reasoning_effort": "high",
        "context_window": 65536,
    }
    assert "api_key" not in record.meta.ai_provider
    assert "base_url" not in record.meta.ai_provider
    assert "model" not in record.meta.ai_provider
    assert "sk-secret-key-should-not-leak" not in json.dumps(record.model_dump())
    pending_writer.save_partial.assert_called_once_with(record, "program_error")


def test_persist_program_error_masks_api_key_in_returned_and_persisted_exception_message(
    frame, assembler, exp_reader, tmp_path: Path
) -> None:
    """persist_program_error masks api_key embedded in exc even when PendingWriter lacks that key."""
    secret_key = "sk-live-secret-987654321"
    masked_key = mask_secret(secret_key)

    settings = Settings()
    settings.provider.api_key = secret_key

    # PendingWriter intentionally has a stale/different key so masking must happen in persist_program_error.
    real_writer = PendingWriter(pending_dir=tmp_path, api_key="sk-stale-old-key")

    orch = _make_orchestrator(
        MagicMock(),
        assembler=assembler,
        pending_writer=real_writer,
        exp_reader=exp_reader,
        settings=settings,
    )

    record = orch.persist_program_error(
        frame,
        RuntimeError(f"gateway rejected header Bearer {secret_key}"),
    )

    assert isinstance(record, AnalysisRecord)
    assert record.exception is not None
    assert secret_key not in record.exception["message"]
    assert masked_key in record.exception["message"]

    persisted_path = tmp_path / f"{record.record_id}.json"
    assert persisted_path.is_file()
    raw_disk = persisted_path.read_text(encoding="utf-8")
    assert secret_key not in raw_disk
    persisted = json.loads(raw_disk)
    assert masked_key in persisted["exception"]["message"]
    assert persisted["_partial_reason"] == "program_error"


def test_persist_program_error_catches_writer_exception_and_returns_none(
    frame, pending_writer, assembler, exp_reader, caplog
) -> None:
    """persist_program_error logs a warning and returns None when save_partial raises."""
    pending_writer.save_partial.side_effect = OSError("disk full")

    orch = _make_orchestrator(
        MagicMock(),
        assembler=assembler,
        pending_writer=pending_writer,
        exp_reader=exp_reader,
    )

    with caplog.at_level(logging.WARNING, logger="pa_agent.orchestrator.two_stage"):
        result = orch.persist_program_error(frame, RuntimeError("boom"))

    assert result is None
    pending_writer.save_partial.assert_called_once()
    assert any("Failed to persist program_error record" in rec.message for rec in caplog.records)



