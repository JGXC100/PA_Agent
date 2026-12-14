"""FreeChatSession.send calls only the configured model, exactly once.

Follow-up chat (追问) talks to the one client built from the user's settings.
A failing call surfaces its error to the caller untouched: no spare model, no
spare lane, no provider fallback chain, and the in-memory settings are never
modified.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import httpx
import openai
import pytest

from pa_agent.ai.provider import CancelledError
from pa_agent.config.settings import AIProviderSettings, Settings
from pa_agent.orchestrator.free_chat import FreeChatSession
from pa_agent.records.schema import AnalysisRecord, FollowupTurn, RecordMeta
from pa_agent.util.threading import CancelToken

_REQUEST = httpx.Request("POST", "https://api.deepseek.com/v1/chat/completions")


def _reply(content: str = "可以继续持有") -> MagicMock:
    reply = MagicMock()
    reply.content = content
    reply.reasoning_content = "思考"
    reply.usage.prompt_tokens = 10
    reply.usage.completion_tokens = 5
    reply.usage.cached_prompt_tokens = 0
    reply.usage.total_tokens = 15
    return reply


def _base_record() -> AnalysisRecord:
    return AnalysisRecord(
        meta=RecordMeta(
            timestamp_local_iso="2026-12-08T10:00:00.000",
            timestamp_local_ms=1_796_700_000_000,
            symbol="XAUUSD",
            timeframe="15m",
            bar_count=2,
            ai_provider={"model": "deepseek-chat"},
        ),
        kline_data=[],
        htf_text="",
        stage1_messages=[],
        stage1_response=None,
        stage1_diagnosis=None,
        stage2_messages=[],
        stage2_response={"content": "", "reasoning_content": ""},
        stage2_decision={"decision": {"order_type": "不下单"}},
        strategy_files_used=[],
        experience_loaded=[],
        exception=None,
        usage_total={},
    )


def _legacy_settings() -> Settings:
    """Settings loaded from an old settings.json that still lists spare channels."""
    return Settings.model_validate(
        {
            "provider": {
                "model": "deepseek-chat",
                "base_url": "https://api.deepseek.com/v1",
                "api_key": "sk-user",
                "fallbacks": [
                    {
                        "model": "glm-4-flash",
                        "base_url": "https://open.bigmodel.cn/api/paas/v4",
                        "api_key": "glm-key",
                    }
                ],
                "backup_glm_api_key": "glm-backup-key",
            }
        }
    )


def _session(client: MagicMock, settings: Settings) -> tuple[FreeChatSession, MagicMock]:
    pending_writer = MagicMock()
    session = FreeChatSession(
        base_record=_base_record(),
        client=client,
        assembler=MagicMock(),
        pending_writer=pending_writer,
        ledger=MagicMock(),
        settings=settings,
    )
    return session, pending_writer


def _client_calls(client: MagicMock) -> list[str]:
    """Names of every method invoked on the fake client."""
    return [name for name, _args, _kwargs in client.method_calls]


def test_success_returns_reply_from_a_single_call():
    client = MagicMock()
    answer = _reply()
    client.stream_chat.return_value = answer
    session, _ = _session(client, _legacy_settings())

    reply = session.send("还能持有吗？", CancelToken())

    assert reply is answer
    assert _client_calls(client) == ["stream_chat"]


@pytest.mark.parametrize(
    "error",
    [
        openai.APIConnectionError(request=_REQUEST),
        openai.RateLimitError(
            "rate limited",
            response=httpx.Response(429, request=_REQUEST),
            body=None,
        ),
        openai.InternalServerError(
            "bad gateway",
            response=httpx.Response(502, request=_REQUEST),
            body=None,
        ),
    ],
    ids=["network", "429", "5xx"],
)
def test_call_failure_is_raised_as_is_after_one_call(error):
    client = MagicMock()
    client.stream_chat.side_effect = error
    settings = _legacy_settings()
    before = settings.model_dump()
    session, _ = _session(client, settings)

    with pytest.raises(type(error)) as raised:
        session.send("还能持有吗？", CancelToken())

    assert raised.value is error
    assert _client_calls(client) == ["stream_chat"]
    assert settings.model_dump() == before


def test_settings_are_unchanged_by_a_successful_follow_up():
    client = MagicMock()
    client.stream_chat.return_value = _reply()
    settings = _legacy_settings()
    before = settings.model_dump()
    session, _ = _session(client, settings)

    session.send("还能持有吗？", CancelToken())

    assert settings.model_dump() == before


def test_cancel_during_call_records_cancelled_turn_and_reraises():
    client = MagicMock()
    client.stream_chat.side_effect = CancelledError("user cancelled")
    session, pending_writer = _session(client, _legacy_settings())

    with pytest.raises(CancelledError):
        session.send("还能持有吗？", CancelToken())

    assert _client_calls(client) == ["stream_chat"]
    (_record_id, turn), _ = pending_writer.append_followup.call_args
    assert turn.cancelled is True
    assert turn.ai_content == ""


def test_cancel_before_call_never_reaches_the_client():
    client = MagicMock()
    session, pending_writer = _session(client, _legacy_settings())
    token = CancelToken()
    token.set()

    with pytest.raises(CancelledError):
        session.send("还能持有吗？", token)

    assert _client_calls(client) == []
    (_record_id, turn), _ = pending_writer.append_followup.call_args
    assert turn.cancelled is True


def test_send_signature_omits_removed_on_progress_parameter():
    import inspect

    assert "on_progress" not in inspect.signature(FreeChatSession.send).parameters


@pytest.mark.parametrize(
    ("base_url", "model", "expect_reasoning"),
    [
        ("https://api.xiaomimimo.com/v1", "mimo-v2.5-pro", True),
        ("https://api.b.ai/v1", "deepseek-v4-flash", True),
        ("https://api.deepseek.com/v1", "deepseek-reasoner", False),
        ("https://api.openai.com/v1", "gpt-4o", False),
    ],
    ids=["mimo", "bai", "deepseek", "openai_compat"],
)
def test_multi_turn_preserves_reasoning_for_mimo_and_bai_only(
    base_url: str,
    model: str,
    expect_reasoning: bool,
):
    client = MagicMock()
    turn1_reply = _reply("第一轮回复")
    turn1_reply.reasoning_content = "turn-1 chain of thought"
    turn2_reply = _reply("第二轮回复")
    client.stream_chat.side_effect = [turn1_reply, turn2_reply]

    settings = Settings(
        provider=AIProviderSettings(base_url=base_url, model=model, api_key="sk-test")
    )
    session, _ = _session(client, settings)

    session.send("第一问", CancelToken())
    session.send("第二问", CancelToken())

    second_call_messages = client.stream_chat.call_args_list[1].args[0]
    turn1_assistant = next(
        m for m in second_call_messages if m["role"] == "assistant" and m["content"] == "第一轮回复"
    )
    if expect_reasoning:
        assert turn1_assistant.get("reasoning_content") == "turn-1 chain of thought"
    else:
        assert "reasoning_content" not in turn1_assistant


def test_load_existing_turns_hydrates_context_advances_turn_and_honors_record_id_override():
    client = MagicMock()
    reply = _reply("第3轮延续回答")
    reply.reasoning_content = "第3轮推理"
    client.stream_chat.return_value = reply

    pending_writer = MagicMock()
    session = FreeChatSession(
        base_record=_base_record(),
        client=client,
        assembler=MagicMock(),
        pending_writer=pending_writer,
        ledger=MagicMock(),
        settings=_legacy_settings(),
        record_id="2026-12-08_18-00-00_XAUUSD_15m",
    )

    prior_turns = [
        FollowupTurn(
            turn=1,
            ts_ms=1_796_700_100_000,
            user="第一问: 支撑在哪?",
            ai_content="第一答: 看 2640 支撑。",
            ai_reasoning="第一轮思考",
            usage={"prompt_tokens": 50, "cached_prompt_tokens": 0, "completion_tokens": 20, "total_tokens": 70},
            cancelled=False,
        ),
        FollowupTurn(
            turn=2,
            ts_ms=1_796_700_200_000,
            user="被取消的一问",
            ai_content="",
            ai_reasoning=None,
            usage={"prompt_tokens": 0, "cached_prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            cancelled=True,
        ),
    ]
    session.load_existing_turns(prior_turns)

    assert session.record_id == "2026-12-08_18-00-00_XAUUSD_15m"
    assert session.turn_count == 2
    assert len(session.history_full) == 2

    session.send("那跌破 2640 怎么办?", CancelToken())

    sent_messages = client.stream_chat.call_args.args[0]
    assert any(m["role"] == "user" and m["content"] == "第一问: 支撑在哪?" for m in sent_messages)
    assert any(m["role"] == "assistant" and m["content"] == "第一答: 看 2640 支撑。" for m in sent_messages)
    assert not any(m.get("content") == "被取消的一问" for m in sent_messages)
    assert sent_messages[-1] == {"role": "user", "content": "那跌破 2640 怎么办?"}

    (written_record_id, written_turn), _ = pending_writer.append_followup.call_args
    assert written_record_id == "2026-12-08_18-00-00_XAUUSD_15m"
    assert written_turn.turn == 3
    assert written_turn.ai_content == "第3轮延续回答"
    assert written_turn.ai_reasoning == "第3轮推理"
    assert session.last_persisted_turn == written_turn



