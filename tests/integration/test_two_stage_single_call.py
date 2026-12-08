"""Two-stage analysis only ever calls the configured model (spec #1, ticket #2).

Driven through ``TwoStageOrchestrator.submit()`` with a fake client: a call
failure ends the analysis with a classified error, nothing switches models,
and neither the settings object nor any file under ``config/`` is touched.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import httpx
import openai
import pytest

from pa_agent.ai.provider import CancelledError, LLMClient
from pa_agent.ai.router import route_strategy_files
from pa_agent.config.settings import AIProviderSettings, Settings
from pa_agent.orchestrator.two_stage import TwoStageOrchestrator
from pa_agent.util.threading import CancelToken, OrchestratorEvent
from tests.fixtures.adjudicators import schema_test_adjudicator

from .conftest import VALID_STAGE1, VALID_STAGE2, make_reply

#: A gateway that used to trigger model rotation, backup lanes and pools.
ARK_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    """Point every ``config/`` path at an empty temp dir."""
    from pa_agent.config import paths

    cfg = tmp_path / "config"
    cfg.mkdir()
    monkeypatch.setattr(paths, "CONFIG_DIR", cfg)
    monkeypatch.setattr(paths, "SETTINGS_JSON_PATH", cfg / "settings.json")
    return cfg


def _settings(**provider: object) -> Settings:
    base = {
        "model": "my-configured-model",
        "base_url": ARK_BASE_URL,
        "api_key": "sk-user-secret-key-123456",
        "thinking": True,
        "reasoning_effort": "high",
    }
    base.update(provider)
    return Settings(provider=AIProviderSettings(**base))


def _orchestrator(client, settings, *, assembler, pending_writer, exp_reader):
    return TwoStageOrchestrator(
        client=client,
        assembler=assembler,
        router=route_strategy_files,
        adjudicator=schema_test_adjudicator(settings.validation),
        pending_writer=pending_writer,
        exp_reader=exp_reader,
        settings=settings,
    )


def test_happy_path_calls_configured_client_once_per_stage(
    frame, pending_writer, assembler, exp_reader, config_dir
):
    settings = _settings()
    before = settings.model_dump()
    client = MagicMock(spec=LLMClient)
    client.stream_chat.side_effect = [make_reply(VALID_STAGE1), make_reply(VALID_STAGE2)]

    record = _orchestrator(
        client, settings,
        assembler=assembler, pending_writer=pending_writer, exp_reader=exp_reader,
    ).submit(frame=frame, cancel_token=CancelToken(), on_event=lambda _e: None)

    assert record.exception is None
    assert record.stage2_decision is not None
    assert client.stream_chat.call_count == 2
    for call in client.stream_chat.call_args_list:
        assert call.kwargs["thinking"] is True
        assert call.kwargs["reasoning_effort"] == "high"
    assert settings.model_dump() == before
    assert list(config_dir.iterdir()) == []


def _status_error(status: int, body: str) -> openai.APIStatusError:
    request = httpx.Request("POST", f"{ARK_BASE_URL}/chat/completions")
    response = httpx.Response(status, request=request)
    return openai.APIStatusError(f"Error code: {status} - {body}", response=response, body=None)


#: (exception raised by the client, expected type, expected status, provider text)
CALL_FAILURES = [
    pytest.param(
        httpx.ConnectError("connection refused by upstream"),
        "network_error", None, "connection refused by upstream", id="network",
    ),
    pytest.param(
        openai.APITimeoutError(request=httpx.Request("POST", ARK_BASE_URL)),
        "network_error", None, "timed out", id="timeout",
    ),
    pytest.param(
        _status_error(429, "rate limit exceeded for tpm"),
        "rate_limited", 429, "rate limit exceeded for tpm", id="429",
    ),
    pytest.param(
        _status_error(402, "insufficient balance"),
        "quota_exhausted", 402, "insufficient balance", id="402",
    ),
    pytest.param(
        _status_error(401, "invalid api key"),
        "auth_error", 401, "invalid api key", id="401",
    ),
    pytest.param(
        _status_error(403, "account overdue"),
        "auth_error", 403, "account overdue", id="403",
    ),
    pytest.param(
        _status_error(503, "upstream overloaded"),
        "server_error", 503, "upstream overloaded", id="5xx",
    ),
    pytest.param(
        _status_error(400, "model not found: openclaw_wb"),
        "provider_error", 400, "model not found: openclaw_wb", id="other-4xx",
    ),
]

EXCEPTION_KEYS = {"type", "stage", "message", "error_summary", "status_code"}


@pytest.mark.parametrize(("error", "kind", "status", "provider_text"), CALL_FAILURES)
def test_stage1_call_failure_ends_analysis_without_retry(
    error, kind, status, provider_text,
    frame, pending_writer, assembler, exp_reader, config_dir,
):
    settings = _settings()
    before = settings.model_dump()
    client = MagicMock(spec=LLMClient)
    client.stream_chat.side_effect = error
    events: list[OrchestratorEvent] = []

    record = _orchestrator(
        client, settings,
        assembler=assembler, pending_writer=pending_writer, exp_reader=exp_reader,
    ).submit(frame=frame, cancel_token=CancelToken(), on_event=events.append)

    assert client.stream_chat.call_count == 1
    assert OrchestratorEvent.Stage1Failed in events
    assert OrchestratorEvent.Stage2Started not in events
    exc = record.exception
    assert set(exc) == EXCEPTION_KEYS
    assert exc["type"] == kind
    assert exc["stage"] == "stage1"
    assert exc["status_code"] == status
    assert provider_text in exc["error_summary"]
    assert pending_writer.save_partial.call_args[0][1] == kind
    assert settings.model_dump() == before
    assert list(config_dir.iterdir()) == []


def test_call_failure_summary_masks_the_api_key(
    frame, pending_writer, assembler, exp_reader, config_dir
):
    settings = _settings()
    key = settings.provider.api_key
    client = MagicMock(spec=LLMClient)
    client.stream_chat.side_effect = _status_error(401, f"invalid api key {key}")

    record = _orchestrator(
        client, settings,
        assembler=assembler, pending_writer=pending_writer, exp_reader=exp_reader,
    ).submit(frame=frame, cancel_token=CancelToken(), on_event=lambda _e: None)

    assert key not in record.exception["error_summary"]
    assert key not in record.exception["message"]
    assert key[-4:] in record.exception["error_summary"]


@pytest.mark.parametrize(("error", "kind", "status", "provider_text"), CALL_FAILURES)
def test_stage2_call_failure_ends_analysis_without_retry(
    error, kind, status, provider_text,
    frame, pending_writer, assembler, exp_reader, config_dir,
):
    settings = _settings()
    before = settings.model_dump()
    client = MagicMock(spec=LLMClient)
    client.stream_chat.side_effect = [make_reply(VALID_STAGE1), error]
    events: list[OrchestratorEvent] = []

    record = _orchestrator(
        client, settings,
        assembler=assembler, pending_writer=pending_writer, exp_reader=exp_reader,
    ).submit(frame=frame, cancel_token=CancelToken(), on_event=events.append)

    assert client.stream_chat.call_count == 2
    assert OrchestratorEvent.Stage2Failed in events
    assert record.stage1_diagnosis is not None
    exc = record.exception
    assert set(exc) == EXCEPTION_KEYS
    assert exc["type"] == kind
    assert exc["stage"] == "stage2"
    assert exc["status_code"] == status
    assert provider_text in exc["error_summary"]
    assert settings.model_dump() == before
    assert list(config_dir.iterdir()) == []


def _invalid_reply():
    reply = make_reply({})
    reply.content = "{not json"
    reply.raw = {"content": reply.content}
    return reply


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_validation_retry_goes_to_same_client_and_its_failure_ends_analysis(
    stage, frame, pending_writer, assembler, exp_reader, config_dir
):
    settings = _settings()
    settings.validation.retry_enabled = True
    settings.validation.retry_max = 3
    settings.validation.retry_stage2 = True
    before = settings.model_dump()
    retry_error = httpx.ReadError("connection reset during retry")
    client = MagicMock(spec=LLMClient)
    if stage == "stage1":
        client.stream_chat.side_effect = [_invalid_reply(), retry_error]
    else:
        client.stream_chat.side_effect = [make_reply(VALID_STAGE1), _invalid_reply(), retry_error]
    events: list[OrchestratorEvent] = []

    record = _orchestrator(
        client, settings,
        assembler=assembler, pending_writer=pending_writer, exp_reader=exp_reader,
    ).submit(frame=frame, cancel_token=CancelToken(), on_event=events.append)

    retry_event = (
        OrchestratorEvent.Stage1Retry if stage == "stage1" else OrchestratorEvent.Stage2Retry
    )
    assert events.count(retry_event) == 1
    assert client.stream_chat.call_count == (2 if stage == "stage1" else 3)
    assert record.exception["type"] == "network_error"
    assert record.exception["stage"] == stage
    assert "connection reset during retry" in record.exception["error_summary"]
    assert settings.model_dump() == before
    assert list(config_dir.iterdir()) == []


def test_small_model_uses_the_full_two_stage_prompts(
    frame, pending_writer, assembler, exp_reader, config_dir
):
    """glm-4-flash used to get a lite prompt and a locally faked Stage 1."""
    settings = _settings(model="glm-4-flash", base_url="https://open.bigmodel.cn/api/paas/v4")
    client = MagicMock(spec=LLMClient)
    client.stream_chat.side_effect = [make_reply(VALID_STAGE1), make_reply(VALID_STAGE2)]

    record = _orchestrator(
        client, settings,
        assembler=assembler, pending_writer=pending_writer, exp_reader=exp_reader,
    ).submit(frame=frame, cancel_token=CancelToken(), on_event=lambda _e: None)

    assert record.exception is None
    assert client.stream_chat.call_count == 2
    assert client.stream_chat.call_args_list[0].args[0] == assembler.build_stage1.return_value
    assert client.stream_chat.call_args_list[1].args[0] == (
        assembler.build_stage2_continuation.return_value
    )


def test_quota_text_in_model_output_is_reported_as_generic_quota_error(
    frame, pending_writer, assembler, exp_reader, config_dir
):
    client = MagicMock(spec=LLMClient)
    quota = make_reply({})
    quota.content = "错误码: 402 积分已用完"
    quota.raw = {"content": quota.content}
    client.stream_chat.side_effect = [quota]

    record = _orchestrator(
        client, _settings(),
        assembler=assembler, pending_writer=pending_writer, exp_reader=exp_reader,
    ).submit(frame=frame, cancel_token=CancelToken(), on_event=lambda _e: None)

    assert client.stream_chat.call_count == 1
    assert record.exception["type"] == "quota_exhausted"
    assert record.exception["stage"] == "stage1"
    assert "当前 API 额度不足" in record.exception["message"]
    assert "OpenClaw" not in record.exception["message"]


def test_provider_cancelled_error_propagates_unchanged(
    frame, pending_writer, assembler, exp_reader, config_dir
):
    client = MagicMock(spec=LLMClient)
    client.stream_chat.side_effect = CancelledError("user cancelled mid-stream")

    with pytest.raises(CancelledError, match="user cancelled mid-stream"):
        _orchestrator(
            client, _settings(),
            assembler=assembler, pending_writer=pending_writer, exp_reader=exp_reader,
        ).submit(frame=frame, cancel_token=CancelToken(), on_event=lambda _e: None)

    pending_writer.save_partial.assert_not_called()
