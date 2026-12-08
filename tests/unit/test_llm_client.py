"""Unit tests for LLMClient (task 6.5)."""
from __future__ import annotations

import sys
import pytest
from unittest.mock import MagicMock, patch, call
from pa_agent.config.settings import AIProviderSettings
from pa_agent.ai.llm_client import (
    LLMClient,
    AIReply,
    AIUsage,
    CancelledError,
    _completion_max_tokens,
    _is_native_model,
)


def _make_settings(api_key: str = "sk-test-1234abcd") -> AIProviderSettings:
    s = AIProviderSettings()
    s.api_key = api_key
    return s


def _make_mock_response(content: str = "hello", reasoning: str = "thinking...") -> MagicMock:
    msg = MagicMock()
    msg.content = content
    msg.reasoning_content = reasoning
    choice = MagicMock()
    choice.message = msg
    usage = MagicMock()
    usage.prompt_tokens = 100
    usage.completion_tokens = 50
    usage.total_tokens = 150
    usage.prompt_tokens_details = MagicMock()
    usage.prompt_tokens_details.cached_tokens = 20
    resp = MagicMock()
    resp.choices = [choice]
    resp.usage = usage
    resp.id = "req-abc123"
    resp.model = "deepseek-v4-pro"
    return resp


def test_chat_does_not_send_forbidden_params():
    """chat() must never pass temperature/top_p/presence_penalty/frequency_penalty."""
    settings = _make_settings()
    client = LLMClient(settings)

    mock_resp = _make_mock_response()
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = mock_resp

    with patch("pa_agent.ai.llm_client._OpenAI", mock_openai):
        reply = client.chat([{"role": "user", "content": "hi"}])

    call_kwargs = mock_openai.return_value.chat.completions.create.call_args
    kwargs = call_kwargs.kwargs if call_kwargs.kwargs else {}
    all_kwargs = {**(call_kwargs.args[0] if call_kwargs.args else {}), **kwargs}

    for forbidden in ("temperature", "top_p", "presence_penalty", "frequency_penalty"):
        assert forbidden not in all_kwargs, f"Forbidden param '{forbidden}' was sent to API"


def test_chat_extra_body_thinking_enabled():
    """上游 v4+ uses thinking.type=adaptive + output_config.effort."""
    settings = _make_settings()
    settings.base_url = "https://api.deepseek.com"
    settings.model = "deepseek-v4-pro"
    settings.thinking = True
    settings.reasoning_effort = "max"
    client = LLMClient(settings)

    mock_resp = _make_mock_response()
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = mock_resp

    with patch("pa_agent.ai.llm_client._OpenAI", mock_openai):
        client.chat([{"role": "user", "content": "hi"}])

    call_kwargs = mock_openai.return_value.chat.completions.create.call_args
    kwargs = call_kwargs.kwargs
    assert kwargs["extra_body"]["thinking"]["type"] == "adaptive"
    assert kwargs["extra_body"]["output_config"]["effort"] == "max"
    assert kwargs["reasoning_effort"] == "max"


def test_completion_max_tokens_deepseek_cap():
    settings = _make_settings()
    settings.base_url = "https://api.deepseek.com"
    settings.model = "deepseek-v4-pro"
    assert _completion_max_tokens(settings, extra_body={}, effort="max") == 384_000


def test_sensenova_thinking_uses_enabled_disabled_not_adaptive():
    """备用通道 (token.spare.cn) 网关只接受 thinking.type 的
    enabled/disabled/auto，不接受 DeepSeek 原生的 adaptive。
    即使用户模型名是 deepseek-v4-flash，参数格式也随 备用通道 网关。"""
    from pa_agent.ai.llm_client import _resolve_thinking_params

    settings = _make_settings()
    settings.base_url = "https://token.sensenova.cn/api/llm/v1"
    settings.model = "deepseek-v4-flash"
    settings.thinking = True
    settings.reasoning_effort = "high"

    # 开启思考 → enabled
    extra, effort = _resolve_thinking_params(settings, thinking=True, reasoning_effort="high")
    assert extra["thinking"]["type"] == "enabled"
    assert "adaptive" not in str(extra)
    assert "output_config" not in extra
    assert effort == "high"

    # 关闭思考 → disabled
    extra2, effort2 = _resolve_thinking_params(settings, thinking=False, reasoning_effort="high")
    assert extra2["thinking"]["type"] == "disabled"
    assert effort2 is None


def test_completion_max_tokens_unknown_gateway_global_cap():
    settings = _make_settings()
    settings.base_url = "https://api.example-proxy.com/v1"
    settings.model = "some-model"
    assert _completion_max_tokens(settings, extra_body={}, effort="max") == 384_000


def test_completion_max_tokens_bai_caps_at_8192():
    """第三方网关 (api.b.ai) 网关的 deepseek-v4-flash completion 上限为 8192，
    不能套用默认的 384000，否则上游 400。"""
    settings = _make_settings()
    settings.base_url = "https://api.b.ai/v1"
    settings.model = "deepseek-v4-flash"
    assert _completion_max_tokens(settings, extra_body={}, effort="high") == 8_192


def test_bai_thinking_uses_deepseek_adaptive_not_enabled():
    """第三方网关 deepseek-v4-flash 用 上游 原生 thinking 格式
    （thinking.type=adaptive + output_config.effort），即 thinkingFormat=deepseek，
    不是 备用通道 那种 enabled。"""
    from pa_agent.ai.llm_client import _resolve_thinking_params

    settings = _make_settings()
    settings.base_url = "https://api.b.ai/v1"
    settings.model = "deepseek-v4-flash"
    settings.thinking = True
    settings.reasoning_effort = "high"

    extra, effort = _resolve_thinking_params(settings, thinking=True, reasoning_effort="high")
    assert extra["thinking"]["type"] == "adaptive"
    assert extra["output_config"]["effort"] == "high"
    assert effort == "high"

    extra2, effort2 = _resolve_thinking_params(settings, thinking=False, reasoning_effort="high")
    assert extra2["thinking"]["type"] == "disabled"
    assert "output_config" not in extra2
    assert effort2 is None


def test_bai_max_effort_clamped_to_high():
    """第三方网关 声明的 reasoningEfforts 只有 low/medium/high；把 max 夹到 high。"""
    from pa_agent.ai.llm_client import _resolve_thinking_params

    settings = _make_settings()
    settings.base_url = "https://api.b.ai/v1"
    settings.model = "deepseek-v4-flash"

    extra, effort = _resolve_thinking_params(settings, thinking=True, reasoning_effort="max")
    assert extra["output_config"]["effort"] == "high"
    assert effort == "high"


def test_bai_chat_sends_capped_max_tokens():
    settings = _make_settings()
    settings.base_url = "https://api.b.ai/v1"
    settings.model = "deepseek-v4-flash"
    settings.thinking = True
    settings.reasoning_effort = "high"
    client = LLMClient(settings)

    mock_resp = _make_mock_response()
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = mock_resp

    with patch("pa_agent.ai.llm_client._OpenAI", mock_openai):
        client.chat([{"role": "user", "content": "hi"}])

    kwargs = mock_openai.return_value.chat.completions.create.call_args.kwargs
    assert kwargs["max_tokens"] == 8_192
    assert kwargs["extra_body"]["thinking"]["type"] == "adaptive"
    assert kwargs["extra_body"]["output_config"]["effort"] == "high"


def test_completion_max_tokens_packy_claude_cap():
    settings = _make_settings()
    settings.base_url = "https://www.packyapi.com/v1"
    settings.model = "claude-sonnet-4-6"
    extra_body = {"thinking": {"type": "enabled", "budget_tokens": 127_999}}
    assert _completion_max_tokens(settings, extra_body=extra_body, effort="max") == 128_000


def test_packy_hoists_system_message_to_extra_body():
    from pa_agent.ai.llm_client import _prepare_chat_messages

    settings = _make_settings()
    settings.base_url = "https://www.packyapi.com/v1"
    settings.model = "claude-sonnet-4-6"
    msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "USR"},
    ]
    api_msgs, system = _prepare_chat_messages(settings, msgs)
    assert system == "SYS"
    assert api_msgs == [{"role": "user", "content": "USR"}]


def test_packy_claude_thinking_uses_budget_not_reasoning_effort():
    settings = _make_settings()
    settings.base_url = "https://www.packyapi.com/v1"
    settings.model = "claude-sonnet-4-6"
    settings.thinking = True
    from pa_agent.ai.llm_client import _resolve_thinking_params

    extra, effort = _resolve_thinking_params(settings, thinking=True, reasoning_effort="max")
    assert effort is None
    assert extra["thinking"]["type"] == "enabled"
    assert extra["thinking"]["budget_tokens"] == 127_999


def test_chat_sends_max_tokens_when_thinking():
    settings = _make_settings()
    settings.base_url = "https://api.deepseek.com"
    settings.model = "deepseek-v4-pro"
    settings.thinking = True
    settings.reasoning_effort = "medium"
    client = LLMClient(settings)

    mock_resp = _make_mock_response()
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = mock_resp

    with patch("pa_agent.ai.llm_client._OpenAI", mock_openai):
        client.chat([{"role": "user", "content": "hi"}])

    kwargs = mock_openai.return_value.chat.completions.create.call_args.kwargs
    assert kwargs["max_tokens"] == 384_000


def test_chat_yunwu_opus_47_sends_adaptive_thinking():
    settings = _make_settings()
    settings.base_url = "https://yunwu.ai/v1"
    settings.model = "claude-opus-4-7"
    settings.thinking = True
    settings.reasoning_effort = "high"
    client = LLMClient(settings)

    mock_resp = _make_mock_response()
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = mock_resp

    with patch("pa_agent.ai.llm_client._OpenAI", mock_openai):
        client.chat([{"role": "user", "content": "hi"}])

    kwargs = mock_openai.return_value.chat.completions.create.call_args.kwargs
    assert kwargs["extra_body"]["thinking"] == {"type": "adaptive"}
    assert kwargs["extra_body"]["output_config"] == {"effort": "high"}
    assert kwargs["reasoning_effort"] == "high"


def test_chat_yunwu_thinking_off_sends_nothing():
    settings = _make_settings()
    settings.base_url = "https://yunwu.ai/v1"
    settings.model = "claude-opus-4-7"
    settings.thinking = False
    client = LLMClient(settings)

    mock_resp = _make_mock_response()
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = mock_resp

    with patch("pa_agent.ai.llm_client._OpenAI", mock_openai):
        client.chat([{"role": "user", "content": "hi"}])

    kwargs = mock_openai.return_value.chat.completions.create.call_args.kwargs
    assert "extra_body" not in kwargs
    assert "reasoning_effort" not in kwargs


def test_chat_cancel_token_raises():
    """If cancel_token is set, chat() raises CancelledError before calling API."""
    from pa_agent.util.threading import CancelToken
    settings = _make_settings()
    client = LLMClient(settings)

    token = CancelToken()
    token.set()

    mock_openai = MagicMock()
    with patch("pa_agent.ai.llm_client._OpenAI", mock_openai):
        with pytest.raises(CancelledError):
            client.chat([{"role": "user", "content": "hi"}], cancel_token=token)

    # API must NOT have been called
    mock_openai.return_value.chat.completions.create.assert_not_called()


def test_chat_no_plaintext_key_in_logs(caplog):
    """API key must not appear in log output."""
    import logging
    settings = _make_settings(api_key="sk-super-secret-9999")
    client = LLMClient(settings)

    mock_resp = _make_mock_response()
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = mock_resp

    with caplog.at_level(logging.DEBUG, logger="pa_agent.ai.llm_client"):
        with patch("pa_agent.ai.llm_client._OpenAI", mock_openai):
            client.chat([{"role": "user", "content": "hi"}])

    for record in caplog.records:
        assert "sk-super-secret-9999" not in record.getMessage(), (
            f"Plaintext API key found in log: {record.getMessage()}"
        )


def test_chat_returns_aireply_fields():
    """chat() returns an AIReply with all expected fields populated."""
    settings = _make_settings()
    client = LLMClient(settings)

    mock_resp = _make_mock_response(content="answer", reasoning="thought")
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = mock_resp

    with patch("pa_agent.ai.llm_client._OpenAI", mock_openai):
        reply = client.chat([{"role": "user", "content": "hi"}])

    assert isinstance(reply, AIReply)
    assert reply.content == "answer"
    assert reply.reasoning_content == "thought"
    assert reply.usage.prompt_tokens == 100
    assert reply.usage.completion_tokens == 50
    assert reply.request_id == "req-abc123"
    assert reply.latency_ms >= 0


def test_non_deepseek_model_is_not_treated_as_deepseek_model() -> None:
    assert _is_native_model("gpt-4o") is False
    assert _is_native_model("deepseek-v4-pro") is True


def test_mimo_chat_sends_enable_thinking_extra_body() -> None:
    settings = _make_settings()
    settings.base_url = "https://api.xiaomimimo.com/v1"
    settings.model = "mimo-v2-flash"
    settings.thinking = True
    client = LLMClient(settings)

    mock_resp = _make_mock_response()
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = mock_resp

    with patch("pa_agent.ai.llm_client._OpenAI", mock_openai):
        client.chat([{"role": "user", "content": "hi"}])

    kwargs = mock_openai.return_value.chat.completions.create.call_args.kwargs
    assert kwargs["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}
    assert kwargs["max_tokens"] == 65_536


def test_mimo_chat_patches_tool_call_messages_before_send() -> None:
    settings = _make_settings()
    settings.base_url = "https://api.xiaomimimo.com/v1"
    settings.model = "mimo-v2.5-pro"
    settings.thinking = False
    client = LLMClient(settings)

    mock_resp = _make_mock_response()
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = mock_resp

    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "x", "arguments": "{}"},
                }
            ],
        },
    ]

    with patch("pa_agent.ai.llm_client._OpenAI", mock_openai):
        client.chat(messages)

    sent_messages = mock_openai.return_value.chat.completions.create.call_args.kwargs["messages"]
    assert sent_messages[1]["reasoning_content"] == ""


# ---------------------------------------------------------------------------
# Single request per call: no backoff, no SDK retries, no model rewriting.
# ---------------------------------------------------------------------------


def _rate_limit_error() -> Exception:
    import httpx
    import openai

    request = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    response = httpx.Response(429, request=request, json={"error": {"message": "rate limited"}})
    return openai.RateLimitError("Error code: 429 - rate limited", response=response, body=None)


def test_chat_429_sends_one_request_and_raises_immediately() -> None:
    import openai

    client = LLMClient(_make_settings())
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.side_effect = _rate_limit_error()

    with patch("pa_agent.ai.llm_client._OpenAI", mock_openai), patch("time.sleep") as sleep:
        with pytest.raises(openai.RateLimitError):
            client.chat([{"role": "user", "content": "hi"}])

    assert mock_openai.return_value.chat.completions.create.call_count == 1
    sleep.assert_not_called()
    # The SDK's own retry loop is disabled too, so the one call is one HTTP request.
    assert mock_openai.call_args.kwargs["max_retries"] == 0


def test_stream_chat_429_sends_one_request_and_raises_immediately() -> None:
    import openai

    client = LLMClient(_make_settings())
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.side_effect = _rate_limit_error()

    with patch("pa_agent.ai.llm_client._OpenAI", mock_openai), patch("time.sleep") as sleep:
        with pytest.raises(openai.RateLimitError):
            client.stream_chat([{"role": "user", "content": "hi"}])

    assert mock_openai.return_value.chat.completions.create.call_count == 1
    sleep.assert_not_called()
    assert mock_openai.call_args.kwargs["max_retries"] == 0


def test_stream_chat_server_error_is_not_resent() -> None:
    import httpx
    import openai

    request = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    response = httpx.Response(503, request=request)
    error = openai.InternalServerError("Error code: 503", response=response, body=None)

    client = LLMClient(_make_settings())
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.side_effect = error

    with patch("pa_agent.ai.llm_client._OpenAI", mock_openai):
        with pytest.raises(openai.InternalServerError):
            client.stream_chat([{"role": "user", "content": "hi"}])

    assert mock_openai.return_value.chat.completions.create.call_count == 1


ARK_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"


@pytest.mark.parametrize("model", ["deepseek-flash", "DeepSeek-Flash", "glm-5-3-flash-260828"])
def test_configured_model_name_is_sent_verbatim_on_gateway(model: str) -> None:
    """Names that used to be in the gateway alias table are not rewritten."""
    settings = AIProviderSettings(model=model, base_url=ARK_BASE_URL, api_key="sk-ark", thinking=False)
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = _make_mock_response()

    with patch("pa_agent.ai.llm_client._OpenAI", mock_openai):
        LLMClient(settings).chat([{"role": "user", "content": "hi"}])
        LLMClient(settings).stream_chat([{"role": "user", "content": "hi"}])

    sent = [c.kwargs["model"] for c in mock_openai.return_value.chat.completions.create.call_args_list]
    assert sent == [model, model]


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_gateway_thinking_effort_comes_from_user_config(effort: str) -> None:
    settings = AIProviderSettings(
        model="doubao-seed-2-1-lite-260915",
        base_url=ARK_BASE_URL,
        api_key="sk-ark",
        thinking=True,
        reasoning_effort=effort,
    )
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = _make_mock_response()

    with patch("pa_agent.ai.llm_client._OpenAI", mock_openai):
        LLMClient(settings).chat([{"role": "user", "content": "hi"}])

    kwargs = mock_openai.return_value.chat.completions.create.call_args.kwargs
    assert kwargs["reasoning_effort"] == effort
    assert kwargs["extra_body"]["thinking"]["type"] == "enabled"


def test_gateway_max_effort_is_clamped_to_high() -> None:
    """The gateway only accepts low/medium/high; protocol compat clamps max."""
    settings = AIProviderSettings(
        model="doubao-seed-2-1-lite-260915",
        base_url=ARK_BASE_URL,
        api_key="sk-ark",
        thinking=True,
        reasoning_effort="max",
    )
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = _make_mock_response()

    with patch("pa_agent.ai.llm_client._OpenAI", mock_openai):
        LLMClient(settings).chat([{"role": "user", "content": "hi"}])

    assert mock_openai.return_value.chat.completions.create.call_args.kwargs["reasoning_effort"] == "high"


def test_stream_chat_resends_without_stream_options_only_when_provider_rejects_it() -> None:
    """Provider compat: a 400 on stream_options gets one resend without it."""
    import httpx
    import openai

    request = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    rejected = openai.BadRequestError(
        "stream_options is not supported",
        response=httpx.Response(400, request=request),
        body=None,
    )
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.side_effect = [rejected, iter([])]

    with patch("pa_agent.ai.llm_client._OpenAI", mock_openai):
        LLMClient(_make_settings()).stream_chat([{"role": "user", "content": "hi"}])

    calls = mock_openai.return_value.chat.completions.create.call_args_list
    assert len(calls) == 2
    assert "stream_options" in calls[0].kwargs
    assert "stream_options" not in calls[1].kwargs


@pytest.mark.parametrize(
    "model",
    [
        "openclaw",
        "openclaw/main",
        "openclaw_wb",
        "openclaw_wb/auto",
        "openclaw_twc",
        "openclaw_twc/glm-5.1",
        "openclaw_qc",
        "openclaw_qc/qmodel_38max",
    ],
)
def test_legacy_openclaw_model_names_sent_verbatim_without_special_params(model: str) -> None:
    """Legacy openclaw* model names are sent verbatim with no connector routing or tool_choice injection."""
    settings = AIProviderSettings(
        model=model,
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        thinking=False,
    )
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.side_effect = [
        _make_mock_response(),
        iter([]),
    ]

    with patch("pa_agent.ai.llm_client._OpenAI", mock_openai):
        LLMClient(settings).chat([{"role": "user", "content": "hi"}])
        LLMClient(settings).stream_chat([{"role": "user", "content": "hi"}])

    calls = mock_openai.return_value.chat.completions.create.call_args_list
    assert [c.kwargs["model"] for c in calls] == [model, model]
    for c in calls:
        extra = c.kwargs.get("extra_body") or {}
        assert "tool_choice" not in extra


def test_llm_client_does_not_expose_update_provider() -> None:
    """Provider switching at runtime is removed; rebuild LLMClient on settings save."""
    assert not hasattr(LLMClient, "update_provider")
    assert not hasattr(LLMClient(_make_settings()), "update_provider")


