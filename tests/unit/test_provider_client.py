"""Seam-level behavioral tests for LLMClient via injected client_factory fakes."""
from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

import pa_agent.ai.provider as provider_seam
from pa_agent.ai.provider import (
    AIReply,
    AIUsage,
    CancelledError,
    ClientFactory,
    LLMClient,
    ProviderProfile,
    format_assistant_turn,
    format_provider_status_label,
    resolve_provider_profile,
)
from pa_agent.config.settings import AIProviderSettings


def _settings(
    *,
    base_url: str = "https://api.deepseek.com",
    model: str = "deepseek-v4-pro",
    api_key: str = "sk-test-1234abcd",
    thinking: bool = True,
    reasoning_effort: str = "low",
) -> AIProviderSettings:
    return AIProviderSettings(
        base_url=base_url,
        model=model,
        api_key=api_key,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
    )


def _make_response(
    *,
    content: str = "hello",
    reasoning_content: str | None = "thinking...",
    reasoning_details: list[Any] | None = None,
    tool_calls: list[Any] | None = None,
    prompt_tokens: int = 100,
    completion_tokens: int = 50,
    total_tokens: int = 150,
    cached_tokens: int = 20,
    prompt_cache_hit_tokens: int | None = None,
    request_id: str = "req-abc123",
    model: str = "deepseek-v4-pro",
) -> Any:
    msg = SimpleNamespace(
        content=content,
        reasoning_content=reasoning_content,
        reasoning_details=reasoning_details,
        tool_calls=tool_calls,
    )
    usage_kwargs: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "prompt_tokens_details": SimpleNamespace(cached_tokens=cached_tokens),
    }
    if prompt_cache_hit_tokens is not None:
        usage_kwargs["prompt_cache_hit_tokens"] = prompt_cache_hit_tokens
    return SimpleNamespace(
        id=request_id,
        model=model,
        choices=[SimpleNamespace(message=msg)],
        usage=SimpleNamespace(**usage_kwargs),
    )


def _make_stream_chunks(
    *,
    reasoning_chunks: list[str] | None = None,
    content_chunks: list[str] | None = None,
    reasoning_detail_chunks: list[list[Any]] | None = None,
    tool_call_chunks: list[list[Any]] | None = None,
    prompt_tokens: int = 100,
    completion_tokens: int = 50,
    total_tokens: int = 150,
    cached_tokens: int = 20,
    prompt_cache_hit_tokens: int | None = None,
    request_id: str = "req-stream-1",
    model: str = "deepseek-v4-pro",
) -> list[Any]:
    chunks: list[Any] = []
    for text in reasoning_chunks or []:
        chunks.append(
            SimpleNamespace(
                id=request_id,
                model=model,
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            reasoning_content=text,
                            content=None,
                        )
                    )
                ],
                usage=None,
            )
        )
    for details in reasoning_detail_chunks or []:
        chunks.append(
            SimpleNamespace(
                id=request_id,
                model=model,
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            reasoning_content=None,
                            reasoning_details=details,
                            content=None,
                        )
                    )
                ],
                usage=None,
            )
        )
    for text in content_chunks or []:
        chunks.append(
            SimpleNamespace(
                id=request_id,
                model=model,
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            reasoning_content=None,
                            content=text,
                        )
                    )
                ],
                usage=None,
            )
        )
    for tc_batch in tool_call_chunks or []:
        chunks.append(
            SimpleNamespace(
                id=request_id,
                model=model,
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            reasoning_content=None,
                            content=None,
                            tool_calls=tc_batch,
                        )
                    )
                ],
                usage=None,
            )
        )
    usage_kwargs: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "prompt_tokens_details": SimpleNamespace(cached_tokens=cached_tokens),
    }
    if prompt_cache_hit_tokens is not None:
        usage_kwargs["prompt_cache_hit_tokens"] = prompt_cache_hit_tokens
    chunks.append(
        SimpleNamespace(
            id=request_id,
            model=model,
            choices=[],
            usage=SimpleNamespace(**usage_kwargs),
        )
    )
    return chunks


@dataclass
class FakeTransport:
    """In-memory fake OpenAI client factory capturing all connection & request args."""

    outcomes: list[Any] = field(default_factory=list)
    factory_calls: list[dict[str, Any]] = field(default_factory=list)
    request_calls: list[dict[str, Any]] = field(default_factory=list)

    def factory(self, **kwargs: Any) -> Any:
        self.factory_calls.append(dict(kwargs))
        transport = self

        class _Completions:
            def create(self, **create_kwargs: Any) -> Any:
                transport.request_calls.append(dict(create_kwargs))
                if not transport.outcomes:
                    if create_kwargs.get("stream"):
                        return iter(_make_stream_chunks(content_chunks=["ok"]))
                    return _make_response()
                outcome = transport.outcomes.pop(0)
                if isinstance(outcome, BaseException):
                    raise outcome
                if callable(outcome):
                    return outcome(create_kwargs)
                return outcome

        return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))


def test_public_seam_exports_llm_client_and_hides_private_cache() -> None:
    import inspect

    exported = set(provider_seam.__all__)
    assert {
        "ClientFactory",
        "AIUsage",
        "AIReply",
        "CancelledError",
        "LLMClient",
    }.issubset(exported)
    assert all(not name.startswith("_") for name in exported)
    assert "ReasoningCache" not in exported
    assert not hasattr(provider_seam, "ReasoningCache")
    assert not hasattr(LLMClient, "update_provider")
    assert "context_window" not in inspect.signature(LLMClient.chat).parameters
    assert "context_window" not in inspect.signature(LLMClient.stream_chat).parameters
    assert ClientFactory is not None

    client = LLMClient(_settings())
    assert not hasattr(client, "update_provider")
    assert isinstance(client.profile, ProviderProfile)
    assert client.profile.provider_id == "deepseek"


def test_chat_and_stream_chat_use_injected_factory_and_return_aireply() -> None:
    transport = FakeTransport(
        outcomes=[
            _make_response(content="answer", reasoning_content="thought", request_id="req-1"),
            iter(
                _make_stream_chunks(
                    reasoning_chunks=["th", "ought"],
                    content_chunks=["ans", "wer"],
                    request_id="req-2",
                )
            ),
        ]
    )
    settings = _settings(api_key="sk-secret-key", base_url="https://api.deepseek.com")
    client = LLMClient(settings, client_factory=transport.factory)

    reply = client.chat([{"role": "user", "content": "hi"}])
    assert isinstance(reply, AIReply)
    assert reply.content == "answer"
    assert reply.reasoning_content == "thought"
    assert reply.usage == AIUsage(
        prompt_tokens=100,
        cached_prompt_tokens=20,
        completion_tokens=50,
        total_tokens=150,
    )
    assert reply.usage.cache_hit_rate == pytest.approx(0.2)
    assert reply.usage.cache_miss_tokens == 80
    assert reply.request_id == "req-1"
    assert reply.latency_ms >= 0
    assert reply.raw["usage"]["cache_hit_rate_pct"] == 20.0

    reasoning_events: list[str] = []
    content_events: list[str] = []
    stream_reply = client.stream_chat(
        [{"role": "user", "content": "hi"}],
        on_reasoning_token=reasoning_events.append,
        on_content_token=content_events.append,
    )
    assert isinstance(stream_reply, AIReply)
    assert reasoning_events == ["th", "ought"]
    assert content_events == ["ans", "wer"]
    assert stream_reply.content == "answer"
    assert stream_reply.reasoning_content == "thought"
    assert stream_reply.usage == reply.usage
    assert stream_reply.request_id == "req-2"
    assert stream_reply.raw["usage"] == reply.raw["usage"]

    assert len(transport.factory_calls) == 2
    for call in transport.factory_calls:
        assert call == {
            "base_url": "https://api.deepseek.com",
            "api_key": "sk-secret-key",
            "max_retries": 0,
        }


def _assert_chat_stream_request_parity(
    settings: AIProviderSettings,
    messages: list[dict[str, Any]],
    *,
    thinking: bool | None = None,
    reasoning_effort: str | None = None,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Run both chat() and stream_chat() and verify identical non-stream request kwargs."""
    transport = FakeTransport()
    client = LLMClient(settings, client_factory=transport.factory)
    client.chat(
        messages,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
        timeout_s=timeout_s,
    )
    client.stream_chat(
        messages,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
        timeout_s=timeout_s,
    )
    assert len(transport.request_calls) == 2
    chat_kwargs, stream_kwargs = transport.request_calls

    assert "stream" not in chat_kwargs
    assert "stream_options" not in chat_kwargs
    assert stream_kwargs["stream"] is True
    assert stream_kwargs["stream_options"] == {"include_usage": True}

    stream_base = {
        k: v
        for k, v in stream_kwargs.items()
        if k not in ("stream", "stream_options")
    }
    assert chat_kwargs == stream_base

    for forbidden in ("top_p", "presence_penalty", "frequency_penalty"):
        assert forbidden not in chat_kwargs
    return chat_kwargs


def test_deepseek_native_thinking_on_and_off_parity() -> None:
    on_kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://api.deepseek.com",
            model="deepseek-v4-pro",
            thinking=True,
            reasoning_effort="max",
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert on_kwargs["max_tokens"] == 384_000
    assert on_kwargs["extra_body"] == {
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "max"},
    }
    assert on_kwargs["reasoning_effort"] == "max"
    assert "temperature" not in on_kwargs

    off_kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://api.deepseek.com",
            model="deepseek-v4-pro",
            thinking=False,
            reasoning_effort="high",
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert off_kwargs["max_tokens"] == 384_000
    assert off_kwargs["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "reasoning_effort" not in off_kwargs
    assert off_kwargs["temperature"] == 0


def test_sensenova_uses_enabled_disabled_and_model_caps_over_deepseek_name() -> None:
    on_kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://token.sensenova.cn/api/llm/v1",
            model="deepseek-v4-flash",
            thinking=True,
            reasoning_effort="high",
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert on_kwargs["max_tokens"] == 65_536
    assert on_kwargs["extra_body"] == {"thinking": {"type": "enabled"}}
    assert on_kwargs["reasoning_effort"] == "high"
    assert "temperature" not in on_kwargs

    off_kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://token.sensenova.cn/api/llm/v1",
            model="glm-5.2",
            thinking=False,
            reasoning_effort="high",
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert off_kwargs["max_tokens"] == 131_072
    assert off_kwargs["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "reasoning_effort" not in off_kwargs
    assert off_kwargs["temperature"] == 0


def test_bai_uses_deepseek_adaptive_clamps_max_and_caps_8192() -> None:
    medium_kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://api.b.ai/v1",
            model="deepseek-v4-flash",
            thinking=True,
            reasoning_effort="medium",
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert medium_kwargs["max_tokens"] == 8_192
    assert medium_kwargs["extra_body"] == {
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "medium"},
    }
    assert medium_kwargs["reasoning_effort"] == "medium"
    assert "temperature" not in medium_kwargs

    on_kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://api.b.ai/v1",
            model="deepseek-v4-flash",
            thinking=True,
            reasoning_effort="max",
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert on_kwargs["max_tokens"] == 8_192
    assert on_kwargs["extra_body"] == {
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
    }
    assert on_kwargs["reasoning_effort"] == "high"
    assert "temperature" not in on_kwargs

    off_kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://api.b.ai/v1",
            model="deepseek-v4-flash",
            thinking=False,
            reasoning_effort="high",
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert off_kwargs["max_tokens"] == 8_192
    assert off_kwargs["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "reasoning_effort" not in off_kwargs
    assert off_kwargs["temperature"] == 0


@pytest.mark.parametrize(
    "base_url",
    [
        "https://ark.cn-beijing.volces.com/api/v3",
        "https://ark.volcengine.com/api/v3",
    ],
)
@pytest.mark.parametrize("effort,expected", [("low", "low"), ("medium", "medium"), ("high", "high"), ("max", "high")])
def test_ark_thinking_enabled_clamps_max_and_omits_temperature(
    base_url: str,
    effort: str,
    expected: str,
) -> None:
    kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url=base_url,
            model="deepseek-v4-1-flash-261017",
            thinking=True,
            reasoning_effort=effort,
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert kwargs["max_tokens"] == 32_768
    assert kwargs["extra_body"] == {"thinking": {"type": "enabled"}}
    assert kwargs["reasoning_effort"] == expected
    assert "temperature" not in kwargs


@pytest.mark.parametrize("model", ["doubao-seed-2-1-lite-260915", "deepseek-v4-1-flash-261017", "kimi-k3-1-pro-261024"])
def test_ark_thinking_disabled_omits_temperature_in_chat_and_stream(model: str) -> None:
    kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://ark.cn-beijing.volces.com/api/v3",
            model=model,
            thinking=False,
            reasoning_effort="low",
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert kwargs["max_tokens"] == 32_768
    assert kwargs["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "reasoning_effort" not in kwargs
    assert "temperature" not in kwargs


def test_packy_claude_and_yunwu_claude_agree_across_profile_label_and_wire_payload() -> None:
    packy_settings = _settings(
        base_url="https://www.packyapi.com/v1",
        model="claude-sonnet-4-6",
        thinking=True,
        reasoning_effort="high",
    )
    packy_profile = resolve_provider_profile(packy_settings)
    assert packy_profile.thinking_protocol == "packy_anthropic"
    assert packy_profile.uses_claude_adaptive_thinking is False
    packy_toolbar = format_provider_status_label(packy_settings, style="toolbar")
    packy_panel = format_provider_status_label(packy_settings, style="panel")
    assert "adaptive=" not in packy_toolbar
    assert "adaptive=" not in packy_panel
    assert "budget≈high" in packy_toolbar
    assert "budget≈high" in packy_panel
    packy_wire = _assert_chat_stream_request_parity(
        packy_settings, [{"role": "user", "content": "hi"}]
    )
    assert packy_wire["extra_body"] == {
        "thinking": {"type": "enabled", "budget_tokens": 127_999},
    }
    assert "reasoning_effort" not in packy_wire

    yunwu_settings = _settings(
        base_url="https://yunwu.ai/v1",
        model="claude-opus-4-7",
        thinking=True,
        reasoning_effort="high",
    )
    yunwu_profile = resolve_provider_profile(yunwu_settings)
    assert yunwu_profile.thinking_protocol == "claude_adaptive"
    assert yunwu_profile.uses_claude_adaptive_thinking is True
    yunwu_toolbar = format_provider_status_label(yunwu_settings, style="toolbar")
    yunwu_panel = format_provider_status_label(yunwu_settings, style="panel")
    assert "adaptive=high" in yunwu_toolbar
    assert "adaptive=high" in yunwu_panel
    yunwu_wire = _assert_chat_stream_request_parity(
        yunwu_settings, [{"role": "user", "content": "hi"}]
    )
    assert yunwu_wire["extra_body"] == {
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
    }
    assert yunwu_wire["reasoning_effort"] == "high"


def test_generic_proxy_claude_models_use_profile_resolved_adaptive_and_budget_protocols() -> None:
    adaptive_kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://api.example-proxy.com/v1",
            model="claude-opus-4-6",
            thinking=True,
            reasoning_effort="high",
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert adaptive_kwargs["extra_body"] == {
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
    }
    assert adaptive_kwargs["reasoning_effort"] == "high"

    budget_kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://api.example-proxy.com/v1",
            model="claude-3-5-sonnet",
            thinking=True,
            reasoning_effort="low",
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert budget_kwargs["extra_body"] == {
        "thinking": {"type": "enabled", "budget_tokens": 383_999},
    }
    assert budget_kwargs["reasoning_effort"] == "low"


def test_packy_claude_uses_budget_tokens_and_caps_128k() -> None:
    on_kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://www.packyapi.com/v1",
            model="claude-sonnet-4-6",
            thinking=True,
            reasoning_effort="max",
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert on_kwargs["max_tokens"] == 128_000
    assert on_kwargs["extra_body"] == {
        "thinking": {"type": "enabled", "budget_tokens": 127_999},
    }
    assert "reasoning_effort" not in on_kwargs
    assert "temperature" not in on_kwargs

    off_kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://www.packyapi.com/v1",
            model="claude-sonnet-4-6",
            thinking=False,
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert off_kwargs["max_tokens"] == 128_000
    assert "extra_body" not in off_kwargs
    assert "reasoning_effort" not in off_kwargs
    assert off_kwargs["temperature"] == 0


def test_minimax_adaptive_and_disabled_with_reasoning_split() -> None:
    on_kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://api.minimax.io/v1",
            model="MiniMax-M2.5",
            thinking=True,
            reasoning_effort="high",
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert on_kwargs["max_tokens"] == 384_000
    assert on_kwargs["extra_body"] == {
        "thinking": {"type": "adaptive"},
        "reasoning_split": True,
    }
    assert "reasoning_effort" not in on_kwargs
    assert "temperature" not in on_kwargs

    off_kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://api.minimax.io/v1",
            model="MiniMax-M2.5",
            thinking=False,
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert off_kwargs["extra_body"] == {
        "thinking": {"type": "disabled"},
        "reasoning_split": True,
    }
    assert "reasoning_effort" not in off_kwargs
    assert off_kwargs["temperature"] == 0


def test_kkai_uses_budget_tokens_without_reasoning_effort() -> None:
    on_kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://api.kkone.vip/v1",
            model="claude-opus-4-6",
            thinking=True,
            reasoning_effort="high",
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert on_kwargs["max_tokens"] == 384_000
    assert on_kwargs["extra_body"] == {
        "thinking": {"type": "enabled", "budget_tokens": 383_999},
    }
    assert "reasoning_effort" not in on_kwargs
    assert "temperature" not in on_kwargs

    off_kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://api.kkone.vip/v1",
            model="claude-opus-4-6",
            thinking=False,
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert "extra_body" not in off_kwargs
    assert "reasoning_effort" not in off_kwargs
    assert off_kwargs["temperature"] == 0


def test_yunwu_adaptive_budget_and_thinking_off_wire_payloads() -> None:
    adaptive = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://yunwu.ai/v1",
            model="claude-opus-4-7",
            thinking=True,
            reasoning_effort="high",
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert adaptive["extra_body"] == {
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
    }
    assert adaptive["reasoning_effort"] == "high"
    assert "temperature" not in adaptive

    legacy_claude = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://yunwu.ai/v1",
            model="claude-3-5-sonnet",
            thinking=True,
            reasoning_effort="medium",
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert legacy_claude["extra_body"] == {
        "thinking": {"type": "enabled", "budget_tokens": 383_999},
    }
    assert legacy_claude["reasoning_effort"] == "medium"

    off_kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://yunwu.ai/v1",
            model="claude-opus-4-7",
            thinking=False,
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert "extra_body" not in off_kwargs
    assert "reasoning_effort" not in off_kwargs
    assert off_kwargs["temperature"] == 0


def test_mimo_thinking_kwargs_and_flash_vs_pro_caps() -> None:
    flash_on = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://api.xiaomimimo.com/v1",
            model="mimo-v2-flash",
            thinking=True,
            reasoning_effort="high",
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert flash_on["max_tokens"] == 65_536
    assert flash_on["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}
    assert flash_on["reasoning_effort"] == "high"
    assert "temperature" not in flash_on

    pro_off = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://api.xiaomimimo.com/v1",
            model="mimo-v2.5-pro",
            thinking=False,
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert pro_off["max_tokens"] == 131_072
    assert pro_off["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert "reasoning_effort" not in pro_off
    assert pro_off["temperature"] == 0


@pytest.mark.parametrize("blank_effort", ["", "   ", None])
def test_blank_reasoning_effort_defaults_to_medium_in_both_label_and_wire_payload(
    blank_effort: str | None,
) -> None:
    settings = AIProviderSettings.model_construct(
        base_url="https://api.deepseek.com",
        model="deepseek-v4-pro",
        api_key="sk-test-1234abcd",
        thinking=True,
        reasoning_effort=blank_effort,
    )
    assert "effort=medium" in format_provider_status_label(settings, style="toolbar")
    assert "effort=medium" in format_provider_status_label(settings, style="panel")

    kwargs = _assert_chat_stream_request_parity(
        settings, [{"role": "user", "content": "hi"}]
    )
    assert kwargs["reasoning_effort"] == "medium"
    assert kwargs["extra_body"] == {
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "medium"},
    }

    # Per-call blank override also normalizes to "medium"
    if blank_effort is not None:
        override_kwargs = _assert_chat_stream_request_parity(
            _settings(
                base_url="https://api.deepseek.com",
                model="deepseek-v4-pro",
                thinking=True,
                reasoning_effort="high",
            ),
            [{"role": "user", "content": "hi"}],
            thinking=True,
            reasoning_effort=blank_effort,
        )
        assert override_kwargs["reasoning_effort"] == "medium"


def test_generic_openai_compat_and_per_call_overrides_do_not_mutate_settings() -> None:
    settings = _settings(
        base_url="https://api.example-proxy.com/v1",
        model="some-model",
        thinking=True,
        reasoning_effort="medium",
    )
    on_kwargs = _assert_chat_stream_request_parity(
        settings,
        [{"role": "user", "content": "hi"}],
    )
    assert on_kwargs["max_tokens"] == 384_000
    assert "extra_body" not in on_kwargs
    assert on_kwargs["reasoning_effort"] == "medium"
    assert "temperature" not in on_kwargs

    override_off = _assert_chat_stream_request_parity(
        settings,
        [{"role": "user", "content": "hi"}],
        thinking=False,
        reasoning_effort="low",
        timeout_s=45.0,
    )
    assert "extra_body" not in override_off
    assert "reasoning_effort" not in override_off
    assert override_off["temperature"] == 0
    assert override_off["timeout"] == 45.0
    # Settings remain untouched
    assert settings.thinking is True
    assert settings.reasoning_effort == "medium"

    # Generic model with effort="none" treats thinking as disabled -> temperature=0
    effort_none = _assert_chat_stream_request_parity(
        settings,
        [{"role": "user", "content": "hi"}],
        thinking=True,
        reasoning_effort="none",
    )
    assert effort_none["reasoning_effort"] == "none"
    assert effort_none["temperature"] == 0


def test_packy_claude_hoists_system_messages_in_chat_and_stream() -> None:
    original = [
        {"role": "system", "content": "SYS-1"},
        {"role": "system", "content": "   "},
        {"role": "user", "content": "USR-1"},
        {"role": "system", "content": "SYS-2"},
    ]
    on_kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://www.packyapi.com/v1",
            model="claude-sonnet-4-6",
            thinking=True,
            reasoning_effort="high",
        ),
        original,
    )
    assert on_kwargs["messages"] == [{"role": "user", "content": "USR-1"}]
    assert on_kwargs["extra_body"] == {
        "thinking": {"type": "enabled", "budget_tokens": 127_999},
        "system": "SYS-1\n\nSYS-2",
    }
    assert "temperature" not in on_kwargs

    off_kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://www.packyapi.com/v1",
            model="claude-sonnet-4-6",
            thinking=False,
        ),
        original,
    )
    assert off_kwargs["messages"] == [{"role": "user", "content": "USR-1"}]
    assert off_kwargs["extra_body"] == {"system": "SYS-1\n\nSYS-2"}
    assert off_kwargs["temperature"] == 0
    # Caller's list was not mutated
    assert len(original) == 4


def test_packy_non_claude_does_not_hoist_system_messages() -> None:
    messages = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "USR"},
    ]
    kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://www.packyapi.com/v1",
            model="gpt-4o",
            thinking=False,
        ),
        messages,
    )
    assert kwargs["messages"] == messages
    assert "extra_body" not in kwargs
    assert kwargs["max_tokens"] == 384_000
    assert kwargs["temperature"] == 0


def test_minimax_reasoning_details_extracted_identically_in_chat_and_stream() -> None:
    transport = FakeTransport(
        outcomes=[
            _make_response(
                content="final answer",
                reasoning_content="",
                reasoning_details=[
                    {"text": "step 1 "},
                    SimpleNamespace(text="step 2"),
                    {"text": ""},
                ],
                model="MiniMax-M2.5",
            ),
            iter(
                _make_stream_chunks(
                    reasoning_detail_chunks=[
                        [{"text": "step 1 "}],
                        [SimpleNamespace(text="step 2")],
                    ],
                    content_chunks=["final ", "answer"],
                    model="MiniMax-M2.5",
                )
            ),
        ]
    )
    client = LLMClient(
        _settings(
            base_url="https://api.minimax.io/v1",
            model="MiniMax-M2.5",
            thinking=True,
        ),
        client_factory=transport.factory,
    )

    chat_reply = client.chat([{"role": "user", "content": "hi"}])
    assert chat_reply.reasoning_content == "step 1 step 2"
    assert chat_reply.content == "final answer"

    streamed_reasoning: list[str] = []
    streamed_content: list[str] = []
    stream_reply = client.stream_chat(
        [{"role": "user", "content": "hi"}],
        on_reasoning_token=streamed_reasoning.append,
        on_content_token=streamed_content.append,
    )
    assert streamed_reasoning == ["step 1 ", "step 2"]
    assert streamed_content == ["final ", "answer"]
    assert stream_reply.reasoning_content == "step 1 step 2"
    assert stream_reply.content == "final answer"


def test_kv_cache_usage_parsing_deepseek_and_openai_and_zero_prompt() -> None:
    empty_usage = AIUsage()
    assert empty_usage.cache_hit_rate == 0.0
    assert empty_usage.cache_miss_tokens == 0

    transport = FakeTransport(
        outcomes=[
            _make_response(
                prompt_tokens=200,
                completion_tokens=40,
                total_tokens=240,
                cached_tokens=0,
                prompt_cache_hit_tokens=150,
            ),
            iter(
                _make_stream_chunks(
                    content_chunks=["ok"],
                    prompt_tokens=200,
                    completion_tokens=40,
                    total_tokens=240,
                    cached_tokens=0,
                    prompt_cache_hit_tokens=150,
                )
            ),
        ]
    )
    client = LLMClient(_settings(), client_factory=transport.factory)

    chat_reply = client.chat([{"role": "user", "content": "hi"}])
    stream_reply = client.stream_chat([{"role": "user", "content": "hi"}])

    for reply in (chat_reply, stream_reply):
        assert reply.usage.prompt_tokens == 200
        assert reply.usage.cached_prompt_tokens == 150
        assert reply.usage.cache_miss_tokens == 50
        assert reply.usage.cache_hit_rate == pytest.approx(0.75)
        assert reply.raw["usage"] == {
            "prompt_tokens": 200,
            "cached_prompt_tokens": 150,
            "cache_miss_tokens": 50,
            "cache_hit_rate_pct": 75.0,
            "completion_tokens": 40,
            "total_tokens": 240,
        }


def test_kv_cache_logging_parity_and_no_plaintext_api_key_in_logs(caplog: Any) -> None:
    import logging

    test_logger = logging.getLogger("test.provider.client.logging")
    transport = FakeTransport(
        outcomes=[
            _make_response(prompt_tokens=100, cached_tokens=40),
            iter(_make_stream_chunks(content_chunks=["ok"], prompt_tokens=100, cached_tokens=40)),
        ]
    )
    secret = "sk-super-secret-9999"
    client = LLMClient(
        _settings(api_key=secret),
        logger_=test_logger,
        client_factory=transport.factory,
    )

    with caplog.at_level(logging.DEBUG, logger="test.provider.client.logging"):
        client.chat([{"role": "user", "content": "hi"}])
        client.stream_chat([{"role": "user", "content": "hi"}])

    messages = [record.getMessage() for record in caplog.records]
    for msg in messages:
        assert secret not in msg, f"Plaintext API key leaked in log: {msg}"

    kv_lines = [msg for msg in messages if msg.startswith("KV-cache:")]
    assert kv_lines == [
        "KV-cache: hit=40 miss=60 total_prompt=100 hit_rate=40.0%",
        "KV-cache: hit=40 miss=60 total_prompt=100 hit_rate=40.0%",
    ]


def _rate_limit_error() -> Exception:
    import httpx
    import openai

    request = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    response = httpx.Response(
        429, request=request, json={"error": {"message": "rate limited"}}
    )
    return openai.RateLimitError(
        "Error code: 429 - rate limited", response=response, body=None
    )


def test_chat_and_stream_429_send_one_request_and_raise_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time
    import openai

    slept: list[float] = []
    monkeypatch.setattr(time, "sleep", slept.append)

    transport = FakeTransport(outcomes=[_rate_limit_error(), _rate_limit_error()])
    client = LLMClient(_settings(), client_factory=transport.factory)

    with pytest.raises(openai.RateLimitError):
        client.chat([{"role": "user", "content": "hi"}])

    with pytest.raises(openai.RateLimitError):
        client.stream_chat([{"role": "user", "content": "hi"}])

    assert len(transport.request_calls) == 2
    assert slept == []
    assert all(call["max_retries"] == 0 for call in transport.factory_calls)


def test_stream_chat_server_error_503_is_not_resent() -> None:
    import httpx
    import openai

    request = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    error = openai.InternalServerError(
        "Error code: 503", response=httpx.Response(503, request=request), body=None
    )
    transport = FakeTransport(outcomes=[error])
    client = LLMClient(_settings(), client_factory=transport.factory)

    with pytest.raises(openai.InternalServerError):
        client.stream_chat([{"role": "user", "content": "hi"}])

    assert len(transport.request_calls) == 1


def test_stream_chat_resends_once_without_stream_options_on_400() -> None:
    import httpx
    import openai

    request = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    rejected = openai.BadRequestError(
        "stream_options is not supported",
        response=httpx.Response(400, request=request),
        body=None,
    )
    transport = FakeTransport(
        outcomes=[
            rejected,
            iter(_make_stream_chunks(content_chunks=["recovered"])),
        ]
    )
    client = LLMClient(_settings(thinking=False), client_factory=transport.factory)

    reply = client.stream_chat([{"role": "user", "content": "hi"}])
    assert reply.content == "recovered"
    assert len(transport.request_calls) == 2
    assert "stream_options" in transport.request_calls[0]
    assert "stream_options" not in transport.request_calls[1]
    assert transport.request_calls[0]["temperature"] == 0
    assert transport.request_calls[1]["temperature"] == 0


def test_cancel_token_before_call_raises_without_invoking_transport() -> None:
    from pa_agent.util.threading import CancelToken

    token = CancelToken()
    token.set()

    transport = FakeTransport()
    client = LLMClient(_settings(), client_factory=transport.factory)

    with pytest.raises(CancelledError):
        client.chat([{"role": "user", "content": "hi"}], cancel_token=token)

    with pytest.raises(CancelledError):
        client.stream_chat([{"role": "user", "content": "hi"}], cancel_token=token)

    assert transport.factory_calls == []
    assert transport.request_calls == []


def test_cancel_token_mid_stream_raises_cancelled_error() -> None:
    from pa_agent.util.threading import CancelToken

    token = CancelToken()
    received: list[str] = []

    def _on_content(chunk: str) -> None:
        received.append(chunk)
        token.set()

    transport = FakeTransport(
        outcomes=[
            iter(
                _make_stream_chunks(
                    content_chunks=["part-1", "part-2", "part-3"],
                )
            )
        ]
    )
    client = LLMClient(_settings(), client_factory=transport.factory)

    with pytest.raises(CancelledError):
        client.stream_chat(
            [{"role": "user", "content": "hi"}],
            on_content_token=_on_content,
            cancel_token=token,
        )

    assert received == ["part-1"]


@pytest.mark.parametrize("model", ["deepseek-flash", "DeepSeek-Flash", "glm-5-3-flash-260828"])
def test_configured_model_name_sent_verbatim_on_ark(model: str) -> None:
    kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://ark.cn-beijing.volces.com/api/v3",
            model=model,
            thinking=False,
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert kwargs["model"] == model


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
def test_legacy_openclaw_model_names_sent_verbatim_without_tool_choice(
    model: str,
) -> None:
    kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://api.example.com/v1",
            model=model,
            thinking=False,
        ),
        [{"role": "user", "content": "hi"}],
    )
    assert kwargs["model"] == model
    assert "tool_choice" not in (kwargs.get("extra_body") or {})


def test_mimo_patches_missing_reasoning_on_tool_calls_without_mutating_caller() -> None:
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                }
            ],
        },
    ]
    kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://api.xiaomimimo.com/v1",
            model="mimo-v2.5-pro",
            thinking=False,
        ),
        messages,
    )
    sent = kwargs["messages"]
    assert sent[1]["content"] == ""
    assert sent[1]["reasoning_content"] == ""
    # Caller's input list was not mutated
    assert messages[1]["content"] is None
    assert "reasoning_content" not in messages[1]


def test_mimo_reasoning_cache_replays_per_instance_and_never_leaks_across_clients() -> None:
    tool_call_dict = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "lookup", "arguments": "{}"},
    }
    tool_call_sdk = SimpleNamespace(
        id="call_1",
        type="function",
        function=SimpleNamespace(name="lookup", arguments="{}"),
    )
    turn1_messages = [{"role": "user", "content": "check chart"}]
    turn2_messages = [
        {"role": "user", "content": "check chart"},
        {"role": "assistant", "content": "", "tool_calls": [tool_call_dict]},
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ]

    mimo_settings = _settings(
        base_url="https://api.xiaomimimo.com/v1",
        model="mimo-v2-flash",
        thinking=True,
    )

    transport_a = FakeTransport(
        outcomes=[
            _make_response(
                content="",
                reasoning_content="client-a-thought",
                tool_calls=[tool_call_sdk],
                model="mimo-v2-flash",
            ),
            _make_response(content="done-a", reasoning_content=""),
        ]
    )
    transport_b = FakeTransport(
        outcomes=[_make_response(content="done-b", reasoning_content="")]
    )

    client_a = LLMClient(mimo_settings, client_factory=transport_a.factory)
    client_b = LLMClient(mimo_settings, client_factory=transport_b.factory)

    # Turn 1 on client_a populates client_a's private cache
    client_a.chat(turn1_messages)
    # Turn 2 on client_a replays cached reasoning_content
    client_a.chat(turn2_messages)
    assert transport_a.request_calls[1]["messages"][1]["reasoning_content"] == "client-a-thought"

    # Turn 2 on a separate client_b must NOT see client_a's cached reasoning
    client_b.chat(turn2_messages)
    assert transport_b.request_calls[0]["messages"][1]["reasoning_content"] == ""


def test_mimo_reasoning_cache_also_works_across_stream_chat_turns() -> None:
    tool_call_dict = {
        "id": "call_stream_1",
        "type": "function",
        "function": {"name": "lookup", "arguments": "{}"},
    }
    turn1_messages = [{"role": "user", "content": "stream check"}]
    turn2_messages = [
        {"role": "user", "content": "stream check"},
        {"role": "assistant", "content": "", "tool_calls": [tool_call_dict]},
    ]
    transport = FakeTransport(
        outcomes=[
            iter(
                _make_stream_chunks(
                    reasoning_chunks=["stream-", "thought"],
                    tool_call_chunks=[
                        [
                            SimpleNamespace(
                                index=0,
                                id="call_stream_1",
                                type="function",
                                function=SimpleNamespace(name="lookup", arguments="{}"),
                            )
                        ]
                    ],
                    model="mimo-v2-flash",
                )
            ),
            iter(_make_stream_chunks(content_chunks=["final"], model="mimo-v2-flash")),
        ]
    )
    client = LLMClient(
        _settings(
            base_url="https://api.xiaomimimo.com/v1",
            model="mimo-v2-flash",
            thinking=True,
        ),
        client_factory=transport.factory,
    )
    client.stream_chat(turn1_messages)
    client.stream_chat(turn2_messages)
    assert transport.request_calls[1]["messages"][1]["reasoning_content"] == "stream-thought"


def test_mimo_host_with_non_mimo_model_preserves_reasoning_consistently_and_non_mimo_leaves_tool_calls_alone() -> None:
    # MiMo host + non-"mimo" model name obeys ProviderProfile consistently in both
    # format_assistant_turn and outbound LLMClient chat/stream_chat requests.
    mimo_custom_model = _settings(
        base_url="https://api.xiaomimimo.com/v1",
        model="gpt-4",
        thinking=False,
    )
    profile = resolve_provider_profile(mimo_custom_model)
    assert profile.provider_id == "mimo"
    assert profile.preserve_assistant_reasoning is True

    assistant_turn = format_assistant_turn(mimo_custom_model, "ans", "keep-me")
    assert assistant_turn == {
        "role": "assistant",
        "content": "ans",
        "reasoning_content": "keep-me",
    }

    sent_kwargs = _assert_chat_stream_request_parity(
        mimo_custom_model,
        [
            {"role": "user", "content": "hi"},
            assistant_turn,
        ],
    )
    assert sent_kwargs["messages"][1]["reasoning_content"] == "keep-me"

    # Non-MiMo provider (e.g. DeepSeek) does not synthesize empty reasoning_content
    ds_kwargs = _assert_chat_stream_request_parity(
        _settings(
            base_url="https://api.deepseek.com",
            model="deepseek-v4-pro",
            thinking=False,
        ),
        [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "x", "arguments": "{}"}}],
            },
        ],
    )
    assert "reasoning_content" not in ds_kwargs["messages"][1]
