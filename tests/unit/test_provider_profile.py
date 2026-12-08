"""Seam-level behavioral tests for the Provider Profile public interface."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import get_args

import pytest

import pa_agent.ai.provider as provider_seam
from pa_agent.ai.provider import (
    ProviderId,
    ProviderProfile,
    StatusLabelStyle,
    ThinkingProtocol,
    format_assistant_turn,
    format_provider_status_label,
    resolve_provider_profile,
    supports_kv_prefix_chain,
)
from pa_agent.config.settings import AIProviderSettings


def _settings(
    *,
    base_url: str = "https://api.deepseek.com",
    model: str = "deepseek-v4-pro",
    thinking: bool = True,
    reasoning_effort: str = "low",
) -> AIProviderSettings:
    return AIProviderSettings(
        base_url=base_url,
        model=model,
        api_key="sk-test",
        thinking=thinking,
        reasoning_effort=reasoning_effort,
    )


def test_public_literal_identifier_sets_cover_all_closed_values() -> None:
    assert set(get_args(ProviderId)) == {
        "deepseek",
        "minimax",
        "kkai",
        "yunwu",
        "packyapi",
        "ark",
        "sensenova",
        "bai",
        "mimo",
        "openai_compat",
    }
    assert set(get_args(ThinkingProtocol)) == {
        "deepseek_native",
        "minimax_adaptive",
        "kkai_proxy",
        "packy_anthropic",
        "claude_adaptive",
        "claude_budget",
        "ark",
        "sensenova",
        "bai",
        "mimo",
        "openai_compat",
    }
    assert set(get_args(StatusLabelStyle)) == {"toolbar", "panel"}


def test_resolve_deepseek_native_profile_is_immutable() -> None:
    profile = resolve_provider_profile(
        _settings(base_url="https://api.deepseek.com", model="deepseek-v4-pro")
    )
    assert profile == ProviderProfile(
        provider_id="deepseek",
        display_name="DeepSeek",
        thinking_protocol="deepseek_native",
        max_output_tokens=384_000,
        supports_kv_prefix_chain=True,
        preserve_assistant_reasoning=False,
        uses_mimo_reasoning_cache=False,
        uses_anthropic_messages_api=False,
        force_zero_temperature_without_thinking=True,
        uses_claude_adaptive_thinking=False,
    )
    with pytest.raises(FrozenInstanceError):
        profile.max_output_tokens = 1024  # type: ignore[misc]


def test_resolve_generic_openai_compat_and_none_settings() -> None:
    generic = resolve_provider_profile(
        _settings(base_url="https://proxy.example.com/v1", model="gpt-4o")
    )
    assert generic.provider_id == "openai_compat"
    assert generic.display_name == "OpenAI"
    assert generic.thinking_protocol == "openai_compat"
    assert generic.max_output_tokens == 384_000
    assert generic.supports_kv_prefix_chain is False
    assert generic.preserve_assistant_reasoning is False
    assert generic.uses_mimo_reasoning_cache is False
    assert generic.uses_anthropic_messages_api is False
    assert generic.force_zero_temperature_without_thinking is True
    assert generic.uses_claude_adaptive_thinking is False

    absent = resolve_provider_profile(None)
    assert absent.provider_id == "openai_compat"
    assert absent.supports_kv_prefix_chain is True
    assert absent.preserve_assistant_reasoning is False


def test_resolve_sensenova_profile_precedes_model_and_caps_glm_vs_default() -> None:
    ds_on_sensenova = resolve_provider_profile(
        _settings(
            base_url="https://token.sensenova.cn/api/llm/v1",
            model="deepseek-v4-flash",
        )
    )
    assert ds_on_sensenova == ProviderProfile(
        provider_id="sensenova",
        display_name="SenseNova",
        thinking_protocol="sensenova",
        max_output_tokens=65_536,
        supports_kv_prefix_chain=True,
        preserve_assistant_reasoning=False,
        uses_mimo_reasoning_cache=False,
        uses_anthropic_messages_api=False,
        force_zero_temperature_without_thinking=True,
        uses_claude_adaptive_thinking=False,
    )

    glm_on_sensenova = resolve_provider_profile(
        _settings(
            base_url="https://token.sensenova.cn/api/llm/v1",
            model="GLM-5.2",
        )
    )
    assert glm_on_sensenova.provider_id == "sensenova"
    assert glm_on_sensenova.max_output_tokens == 131_072
    assert glm_on_sensenova.supports_kv_prefix_chain is False


def test_resolve_bai_profile_precedes_deepseek_and_mimo_models() -> None:
    bai = resolve_provider_profile(
        _settings(base_url="https://api.b.ai/v1", model="deepseek-v4-flash")
    )
    assert bai == ProviderProfile(
        provider_id="bai",
        display_name="B.AI",
        thinking_protocol="bai",
        max_output_tokens=8_192,
        supports_kv_prefix_chain=True,
        preserve_assistant_reasoning=True,
        uses_mimo_reasoning_cache=False,
        uses_anthropic_messages_api=False,
        force_zero_temperature_without_thinking=True,
        uses_claude_adaptive_thinking=False,
    )

    bai_mimo_model = resolve_provider_profile(
        _settings(base_url="https://api.b.ai/v1", model="mimo-v2-flash")
    )
    assert bai_mimo_model.provider_id == "bai"
    assert bai_mimo_model.max_output_tokens == 8_192
    assert bai_mimo_model.uses_mimo_reasoning_cache is False

    # Similar TLD ending in b.ai (e.g. hub.ai) must not false-match B.AI.
    not_bai = resolve_provider_profile(
        _settings(base_url="https://api.hub.ai/v1", model="gpt-4o")
    )
    assert not_bai.provider_id == "openai_compat"


@pytest.mark.parametrize(
    "base_url",
    [
        "https://ark.cn-beijing.volces.com/api/v3",
        "https://ark.volcengine.com/api/v3",
    ],
)
def test_resolve_ark_profile_precedes_model_and_disables_forced_zero_temp(
    base_url: str,
) -> None:
    ark = resolve_provider_profile(
        _settings(base_url=base_url, model="deepseek-v4-1-flash-261017")
    )
    assert ark == ProviderProfile(
        provider_id="ark",
        display_name="Ark",
        thinking_protocol="ark",
        max_output_tokens=32_768,
        supports_kv_prefix_chain=True,
        preserve_assistant_reasoning=False,
        uses_mimo_reasoning_cache=False,
        uses_anthropic_messages_api=False,
        force_zero_temperature_without_thinking=False,
        uses_claude_adaptive_thinking=False,
    )

    doubao = resolve_provider_profile(
        _settings(base_url=base_url, model="doubao-seed-2-1-lite-260915")
    )
    assert doubao.provider_id == "ark"
    assert doubao.supports_kv_prefix_chain is False
    assert doubao.force_zero_temperature_without_thinking is False


def test_resolve_packyapi_profile_for_claude_and_non_claude_models() -> None:
    claude_46 = resolve_provider_profile(
        _settings(base_url="https://www.packyapi.com/v1", model="claude-sonnet-4-6")
    )
    assert claude_46 == ProviderProfile(
        provider_id="packyapi",
        display_name="PackyAPI",
        thinking_protocol="packy_anthropic",
        max_output_tokens=128_000,
        supports_kv_prefix_chain=False,
        preserve_assistant_reasoning=False,
        uses_mimo_reasoning_cache=False,
        uses_anthropic_messages_api=True,
        force_zero_temperature_without_thinking=True,
        uses_claude_adaptive_thinking=False,
    )

    claude_35 = resolve_provider_profile(
        _settings(base_url="https://www.packyapi.com/v1", model="claude-3-5-sonnet")
    )
    assert claude_35.provider_id == "packyapi"
    assert claude_35.thinking_protocol == "packy_anthropic"
    assert claude_35.max_output_tokens == 128_000
    assert claude_35.uses_anthropic_messages_api is True
    assert claude_35.uses_claude_adaptive_thinking is False

    non_claude = resolve_provider_profile(
        _settings(base_url="https://www.packyapi.com/v1", model="gpt-4o")
    )
    assert non_claude.provider_id == "packyapi"
    assert non_claude.thinking_protocol == "openai_compat"
    assert non_claude.max_output_tokens == 384_000
    assert non_claude.uses_anthropic_messages_api is False
    assert non_claude.uses_claude_adaptive_thinking is False


@pytest.mark.parametrize(
    "base_url",
    ["https://api.minimax.io/v1", "https://api.minimax.com/v1"],
)
def test_resolve_minimax_profile(base_url: str) -> None:
    profile = resolve_provider_profile(
        _settings(base_url=base_url, model="MiniMax-M2.5")
    )
    assert profile == ProviderProfile(
        provider_id="minimax",
        display_name="MiniMax",
        thinking_protocol="minimax_adaptive",
        max_output_tokens=384_000,
        supports_kv_prefix_chain=False,
        preserve_assistant_reasoning=False,
        uses_mimo_reasoning_cache=False,
        uses_anthropic_messages_api=False,
        force_zero_temperature_without_thinking=True,
        uses_claude_adaptive_thinking=False,
    )


def test_resolve_kkai_profile() -> None:
    profile = resolve_provider_profile(
        _settings(base_url="https://api.kkone.vip/v1", model="claude-opus-4-6")
    )
    assert profile == ProviderProfile(
        provider_id="kkai",
        display_name="KKAI",
        thinking_protocol="kkai_proxy",
        max_output_tokens=384_000,
        supports_kv_prefix_chain=False,
        preserve_assistant_reasoning=False,
        uses_mimo_reasoning_cache=False,
        uses_anthropic_messages_api=False,
        force_zero_temperature_without_thinking=True,
        uses_claude_adaptive_thinking=False,
    )


@pytest.mark.parametrize(
    ("model", "expected_protocol", "adaptive"),
    [
        ("claude-opus-4-7", "claude_adaptive", True),
        ("claude-opus-4-6", "claude_adaptive", True),
        ("claude-sonnet-4-6", "claude_adaptive", True),
        ("claude-3-5-sonnet", "claude_budget", False),
        ("gpt-4o", "openai_compat", False),
    ],
)
def test_resolve_yunwu_profile_and_claude_adaptive_detection(
    model: str, expected_protocol: str, adaptive: bool
) -> None:
    profile = resolve_provider_profile(
        _settings(base_url="https://yunwu.ai/v1", model=model)
    )
    assert profile == ProviderProfile(
        provider_id="yunwu",
        display_name="云雾",
        thinking_protocol=expected_protocol,  # type: ignore[arg-type]
        max_output_tokens=384_000,
        supports_kv_prefix_chain=False,
        preserve_assistant_reasoning=False,
        uses_mimo_reasoning_cache=False,
        uses_anthropic_messages_api=False,
        force_zero_temperature_without_thinking=True,
        uses_claude_adaptive_thinking=adaptive,
    )


@pytest.mark.parametrize(
    ("base_url", "model", "expected_cap"),
    [
        ("https://api.xiaomimimo.com/v1", "mimo-v2-flash", 65_536),
        ("https://token-plan-cn.xiaomimimo.com/v1", "mimo-v2.5-pro", 131_072),
        ("https://mimo.xiaomi.com/v1", "gpt-4", 131_072),
        ("https://custom.proxy.example/v1", "mimo-v2-flash", 65_536),
        ("https://custom.proxy.example/v1", "mimo-v2.5", 131_072),
    ],
)
def test_resolve_mimo_profile_by_url_or_model_fallback(
    base_url: str, model: str, expected_cap: int
) -> None:
    profile = resolve_provider_profile(_settings(base_url=base_url, model=model))
    assert profile == ProviderProfile(
        provider_id="mimo",
        display_name="MiMo",
        thinking_protocol="mimo",
        max_output_tokens=expected_cap,
        supports_kv_prefix_chain=False,
        preserve_assistant_reasoning=True,
        uses_mimo_reasoning_cache=True,
        uses_anthropic_messages_api=False,
        force_zero_temperature_without_thinking=True,
        uses_claude_adaptive_thinking=False,
    )


def test_deepseek_url_precedes_mimo_model_and_generic_proxy_recognizes_deepseek_model() -> None:
    ds_url = resolve_provider_profile(
        _settings(base_url="https://api.deepseek.com", model="mimo-v2-flash")
    )
    assert ds_url.provider_id == "deepseek"
    assert ds_url.uses_mimo_reasoning_cache is False

    ds_model_on_generic = resolve_provider_profile(
        _settings(base_url="https://custom.proxy.example/v1", model="deepseek-reasoner")
    )
    assert ds_model_on_generic.provider_id == "deepseek"
    assert ds_model_on_generic.supports_kv_prefix_chain is True

    adaptive_on_generic = resolve_provider_profile(
        _settings(base_url="https://custom.proxy.example/v1", model="claude-opus-4-7")
    )
    assert adaptive_on_generic.provider_id == "openai_compat"
    assert adaptive_on_generic.thinking_protocol == "claude_adaptive"
    assert adaptive_on_generic.uses_claude_adaptive_thinking is True

    budget_claude_on_generic = resolve_provider_profile(
        _settings(base_url="https://custom.proxy.example/v1", model="claude-3-5-sonnet")
    )
    assert budget_claude_on_generic.provider_id == "openai_compat"
    assert budget_claude_on_generic.thinking_protocol == "claude_budget"
    assert budget_claude_on_generic.uses_claude_adaptive_thinking is False


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        (None, True),
        (_settings(base_url="https://api.deepseek.com", model="deepseek-reasoner"), True),
        (_settings(base_url="https://api.b.ai/v1", model="deepseek-v4-flash"), True),
        (_settings(base_url="https://api.b.ai/v1", model="custom-model"), True),
        (_settings(base_url="https://token.sensenova.cn/api/llm/v1", model="deepseek-v4-flash"), True),
        (_settings(base_url="https://gateway.example.com/v1", model="deepseek-v4-pro"), True),
        (_settings(base_url="https://gateway.example.com/v1", model="gpt-4o"), False),
        (_settings(base_url="https://api.xiaomimimo.com/v1", model="mimo-v2-flash"), False),
        (_settings(base_url="https://api.minimax.io/v1", model="MiniMax-M2.5"), False),
        (_settings(base_url="https://yunwu.ai/v1", model="claude-opus-4-7"), False),
        (_settings(base_url="https://ark.cn-beijing.volces.com/api/v3", model="doubao-seed-2-1-lite"), False),
    ],
)
def test_supports_kv_prefix_chain_matches_provider_profile(
    settings: AIProviderSettings | None, expected: bool
) -> None:
    assert supports_kv_prefix_chain(settings) is expected
    assert supports_kv_prefix_chain(settings) is resolve_provider_profile(settings).supports_kv_prefix_chain


def test_format_assistant_turn_preserves_reasoning_for_mimo_and_bai() -> None:
    mimo = _settings(base_url="https://api.xiaomimimo.com/v1", model="mimo-v2-flash")
    bai = _settings(base_url="https://api.b.ai/v1", model="deepseek-v4-flash")

    assert format_assistant_turn(mimo, "answer", "  step 1  ") == {
        "role": "assistant",
        "content": "answer",
        "reasoning_content": "step 1",
    }
    assert format_assistant_turn(bai, "answer", "  step 1  ") == {
        "role": "assistant",
        "content": "answer",
        "reasoning_content": "step 1",
    }

    # Whitespace/empty reasoning without tool_calls omits reasoning_content.
    assert format_assistant_turn(mimo, "answer", "   ") == {
        "role": "assistant",
        "content": "answer",
    }
    assert format_assistant_turn(bai, "answer", None) == {
        "role": "assistant",
        "content": "answer",
    }


def test_format_assistant_turn_applies_mimo_tool_calls_empty_reasoning_safeguard() -> None:
    tool_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "lookup", "arguments": "{}"},
        }
    ]
    mimo = _settings(base_url="https://api.xiaomimimo.com/v1", model="mimo-v2.5-pro")
    bai = _settings(base_url="https://api.b.ai/v1", model="deepseek-v4-flash")

    assert format_assistant_turn(mimo, "", None, tool_calls=tool_calls) == {
        "role": "assistant",
        "content": "",
        "tool_calls": tool_calls,
        "reasoning_content": "",
    }
    assert format_assistant_turn(mimo, "", "thought", tool_calls=tool_calls) == {
        "role": "assistant",
        "content": "",
        "tool_calls": tool_calls,
        "reasoning_content": "thought",
    }

    # B.AI preserves non-empty reasoning with tool_calls, but does not synthesize empty string.
    assert format_assistant_turn(bai, "", "thought", tool_calls=tool_calls) == {
        "role": "assistant",
        "content": "",
        "tool_calls": tool_calls,
        "reasoning_content": "thought",
    }
    assert format_assistant_turn(bai, "", None, tool_calls=tool_calls) == {
        "role": "assistant",
        "content": "",
        "tool_calls": tool_calls,
    }


@pytest.mark.parametrize(
    "settings",
    [
        None,
        _settings(base_url="https://api.deepseek.com", model="deepseek-v4-pro"),
        _settings(base_url="https://ark.cn-beijing.volces.com/api/v3", model="doubao-seed-2-1-lite"),
        _settings(base_url="https://token.sensenova.cn/api/llm/v1", model="glm-5.2"),
        _settings(base_url="https://api.minimax.io/v1", model="MiniMax-M2.5"),
        _settings(base_url="https://api.kkone.vip/v1", model="claude-opus-4-6"),
        _settings(base_url="https://yunwu.ai/v1", model="claude-opus-4-7"),
        _settings(base_url="https://www.packyapi.com/v1", model="claude-sonnet-4-6"),
        _settings(base_url="https://proxy.example.com/v1", model="gpt-4o"),
    ],
)
def test_format_assistant_turn_omits_reasoning_for_non_replay_providers(
    settings: AIProviderSettings | None,
) -> None:
    tool_calls = [{"id": "call_1", "type": "function", "function": {"name": "x", "arguments": "{}"}}]

    assert format_assistant_turn(settings, "answer", "secret thought") == {
        "role": "assistant",
        "content": "answer",
    }
    assert format_assistant_turn(settings, "answer", "secret thought", tool_calls=tool_calls) == {
        "role": "assistant",
        "content": "answer",
        "tool_calls": tool_calls,
    }


def test_format_provider_status_label_returns_empty_when_settings_missing() -> None:
    assert format_provider_status_label(None) == ""
    assert format_provider_status_label(None, style="toolbar") == ""
    assert format_provider_status_label(None, style="panel") == ""


@pytest.mark.parametrize(
    ("settings", "expected_toolbar", "expected_panel"),
    [
        (
            _settings(
                base_url="https://api.deepseek.com",
                model="deepseek-v4-pro",
                thinking=True,
                reasoning_effort="high",
            ),
            "DeepSeek 思考: 开 · effort=high · deepseek-v4-pro",
            "DeepSeek: 思考=开 · effort=high · deepseek-v4-pro",
        ),
        (
            _settings(
                base_url="https://api.deepseek.com",
                model="deepseek-v4-pro",
                thinking=False,
                reasoning_effort="high",
            ),
            "DeepSeek 思考: 关 · effort=— · deepseek-v4-pro",
            "DeepSeek: 思考=关 · effort=— · deepseek-v4-pro",
        ),
        (
            _settings(
                base_url="https://api.minimax.io/v1",
                model="MiniMax-M2.5",
                thinking=True,
                reasoning_effort="high",
            ),
            "MiniMax 思考: 开 (adaptive) · MiniMax-M2.5",
            "MiniMax: 思考=开 (adaptive) · MiniMax-M2.5",
        ),
        (
            _settings(
                base_url="https://api.minimax.com/v1",
                model="MiniMax-M2.5",
                thinking=False,
                reasoning_effort="low",
            ),
            "MiniMax 思考: 关 (disabled) · MiniMax-M2.5",
            "MiniMax: 思考=关 (disabled) · MiniMax-M2.5",
        ),
        (
            _settings(
                base_url="https://api.kkone.vip/v1",
                model="claude-opus-4-6",
                thinking=True,
                reasoning_effort="medium",
            ),
            "KKAI 思考: 开 · budget≈medium · claude-opus-4-6",
            "KKAI: 思考=开 · budget≈medium · claude-opus-4-6 (部分线路不回传 reasoning_content)",
        ),
        (
            _settings(
                base_url="https://api.kkone.vip/v1",
                model="claude-opus-4-6",
                thinking=False,
                reasoning_effort="medium",
            ),
            "KKAI 思考: 关 · budget≈— · claude-opus-4-6",
            "KKAI: 思考=关 · budget≈— · claude-opus-4-6 (部分线路不回传 reasoning_content)",
        ),
        (
            _settings(
                base_url="https://yunwu.ai/v1",
                model="claude-opus-4-7",
                thinking=True,
                reasoning_effort="high",
            ),
            "云雾 思考: 开 · adaptive=high · claude-opus-4-7",
            "云雾: 思考=开 · adaptive=high · claude-opus-4-7",
        ),
        (
            _settings(
                base_url="https://yunwu.ai/v1",
                model="claude-3-5-sonnet",
                thinking=True,
                reasoning_effort="low",
            ),
            "云雾 思考: 开 · effort=low · claude-3-5-sonnet",
            "云雾: 思考=开 · effort=low · claude-3-5-sonnet",
        ),
        (
            _settings(
                base_url="https://www.packyapi.com/v1",
                model="claude-sonnet-4-6",
                thinking=True,
                reasoning_effort="max",
            ),
            "PackyAPI 思考: 开 · budget≈max · claude-sonnet-4-6",
            "PackyAPI: 思考=开 · budget≈max · claude-sonnet-4-6",
        ),
        (
            _settings(
                base_url="https://www.packyapi.com/v1",
                model="claude-3-5-sonnet",
                thinking=False,
                reasoning_effort="high",
            ),
            "PackyAPI 思考: 关 · budget≈— · claude-3-5-sonnet",
            "PackyAPI: 思考=关 · budget≈— · claude-3-5-sonnet",
        ),
        (
            _settings(
                base_url="https://www.packyapi.com/v1",
                model="gpt-4o",
                thinking=True,
                reasoning_effort="medium",
            ),
            "PackyAPI 思考: 开 · effort=medium · gpt-4o",
            "PackyAPI: 思考=开 · effort=medium · gpt-4o",
        ),
        (
            _settings(
                base_url="https://ark.cn-beijing.volces.com/api/v3",
                model="doubao-seed-2-1-lite",
                thinking=True,
                reasoning_effort="medium",
            ),
            "Ark 思考: 开 · effort=medium · doubao-seed-2-1-lite",
            "Ark: 思考=开 · effort=medium · doubao-seed-2-1-lite",
        ),
        (
            _settings(
                base_url="https://token.sensenova.cn/api/llm/v1",
                model="glm-5.2",
                thinking=True,
                reasoning_effort="low",
            ),
            "SenseNova 思考: 开 · effort=low · glm-5.2",
            "SenseNova: 思考=开 · effort=low · glm-5.2",
        ),
        (
            _settings(
                base_url="https://api.b.ai/v1",
                model="deepseek-v4-flash",
                thinking=True,
                reasoning_effort="high",
            ),
            "B.AI 思考: 开 · effort=high · deepseek-v4-flash",
            "B.AI: 思考=开 · effort=high · deepseek-v4-flash",
        ),
        (
            _settings(
                base_url="https://api.xiaomimimo.com/v1",
                model="mimo-v2-flash",
                thinking=True,
                reasoning_effort="low",
            ),
            "MiMo 思考: 开 · effort=low · mimo-v2-flash",
            "MiMo: 思考=开 · effort=low · mimo-v2-flash",
        ),
        (
            _settings(
                base_url="https://proxy.example.com/v1",
                model="gpt-4o",
                thinking=False,
                reasoning_effort="low",
            ),
            "OpenAI 思考: 关 · effort=— · gpt-4o",
            "OpenAI: 思考=关 · effort=— · gpt-4o",
        ),
    ],
)
def test_format_provider_status_label_covers_all_providers_and_styles(
    settings: AIProviderSettings,
    expected_toolbar: str,
    expected_panel: str,
) -> None:
    assert format_provider_status_label(settings) == expected_toolbar
    assert format_provider_status_label(settings, style="toolbar") == expected_toolbar
    assert format_provider_status_label(settings, style="panel") == expected_panel


def test_format_provider_status_label_defaults_blank_reasoning_effort_to_medium() -> None:
    for blank in ("", "   ", None):
        settings = AIProviderSettings.model_construct(
            base_url="https://api.deepseek.com",
            model="deepseek-v4-pro",
            api_key="sk-test",
            thinking=True,
            reasoning_effort=blank,
        )
        assert format_provider_status_label(settings, style="toolbar") == (
            "DeepSeek 思考: 开 · effort=medium · deepseek-v4-pro"
        )
        assert format_provider_status_label(settings, style="panel") == (
            "DeepSeek: 思考=开 · effort=medium · deepseek-v4-pro"
        )


def test_format_provider_status_label_rejects_unknown_style() -> None:
    with pytest.raises(ValueError, match="Unsupported status label style"):
        format_provider_status_label(_settings(), style="banner")  # type: ignore[arg-type]


def test_provider_package_all_exports_only_public_seam_symbols() -> None:
    exported = set(provider_seam.__all__)
    assert {
        "ProviderId",
        "ThinkingProtocol",
        "StatusLabelStyle",
        "ProviderProfile",
        "resolve_provider_profile",
        "supports_kv_prefix_chain",
        "format_assistant_turn",
        "format_provider_status_label",
    }.issubset(exported)
    assert all(not name.startswith("_") for name in exported)





