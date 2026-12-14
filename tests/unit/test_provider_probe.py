"""Unit tests for Provider Preset catalog and minimal AI connectivity probe."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from pa_agent.ai.provider import (
    ProviderPreset,
    ProviderProbeResult,
    list_provider_presets,
    probe_provider_connection,
    resolve_provider_profile,
)
from pa_agent.config.settings import AIProviderSettings
from pa_agent.util.mask_secret import mask_secret


def _fake_chat_factory(reply_text: str = "OK", *, exc: Exception | None = None):
    captured: list[dict[str, Any]] = []

    class _Completions:
        def create(self, **kwargs: Any) -> Any:
            captured.append(kwargs)
            if exc is not None:
                raise exc
            msg = SimpleNamespace(content=reply_text, reasoning_content=None, tool_calls=None)
            usage = SimpleNamespace(prompt_tokens=8, completion_tokens=2, total_tokens=10)
            return SimpleNamespace(
                id="probe-req-1",
                model=kwargs.get("model", ""),
                choices=[SimpleNamespace(message=msg)],
                usage=usage,
            )

    class _FakeOpenAI:
        def __init__(self, **_kwargs: Any) -> None:
            self.chat = SimpleNamespace(completions=_Completions())

    return _FakeOpenAI, captured


def test_provider_presets_resolve_to_matching_provider_profiles() -> None:
    presets = list_provider_presets()
    assert presets
    ids = [p.id for p in presets]
    assert "deepseek" in ids
    assert "mimo" in ids
    assert "packyapi" in ids
    assert "openai_compat" in ids

    for preset in presets:
        assert isinstance(preset, ProviderPreset)
        if preset.id == "openai_compat":
            continue
        profile = resolve_provider_profile(
            AIProviderSettings(
                base_url=preset.base_url,
                model=preset.default_model,
            )
        )
        assert profile.provider_id == preset.id


def test_probe_rejects_invalid_base_url_or_missing_api_key_without_network_call() -> None:
    factory, captured = _fake_chat_factory("OK")

    bad_url_res = probe_provider_connection(
        AIProviderSettings(model="deepseek-flash", base_url="not-a-url", api_key="sk-secret-1234"),
        client_factory=factory,
    )
    assert isinstance(bad_url_res, ProviderProbeResult)
    assert bad_url_res.ok is False
    assert bad_url_res.error_type == "invalid_config"
    assert not captured

    no_key_res = probe_provider_connection(
        AIProviderSettings(model="deepseek-flash", base_url="https://api.deepseek.com", api_key=""),
        client_factory=factory,
    )
    assert no_key_res.ok is False
    assert no_key_res.error_type == "missing_api_key"
    assert not captured


def test_probe_provider_connection_succeeds_with_minimal_non_thinking_call() -> None:
    factory, captured = _fake_chat_factory("OK")
    cfg = AIProviderSettings(
        model="deepseek-flash",
        base_url="https://api.deepseek.com",
        api_key="sk-live-secret-9876",
        thinking=True,
        reasoning_effort="high",
    )

    result = probe_provider_connection(cfg, timeout_s=15.0, client_factory=factory)
    assert result.ok is True
    assert result.provider_id == "deepseek"
    assert result.display_name == "DeepSeek"
    assert result.model == "deepseek-flash"
    assert result.reply_preview == "OK"
    assert result.error_type is None
    assert result.latency_ms >= 0
    assert len(captured) == 1
    assert captured[0]["messages"] == [{"role": "user", "content": "Reply with OK"}]


def test_probe_provider_connection_classifies_error_and_masks_api_key() -> None:
    secret_key = "sk-very-secret-probe-4321"

    class _AuthFailure(Exception):
        status_code = 401

    factory, _captured = _fake_chat_factory(
        exc=_AuthFailure(f"Invalid API key provided: {secret_key}")
    )
    cfg = AIProviderSettings(
        model="deepseek-flash",
        base_url="https://api.deepseek.com",
        api_key=secret_key,
    )

    result = probe_provider_connection(cfg, client_factory=factory)
    assert result.ok is False
    assert result.error_type == "auth_error"
    assert result.status_code == 401
    assert secret_key not in result.message
    assert mask_secret(secret_key) in result.message


def test_probe_provider_connection_flags_quota_exhausted_reply_body() -> None:
    factory, _captured = _fake_chat_factory("错误码: 402 积分不足")
    cfg = AIProviderSettings(
        model="deepseek-flash",
        base_url="https://api.deepseek.com",
        api_key="sk-quota-key-9999",
    )

    result = probe_provider_connection(cfg, client_factory=factory)
    assert result.ok is False
    assert result.error_type == "quota_exhausted"
    assert result.status_code == 402
