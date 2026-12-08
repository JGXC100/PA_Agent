"""Tests for AppContext.bootstrap() — no local AI tool syncing, always LLMClient."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from pa_agent.ai.provider import LLMClient
from pa_agent.app_context import AppContext

_FORBIDDEN_MODULES = (
    "pa_agent.ai.qclaw_connector",
    "pa_agent.ai.qclaw_relay",
    "pa_agent.ai.qclaw_relay_manager",
    "pa_agent.ai.workbuddy_connector",
    "pa_agent.ai.trae_connector",
    "pa_agent.ai.trae_client",
    "pa_agent.ai.qoder_connector",
    "pa_agent.ai.qoder_client",
    "pa_agent.ai.client_factory",
)


@pytest.mark.parametrize(
    "model",
    [
        "deepseek-reasoner",
        "openclaw",
        "openclaw_wb",
        "openclaw_twc",
        "openclaw_twc/glm-5.1",
        "openclaw_qc",
        "openclaw_qc/qmodel_38max",
    ],
)
def test_bootstrap_creates_llm_client_and_never_touches_local_tools_or_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
) -> None:
    """AppContext.bootstrap() must always construct LLMClient verbatim without
    reading local AI tool files or modifying settings.json."""
    settings_path = tmp_path / "settings.json"
    initial_payload = {
        "provider": {
            "model": model,
            "base_url": "https://api.example.com/v1",
            "api_key": "sk-user-configured",
            "thinking": True,
            "reasoning_effort": "medium",
            "context_window": 128000,
        }
    }
    raw_before = json.dumps(initial_payload, ensure_ascii=False, indent=2)
    settings_path.write_text(raw_before, encoding="utf-8")

    # Place fake local tool config files in a fake HOME to prove they are never read.
    fake_home = tmp_path / "home"
    (fake_home / ".qclaw").mkdir(parents=True)
    (fake_home / ".qclaw" / "openclaw.json").write_text(
        json.dumps({"gateway": {"port": 58579, "auth": {"token": "qclaw-tok"}}}),
        encoding="utf-8",
    )
    (fake_home / ".workbuddy").mkdir(parents=True)
    (fake_home / ".workbuddy" / ".wb_token").write_text("wb-tok", encoding="utf-8")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    # Ensure none of the local connector modules are imported during bootstrap.
    for mod in _FORBIDDEN_MODULES:
        monkeypatch.delitem(sys.modules, mod, raising=False)

    mock_ds = MagicMock()
    with (
        patch("pa_agent.config.paths.SETTINGS_JSON_PATH", settings_path),
        patch("pa_agent.data.factory.create_data_source", return_value=mock_ds),
        patch("pa_agent.util.logging.configure_logging"),
        patch("pa_agent.config.settings.save_settings") as mock_save,
    ):
        ctx = AppContext.bootstrap()

    # 1. Always an OpenAI-compatible LLMClient, never TraeClient/QoderClient.
    assert type(ctx.client) is LLMClient

    # 2. Provider config preserved verbatim.
    assert ctx.settings.provider.model == model
    assert ctx.settings.provider.base_url == "https://api.example.com/v1"
    assert ctx.settings.provider.api_key == "sk-user-configured"

    # 3. settings.json was never written.
    mock_save.assert_not_called()
    assert settings_path.read_text(encoding="utf-8") == raw_before

    # 4. No local AI tool connector or client factory module was imported.
    imported = [mod for mod in _FORBIDDEN_MODULES if mod in sys.modules]
    assert imported == []


def test_bootstrap_wires_stage_adjudicator_with_dynamic_mimo_turn_adapter(
    tmp_path: Path,
) -> None:
    """AppContext.bootstrap() injects a provider-aware turn adapter that reacts to runtime updates."""
    from types import SimpleNamespace

    from pa_agent.ai.adjudicator import (
        RetrySession,
        Stage1Request,
        StageAccepted,
        StageAdjudicator,
    )
    from pa_agent.config.settings import AIProviderSettings, Settings
    from tests.fixtures.ai_payloads import VALID_STAGE1

    settings_path = tmp_path / "settings.json"
    settings_path.write_text(
        json.dumps(
            {
                "provider": {
                    "model": "mimo-v2.5-pro",
                    "base_url": "https://api.xiaomimimo.com/v1",
                    "api_key": "sk-mimo-test",
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    mock_ds = MagicMock()
    with (
        patch("pa_agent.config.paths.SETTINGS_JSON_PATH", settings_path),
        patch("pa_agent.data.factory.create_data_source", return_value=mock_ds),
        patch("pa_agent.util.logging.configure_logging"),
    ):
        ctx = AppContext.bootstrap()

    assert isinstance(ctx.adjudicator, StageAdjudicator)
    assert not hasattr(ctx, "validator")

    reply = SimpleNamespace(
        content=json.dumps(VALID_STAGE1, ensure_ascii=False),
        reasoning_content="step-by-step mimo thought",
        raw={"content": "ok"},
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    base_messages = [{"role": "user", "content": "diagnose"}]

    # 1. MiMo active initially -> reasoning_content preserved on assistant turn.
    outcome_mimo = ctx.adjudicator.adjudicate(
        reply,
        Stage1Request(),
        retry=RetrySession(messages=base_messages, call_model=lambda _m: reply),
    )
    assert isinstance(outcome_mimo, StageAccepted)
    assert outcome_mimo.messages[-1]["role"] == "assistant"
    assert outcome_mimo.messages[-1].get("reasoning_content") == "step-by-step mimo thought"

    # 2. Mutate provider settings in place to non-MiMo -> reasoning_content omitted.
    ctx.settings.provider.model = "deepseek-reasoner"
    ctx.settings.provider.base_url = "https://api.deepseek.com/v1"
    outcome_non_mimo = ctx.adjudicator.adjudicate(
        reply,
        Stage1Request(),
        retry=RetrySession(messages=base_messages, call_model=lambda _m: reply),
    )
    assert isinstance(outcome_non_mimo, StageAccepted)
    assert "reasoning_content" not in outcome_non_mimo.messages[-1]

    # 3. Mutate provider settings in place to B.AI -> reasoning_content preserved.
    ctx.settings.provider.model = "deepseek-v4-flash"
    ctx.settings.provider.base_url = "https://api.b.ai/v1"
    outcome_bai = ctx.adjudicator.adjudicate(
        reply,
        Stage1Request(),
        retry=RetrySession(messages=base_messages, call_model=lambda _m: reply),
    )
    assert isinstance(outcome_bai, StageAccepted)
    assert outcome_bai.messages[-1].get("reasoning_content") == "step-by-step mimo thought"

    # 4. Replace ctx.settings with a new Settings configured for MiMo -> preserved again.
    ctx.settings = Settings(
        provider=AIProviderSettings(
            model="mimo-v2-flash",
            base_url="https://token-plan-cn.xiaomimimo.com/v1",
            api_key="sk-mimo-2",
        )
    )
    outcome_mimo_again = ctx.adjudicator.adjudicate(
        reply,
        Stage1Request(),
        retry=RetrySession(messages=base_messages, call_model=lambda _m: reply),
    )
    assert isinstance(outcome_mimo_again, StageAccepted)
    assert outcome_mimo_again.messages[-1].get("reasoning_content") == "step-by-step mimo thought"
