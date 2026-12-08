"""Two-stage analysis only ever calls the configured model (spec #1, ticket #2).

Driven through ``TwoStageOrchestrator.submit()`` with a fake client: a call
failure ends the analysis with a classified error, nothing switches models,
and neither the settings object nor any file under ``config/`` is touched.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from pa_agent.ai.router import route_strategy_files
from pa_agent.config.settings import AIProviderSettings, Settings
from pa_agent.orchestrator.two_stage import TwoStageOrchestrator
from pa_agent.util.threading import CancelToken, OrchestratorEvent
from tests.fixtures.validators import schema_test_validator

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
        validator=schema_test_validator(),
        pending_writer=pending_writer,
        exp_reader=exp_reader,
        settings=settings,
    )


def test_happy_path_calls_configured_client_once_per_stage(
    frame, pending_writer, assembler, exp_reader, config_dir
):
    settings = _settings()
    before = settings.model_dump()
    client = MagicMock()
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
    client.update_provider.assert_not_called()
    assert settings.model_dump() == before
    assert list(config_dir.iterdir()) == []
