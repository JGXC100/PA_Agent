"""备用模型 backup channel wiring (key comes from user settings)."""
from __future__ import annotations


import pytest

from pa_agent.ai.backup_channel import (
    BACKUP_BASE_URL, BACKUP_MODEL, ensure_backup_fallback, backup_fallback_available,
    is_spare_gateway_base,
)
from pa_agent.config.settings import AIProviderSettings, Settings

SENSENOVA = "https://token.sensenova.cn/v1"


def _provider(**kw) -> AIProviderSettings:
    base = dict(model="deepseek-v4-flash", base_url=SENSENOVA, api_key="sk-primary")
    base.update(kw)
    return AIProviderSettings(**base)


def test_glm_fallback_added_when_sensenova_and_key_present():
    p = _provider(backup_glm_api_key="glm-key-123")
    assert ensure_backup_fallback(p) is True
    assert len(p.fallbacks) == 1
    fb = p.fallbacks[0]
    assert fb.model == BACKUP_MODEL
    assert fb.base_url == BACKUP_BASE_URL
    assert fb.api_key == "glm-key-123"
    assert fb.thinking is False


def test_idempotent_and_fills_missing_key():
    p = _provider(backup_glm_api_key="glm-key-123")
    ensure_backup_fallback(p)
    assert ensure_backup_fallback(p) is False
    assert len(p.fallbacks) == 1
    p2 = _provider(backup_glm_api_key="glm-key-456")
    p2.fallbacks = [AIProviderSettings(model=BACKUP_MODEL, base_url=BACKUP_BASE_URL, api_key="")]
    assert ensure_backup_fallback(p2) is False
    assert p2.fallbacks[0].api_key == "glm-key-456"


@pytest.mark.parametrize("base_url", ["https://api.deepseek.com", "https://open.bigmodel.cn/api/paas/v4", ""])
def test_not_added_for_other_providers(base_url):
    p = _provider(base_url=base_url, backup_glm_api_key="glm-key-123")
    assert ensure_backup_fallback(p) is False
    assert p.fallbacks == []
    assert is_spare_gateway_base(base_url) is False


def test_no_key_no_fallback():
    p = _provider(backup_glm_api_key="   ")
    assert ensure_backup_fallback(p) is False
    assert backup_fallback_available(p) is False
    p.backup_glm_api_key = "k"
    assert backup_fallback_available(p) is True


def test_settings_roundtrip_keeps_key(tmp_path):
    from pa_agent.config.settings import load_settings, save_settings
    settings = Settings()
    settings.provider = _provider(backup_glm_api_key="glm-key-123")
    ensure_backup_fallback(settings.provider)
    path = tmp_path / "settings.json"
    save_settings(settings, path)
    loaded = load_settings(path)
    assert loaded.provider.backup_glm_api_key == "glm-key-123"
    assert loaded.provider.fallbacks[0].model == BACKUP_MODEL
