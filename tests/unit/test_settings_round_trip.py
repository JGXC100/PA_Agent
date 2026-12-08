"""Unit tests for settings load/save round-trip (task 2.4)."""
from __future__ import annotations
import json
from unittest.mock import patch

import pytest
from pathlib import Path
from pa_agent.config.settings import Settings, load_settings, save_settings


def test_defaults(tmp_path):
    """load_settings on a missing file returns defaults and creates the file."""
    p = tmp_path / "settings.json"
    s = load_settings(p)
    assert s.provider.model == "deepseek-flash"
    assert s.provider.base_url == "https://api.deepseek.com"
    assert s.provider.thinking is True
    # Default is "low" (settings.py: ProviderSettings.reasoning_effort) —
    # conservative cost/latency default for first-run users.
    assert s.provider.reasoning_effort == "low"
    assert s.provider.context_window == 2_000_000
    assert s.general.analysis_bar_count == 100
    # 默认数据源为 MT5, 默认品种为现货黄金 XAUUSDm
    assert s.general.last_data_source == "mt5"
    assert s.general.last_symbol == "XAUUSDm"
    assert s.general.last_timeframe == "15m"
    assert s.general.decision_stance == "balanced"
    assert s.general.decision_flow_auto_play is True
    assert s.general.auto_resume_chart_after_analysis is False
    assert p.exists(), "defaults should be written to disk"


def test_round_trip(tmp_path):
    """save → load preserves all fields."""
    p = tmp_path / "settings.json"
    original = Settings()
    original.provider.api_key = "sk-test-1234"
    original.general.last_symbol = "BTCUSDT"
    save_settings(original, p)
    loaded = load_settings(p)
    assert loaded.provider.api_key == "sk-test-1234"
    # 默认数据源为 mt5, 加密货币代码 BTCUSDT 迁移为 MT5 现货黄金默认品种 XAUUSDm
    assert loaded.general.last_symbol == "XAUUSDm"
    assert loaded.provider.model == original.provider.model


def test_api_key_present_on_disk(tmp_path):
    """The saved JSON contains the plaintext API key."""
    p = tmp_path / "settings.json"
    s = Settings()
    s.provider.api_key = "sk-super-secret-key"
    save_settings(s, p)
    raw = p.read_text(encoding="utf-8")
    data = json.loads(raw)
    assert data["provider"]["api_key"] == "sk-super-secret-key"


def test_corrupt_json_returns_defaults(tmp_path):
    """Corrupt settings.json falls back to defaults without raising."""
    p = tmp_path / "settings.json"
    p.write_text("{not valid json", encoding="utf-8")
    s = load_settings(p)
    assert s.provider.model == "deepseek-flash"


def test_missing_api_key_leaves_api_key_blank(tmp_path):
    """If api_key is absent, api_key stays empty string."""
    p = tmp_path / "settings.json"
    data = Settings().model_dump()
    data["provider"].pop("api_key", None)
    data["provider"].pop("api_key_encrypted", None)
    p.write_text(json.dumps(data), encoding="utf-8")
    s = load_settings(p)
    assert s.provider.api_key == ""


def test_feishu_round_trip(tmp_path):
    """save → load preserves feishu settings."""
    p = tmp_path / "settings.json"
    original = Settings()
    original.feishu.webhook_url = "https://example.com/hook"
    original.feishu.secret = "sec"
    original.feishu.app_id = "cli_test"
    save_settings(original, p)
    loaded = load_settings(p)
    assert loaded.feishu.webhook_url == "https://example.com/hook"
    assert loaded.feishu.secret == "sec"
    assert loaded.feishu.app_id == "cli_test"


def test_pushplus_round_trip(tmp_path):
    """save → load preserves pushplus settings."""
    p = tmp_path / "settings.json"
    original = Settings()
    original.pushplus.token = "pp-test-token"
    original.pushplus.enabled = False
    save_settings(original, p)
    loaded = load_settings(p)
    assert loaded.pushplus.token == "pp-test-token"
    assert loaded.pushplus.enabled is False


def test_tushare_round_trip(tmp_path):
    """save → load preserves tushare token."""
    p = tmp_path / "settings.json"
    original = Settings()
    original.tushare.token = "ts-test-token"
    save_settings(original, p)
    loaded = load_settings(p)
    assert loaded.tushare.token == "ts-test-token"


def test_pushplus_auto_disabled_when_enabled_without_token(tmp_path):
    """load_settings disables pushplus when enabled but token empty."""
    p = tmp_path / "settings.json"
    p.write_text(
        '{"pushplus": {"enabled": true, "token": ""}}',
        encoding="utf-8",
    )
    with patch.dict("os.environ", {}, clear=True):
        loaded = load_settings(p)
    assert loaded.pushplus.enabled is False
    saved = json.loads(p.read_text(encoding="utf-8"))
    assert saved["pushplus"]["enabled"] is False


def test_migrate_legacy_feishu_json(tmp_path):
    """Legacy config/feishu.json is merged into settings.json on load."""
    p = tmp_path / "settings.json"
    legacy = tmp_path / "feishu.json"
    save_settings(Settings(), p)
    legacy.write_text(
        json.dumps(
            {
                "enabled": True,
                "webhook_url": "https://example.com/legacy-hook",
                "secret": "legacy-secret",
                "app_id": "cli_legacy",
                "app_secret": "legacy-app-secret",
                "notify_on_order_only": True,
            }
        ),
        encoding="utf-8",
    )
    loaded = load_settings(p)
    assert loaded.feishu.webhook_url == "https://example.com/legacy-hook"
    assert loaded.feishu.secret == "legacy-secret"
    assert loaded.feishu.app_id == "cli_legacy"
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["feishu"]["webhook_url"] == "https://example.com/legacy-hook"


def test_legacy_settings_load_preserves_model_and_ignores_removed_fields(tmp_path):
    """Legacy settings with fallbacks, backup_glm_api_key, and api_key_encrypted load cleanly."""
    p = tmp_path / "settings.json"
    p.write_text(
        json.dumps(
            {
                "provider": {
                    "model": "openclaw/main",
                    "base_url": "https://api.example.com/v1",
                    "api_key": "sk-user-plain",
                    "api_key_encrypted": "ZmFrZS1lbmNyeXB0ZWQta2V5",
                    "thinking": False,
                    "reasoning_effort": "high",
                    "context_window": 128000,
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
        ),
        encoding="utf-8",
    )

    loaded = load_settings(p)

    assert loaded.provider.model == "openclaw/main"
    assert loaded.provider.base_url == "https://api.example.com/v1"
    assert loaded.provider.api_key == "sk-user-plain"
    assert loaded.provider.thinking is False
    assert loaded.provider.reasoning_effort == "high"
    assert loaded.provider.context_window == 128000
    assert not hasattr(loaded.provider, "fallbacks")
    assert not hasattr(loaded.provider, "backup_glm_api_key")
    assert not hasattr(loaded.provider, "api_key_encrypted")


def test_legacy_settings_resave_omits_fallbacks_and_backup_key(tmp_path):
    """Saving after loading a legacy file writes neither fallbacks nor backup_glm_api_key."""
    p = tmp_path / "settings.json"
    p.write_text(
        json.dumps(
            {
                "provider": {
                    "model": "deepseek-chat",
                    "base_url": "https://api.deepseek.com",
                    "api_key_encrypted": "ZmFrZS1lbmNyeXB0ZWQta2V5",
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
        ),
        encoding="utf-8",
    )

    loaded = load_settings(p)
    assert loaded.provider.api_key == ""
    save_settings(loaded, p)

    saved = json.loads(p.read_text(encoding="utf-8"))
    provider = saved["provider"]
    assert "fallbacks" not in provider
    assert "backup_glm_api_key" not in provider
    assert "api_key_encrypted" not in provider
    assert provider["model"] == "deepseek-chat"
    assert provider["base_url"] == "https://api.deepseek.com"
    assert provider["api_key"] == ""


def test_example_settings_omits_fallbacks_and_backup_key(tmp_path):
    """config/settings.example.json contains neither fallbacks nor backup_glm_api_key."""
    example_path = Path(__file__).resolve().parents[2] / "config" / "settings.example.json"
    raw = json.loads(example_path.read_text(encoding="utf-8"))
    provider = raw["provider"]
    assert "fallbacks" not in provider
    assert "backup_glm_api_key" not in provider
    assert "api_key_encrypted" not in provider

    copy_path = tmp_path / "settings.json"
    copy_path.write_text(example_path.read_text(encoding="utf-8"), encoding="utf-8")
    loaded = load_settings(copy_path)
    assert loaded.provider.model == provider["model"]
    assert loaded.provider.base_url == provider["base_url"]
