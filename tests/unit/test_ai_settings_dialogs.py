"""AI settings dialogs expose only a single OpenAI-compatible config (no backup key)."""
from __future__ import annotations

import json

import pytest
from PyQt6.QtWidgets import QApplication, QDialogButtonBox, QLabel, QLineEdit

from pa_agent.config.settings import Settings, load_settings

SENSENOVA_URL = "https://token.sensenova.cn/v1"


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _has_backup_key_widget(dialog) -> bool:
    labels = [w.text() for w in dialog.findChildren(QLabel)]
    placeholders = [w.placeholderText() for w in dialog.findChildren(QLineEdit)]
    return any(
        ("备用" in text) or ("glm" in text.lower())
        for text in (*labels, *placeholders)
    )


def _click_save(dialog) -> None:
    box = dialog.findChild(QDialogButtonBox)
    assert box is not None
    save_btn = box.button(QDialogButtonBox.StandardButton.Save)
    assert save_btn is not None
    save_btn.click()


def test_ai_model_settings_dialog_has_no_backup_key_input(qapp):
    from pa_agent.gui.ai_model_settings_dialog import AIModelSettingsDialog

    s = Settings()
    s.provider.base_url = SENSENOVA_URL
    dlg = AIModelSettingsDialog(s)
    try:
        assert not _has_backup_key_widget(dlg)
    finally:
        dlg.close()


def test_ai_model_settings_dialog_save_persists_single_config(qapp, monkeypatch, tmp_path):
    import pa_agent.gui.ai_model_settings_dialog as mod

    path = tmp_path / "settings.json"
    monkeypatch.setattr(mod, "SETTINGS_JSON_PATH", path)
    s = Settings()
    s.provider.model = "deepseek-v4-flash"
    s.provider.base_url = SENSENOVA_URL
    s.provider.api_key = "sk-primary"

    dlg = mod.AIModelSettingsDialog(s)
    try:
        _click_save(dlg)
    finally:
        dlg.close()

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert "fallbacks" not in raw["provider"]
    assert "backup_glm_api_key" not in raw["provider"]
    loaded = load_settings(path)
    assert loaded.provider.model == "deepseek-v4-flash"
    assert loaded.provider.base_url == SENSENOVA_URL
    assert loaded.provider.api_key == "sk-primary"


def test_settings_dialog_has_no_backup_key_input(qapp):
    from pa_agent.gui.settings_dialog import SettingsDialog

    s = Settings()
    s.provider.base_url = SENSENOVA_URL
    dlg = SettingsDialog(s)
    try:
        assert not _has_backup_key_widget(dlg)
    finally:
        dlg.close()


def test_settings_dialog_save_persists_single_config(qapp, monkeypatch, tmp_path):
    import pa_agent.gui.settings_dialog as mod

    path = tmp_path / "settings.json"
    monkeypatch.setattr(mod, "SETTINGS_JSON_PATH", path)
    s = Settings()
    s.provider.model = "deepseek-v4-flash"
    s.provider.base_url = SENSENOVA_URL
    s.provider.api_key = "sk-primary"

    dlg = mod.SettingsDialog(s)
    try:
        _click_save(dlg)
    finally:
        dlg.close()

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert "fallbacks" not in raw["provider"]
    assert "backup_glm_api_key" not in raw["provider"]
    loaded = load_settings(path)
    assert loaded.provider.model == "deepseek-v4-flash"
    assert loaded.provider.base_url == SENSENOVA_URL
    assert loaded.provider.api_key == "sk-primary"


def test_validate_provider_fields_shared_helper():
    from pa_agent.config.settings import validate_provider_fields

    assert validate_provider_fields("deepseek-chat", "https://api.deepseek.com") is None

    swapped = validate_provider_fields("https://api.deepseek.com", "deepseek-chat")
    assert swapped is not None and "填反" in swapped

    empty = validate_provider_fields("deepseek-chat", "")
    assert empty is not None and "Base URL" in empty

    invalid = validate_provider_fields("deepseek-chat", "not-a-url")
    assert invalid is not None
    assert "DeepSeek" in invalid
    assert "PackyAPI" in invalid
    assert "MiMo" in invalid


def test_both_dialogs_reject_invalid_base_url_with_same_shared_hint(qapp, monkeypatch, tmp_path):
    from PyQt6.QtWidgets import QMessageBox

    import pa_agent.gui.ai_model_settings_dialog as ai_mod
    import pa_agent.gui.settings_dialog as cfg_mod

    path = tmp_path / "settings.json"
    monkeypatch.setattr(ai_mod, "SETTINGS_JSON_PATH", path)
    monkeypatch.setattr(cfg_mod, "SETTINGS_JSON_PATH", path)

    warnings: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, _t, msg: warnings.append(msg))

    for dialog_cls in (ai_mod.AIModelSettingsDialog, cfg_mod.SettingsDialog):
        s = Settings()
        s.provider.model = "deepseek-chat"
        s.provider.base_url = "not-a-url"
        dlg = dialog_cls(s)
        try:
            _click_save(dlg)
        finally:
            dlg.close()

    assert len(warnings) == 2
    assert warnings[0] == warnings[1]
    assert "MiMo" in warnings[0]
    assert not path.exists()

