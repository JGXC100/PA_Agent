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
