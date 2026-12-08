"""Tests that AI settings dialogs and MainWindow have no local AI tool connectors."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
)

from pa_agent.ai.llm_client import LLMClient
from pa_agent.config.settings import Settings, load_settings

_FORBIDDEN_WORDS = ("qclaw", "workbuddy", "trae", "qoder", "openclaw")


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _click_save(dlg: QDialog) -> None:
    bbox = dlg.findChild(QDialogButtonBox)
    assert bbox is not None
    save_btn = bbox.button(QDialogButtonBox.StandardButton.Save)
    assert save_btn is not None
    save_btn.click()


def _all_widget_text(dlg: QDialog) -> str:
    parts: list[str] = []
    for w in dlg.findChildren(QLabel):
        parts.append(w.text())
        parts.append(w.toolTip())
    for w in dlg.findChildren(QPushButton):
        parts.append(w.text())
        parts.append(w.toolTip())
    for w in dlg.findChildren(QLineEdit):
        parts.append(w.placeholderText())
        parts.append(w.toolTip())
    return "\n".join(parts).lower()


@pytest.mark.parametrize("dialog_kind", ["ai_model", "full_settings"])
def test_settings_dialog_contains_no_local_connector_ui_or_hints(qapp, dialog_kind: str) -> None:
    s = Settings()
    if dialog_kind == "ai_model":
        from pa_agent.gui.ai_model_settings_dialog import AIModelSettingsDialog

        dlg: QDialog = AIModelSettingsDialog(s)
    else:
        from pa_agent.gui.settings_dialog import SettingsDialog

        dlg = SettingsDialog(s)

    text = _all_widget_text(dlg)
    for word in _FORBIDDEN_WORDS:
        assert word not in text
    dlg.close()


@pytest.mark.parametrize("dialog_kind", ["ai_model", "full_settings"])
@pytest.mark.parametrize("model", ["openclaw", "openclaw_wb", "openclaw_twc", "openclaw_qc"])
def test_settings_dialog_saves_legacy_openclaw_model_verbatim(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dialog_kind: str,
    model: str,
) -> None:
    """Legacy openclaw* model names with a valid base_url save verbatim without invoking connectors."""
    settings_path = tmp_path / "settings.json"
    s = Settings()
    s.provider.model = model
    s.provider.base_url = "https://api.example.com/v1"
    s.provider.api_key = "sk-verbatim"

    if dialog_kind == "ai_model":
        import pa_agent.gui.ai_model_settings_dialog as mod

        monkeypatch.setattr(mod, "SETTINGS_JSON_PATH", settings_path)
        dlg: QDialog = mod.AIModelSettingsDialog(s)
    else:
        import pa_agent.gui.settings_dialog as mod

        monkeypatch.setattr(mod, "SETTINGS_JSON_PATH", settings_path)
        dlg = mod.SettingsDialog(s)

    with patch.object(QMessageBox, "warning") as mock_warn:
        _click_save(dlg)

    mock_warn.assert_not_called()
    assert dlg.result() == QDialog.DialogCode.Accepted
    loaded = load_settings(settings_path)
    assert loaded.provider.model == model
    assert loaded.provider.base_url == "https://api.example.com/v1"
    assert loaded.provider.api_key == "sk-verbatim"
    dlg.close()


@pytest.mark.parametrize("dialog_kind", ["ai_model", "full_settings"])
@pytest.mark.parametrize(
    ("model", "base_url"),
    [
        ("openclaw", ""),
        ("openclaw_twc", ""),
        ("deepseek-reasoner", ""),
        ("deepseek-reasoner", "not-a-url"),
        ("https://api.deepseek.com", "deepseek-reasoner"),
    ],
)
def test_settings_dialog_validation_warnings_never_mention_local_tools(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dialog_kind: str,
    model: str,
    base_url: str,
) -> None:
    """Missing or invalid Base URL always triggers a generic warning with no local-tool hints."""
    settings_path = tmp_path / "settings.json"
    s = Settings()
    s.provider.model = model
    s.provider.base_url = base_url
    s.provider.api_key = "sk-test"

    if dialog_kind == "ai_model":
        import pa_agent.gui.ai_model_settings_dialog as mod

        monkeypatch.setattr(mod, "SETTINGS_JSON_PATH", settings_path)
        dlg: QDialog = mod.AIModelSettingsDialog(s)
    else:
        import pa_agent.gui.settings_dialog as mod

        monkeypatch.setattr(mod, "SETTINGS_JSON_PATH", settings_path)
        dlg = mod.SettingsDialog(s)

    with patch.object(QMessageBox, "warning") as mock_warn:
        _click_save(dlg)

    mock_warn.assert_called_once()
    title = str(mock_warn.call_args.args[1]).lower()
    body = str(mock_warn.call_args.args[2]).lower()
    for word in _FORBIDDEN_WORDS:
        assert word not in title
        assert word not in body
    assert not settings_path.exists()
    dlg.close()


def test_main_window_rebuilds_llm_client_after_ai_settings_save(qapp) -> None:
    """Saving AI settings in MainWindow rebuilds ctx.client as LLMClient even for openclaw_twc."""
    from pa_agent.gui.main_window import MainWindow

    settings = Settings()
    settings.provider.model = "openclaw_twc"
    settings.provider.base_url = "https://api.example.com/v1"
    settings.provider.api_key = "sk-new-key"

    fake_win = MagicMock()
    fake_win._ctx = MagicMock()
    fake_win._ctx.settings = settings
    fake_win._ctx.client = None

    with (
        patch("pa_agent.gui.ai_model_settings_dialog.AIModelSettingsDialog") as mock_dlg_cls,
        patch("pa_agent.util.logging.update_api_key"),
    ):
        mock_dlg_cls.return_value.exec.return_value = QDialog.DialogCode.Accepted
        MainWindow._open_ai_model_settings_dialog(fake_win)

    assert type(fake_win._ctx.client) is LLMClient
    assert fake_win._ctx.client._settings is settings.provider
