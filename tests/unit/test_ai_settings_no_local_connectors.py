"""Tests that AI settings dialogs and MainWindow have no local AI tool connectors."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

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

from pa_agent.ai.provider import LLMClient
from pa_agent.app_context import AppContext
from pa_agent.config.settings import Settings, load_settings
from pa_agent.data.kline_adjust import get_kline_adjust, set_kline_adjust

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


def test_ai_model_settings_dialog_contains_no_local_connector_ui_or_hints(qapp) -> None:
    from pa_agent.gui.ai_model_settings_dialog import AIModelSettingsDialog

    s = Settings()
    dlg = AIModelSettingsDialog(s)
    try:
        text = _all_widget_text(dlg)
        for word in _FORBIDDEN_WORDS:
            assert word not in text
    finally:
        dlg.close()


@pytest.mark.parametrize("model", ["openclaw", "openclaw_wb", "openclaw_twc", "openclaw_qc"])
def test_ai_model_settings_dialog_saves_legacy_openclaw_model_verbatim(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model: str,
) -> None:
    """Legacy openclaw* model names with a valid base_url save verbatim without invoking connectors."""
    import pa_agent.gui.ai_model_settings_dialog as mod

    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(mod, "SETTINGS_JSON_PATH", settings_path)
    s = Settings()
    s.provider.model = model
    s.provider.base_url = "https://api.example.com/v1"
    s.provider.api_key = "sk-verbatim"

    dlg = mod.AIModelSettingsDialog(s)
    try:
        with patch.object(QMessageBox, "warning") as mock_warn:
            _click_save(dlg)

        mock_warn.assert_not_called()
        assert dlg.result() == QDialog.DialogCode.Accepted
    finally:
        dlg.close()

    loaded = load_settings(settings_path)
    assert loaded.provider.model == model
    assert loaded.provider.base_url == "https://api.example.com/v1"
    assert loaded.provider.api_key == "sk-verbatim"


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
def test_ai_model_settings_dialog_validation_warnings_never_mention_local_tools(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model: str,
    base_url: str,
) -> None:
    """Missing or invalid Base URL always triggers a generic warning with no local-tool hints."""
    import pa_agent.gui.ai_model_settings_dialog as mod

    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(mod, "SETTINGS_JSON_PATH", settings_path)
    s = Settings()
    s.provider.model = model
    s.provider.base_url = base_url
    s.provider.api_key = "sk-test"

    dlg = mod.AIModelSettingsDialog(s)
    try:
        with patch.object(QMessageBox, "warning") as mock_warn:
            _click_save(dlg)

        mock_warn.assert_called_once()
        title = str(mock_warn.call_args.args[1]).lower()
        body = str(mock_warn.call_args.args[2]).lower()
        for word in _FORBIDDEN_WORDS:
            assert word not in title
            assert word not in body
        assert not settings_path.exists()
    finally:
        dlg.close()


def test_main_window_rebuilds_llm_client_after_ai_settings_save(qapp) -> None:
    """Saving AI settings via MainWindow rebuilds ctx.client as an openai_compat LLMClient without local connectors."""
    from pa_agent.gui.main_window import MainWindow

    prev_adjust = get_kline_adjust()
    initial_settings = Settings()
    initial_settings.provider.model = "deepseek-reasoner"
    initial_settings.provider.base_url = "https://api.deepseek.com/v1"
    initial_settings.provider.api_key = ""

    initial_client = LLMClient(initial_settings.provider)
    ctx = AppContext(settings=initial_settings, client=initial_client)

    class _AcceptedAIDialog:
        def __init__(self, settings: Settings, parent=None) -> None:
            self._target_settings = settings

        def focus_api_key_field(self) -> None:
            pass

        def exec(self) -> int:
            self._target_settings.provider.model = "openclaw_twc"
            self._target_settings.provider.base_url = "https://api.example.com/v1"
            self._target_settings.provider.api_key = "sk-new-live-secret-987654"
            return int(QDialog.DialogCode.Accepted)

    window = MainWindow(ctx)
    try:
        ai_model_action = next(
            (a for a in window.menuBar().actions() if a.text() == "AI 模型设置"),
            None,
        )
        assert ai_model_action is not None

        with patch(
            "pa_agent.gui.ai_model_settings_dialog.AIModelSettingsDialog",
            _AcceptedAIDialog,
        ):
            ai_model_action.trigger()

        assert type(ctx.client) is LLMClient
        assert ctx.client is not initial_client
        assert ctx.client.profile.provider_id == "openai_compat"
    finally:
        window.close()
        set_kline_adjust(prev_adjust)
