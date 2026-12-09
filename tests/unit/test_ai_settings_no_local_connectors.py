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
    QTextEdit,
)

from pa_agent.ai.provider import LLMClient
from pa_agent.ai.session_ledger import SessionTokenLedger
from pa_agent.app_context import AppContext
from pa_agent.config.settings import Settings, load_settings
from pa_agent.data.kline_adjust import get_kline_adjust, set_kline_adjust
from pa_agent.records.pending_writer import PendingWriter
from pa_agent.records.schema import AnalysisRecord, RecordMeta
from pa_agent.util.mask_secret import mask_secret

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


def test_main_window_rebuilds_llm_client_after_ai_settings_save(
    qapp,
    tmp_path: Path,
) -> None:
    """Saving AI settings via MainWindow syncs LLMClient, PendingWriter, ledger, and DebugWidget."""
    from pa_agent.gui.debug_widget import DebugWidget
    from pa_agent.gui.main_window import MainWindow

    prev_adjust = get_kline_adjust()
    initial_settings = Settings()
    initial_settings.provider.model = "deepseek-reasoner"
    initial_settings.provider.base_url = "https://api.deepseek.com/v1"
    initial_settings.provider.api_key = ""
    initial_settings.provider.context_window = 64_000

    initial_client = LLMClient(initial_settings.provider)
    pending_writer = PendingWriter(
        pending_dir=tmp_path / "pending",
        api_key=initial_settings.provider.api_key,
    )
    ledger = SessionTokenLedger(
        context_window=initial_settings.provider.context_window,
        warn_pct=initial_settings.general.context_warning_threshold_pct,
    )
    ctx = AppContext(
        settings=initial_settings,
        client=initial_client,
        pending_writer=pending_writer,
        ledger=ledger,
    )

    new_key = "sk-new-live-secret-987654"

    class _AcceptedAIDialog:
        def __init__(self, settings: Settings, parent=None) -> None:
            self._target_settings = settings

        def focus_api_key_field(self) -> None:
            pass

        def exec(self) -> int:
            self._target_settings.provider.model = "openclaw_twc"
            self._target_settings.provider.base_url = "https://api.example.com/v1"
            self._target_settings.provider.api_key = new_key
            self._target_settings.provider.context_window = 200_000
            return int(QDialog.DialogCode.Accepted)

    window = MainWindow(ctx)
    try:
        debug_widget = window.findChild(DebugWidget)
        assert debug_widget is not None
        debug_widget.add_turn(
            {
                "label": "Stage1",
                "system_prompt": f"sys key={new_key}",
                "user_prompt": f"user key={new_key}",
                "raw_response": {"body": f"Bearer {new_key}"},
                "validation_info": f"err {new_key}",
            }
        )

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

        # 1. ctx.client rebuilt as OpenAI-compatible LLMClient (no local connector).
        assert type(ctx.client) is LLMClient
        assert ctx.client is not initial_client
        assert ctx.client.profile.provider_id == "openai_compat"

        # 2. PendingWriter redacts the newly saved API key on disk.
        record = AnalysisRecord(
            meta=RecordMeta(
                timestamp_local_iso="2026-05-18T14:00:00+08:00",
                timestamp_local_ms=1_700_000_000_000,
                symbol="XAUUSD",
                timeframe="1h",
                bar_count=50,
                ai_provider={"note": f"key={new_key}"},
            ),
            kline_data=[],
            htf_text=f"htf {new_key}",
            stage1_messages=[{"role": "user", "content": f"Bearer {new_key}"}],
            stage1_response=None,
            stage1_diagnosis=None,
            stage2_messages=[],
            stage2_response=None,
            stage2_decision=None,
            strategy_files_used=[],
            experience_loaded=[],
            exception=None,
            usage_total={"prompt_tokens": 0, "completion_tokens": 0},
        )
        saved_path = pending_writer.save_full(record)
        saved_text = saved_path.read_text(encoding="utf-8")
        assert new_key not in saved_text
        assert mask_secret(new_key) in saved_text

        # 3. SessionTokenLedger context_window updated live.
        assert ledger.breakdown()["context_window"] == 200_000

        # 4. DebugWidget immediately redacts the newly saved API key.
        displayed_texts = [
            edit.toPlainText() for edit in debug_widget.findChildren(QTextEdit)
        ]
        assert len(displayed_texts) == 4
        for text in displayed_texts:
            assert new_key not in text
            assert mask_secret(new_key) in text
    finally:
        window.close()
        set_kline_adjust(prev_adjust)
