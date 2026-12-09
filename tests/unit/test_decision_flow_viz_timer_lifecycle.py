"""Regression tests for DecisionFlowVizPanel and MainWindow Qt timer teardown."""
from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from PyQt6 import sip
from PyQt6.QtWidgets import QApplication, QMessageBox

from pa_agent.app_context import AppContext
from pa_agent.config.settings import Settings
from pa_agent.gui.decision_flow_viz import DecisionFlowVizPanel
from pa_agent.gui.main_window import MainWindow


def _sample_trace_kwargs() -> dict[str, Any]:
    return {
        "gate_trace": [
            {
                "node_id": "G1",
                "phase": "gate",
                "title": "趋势前置门控",
                "answer": "yes",
                "branch": "proceed",
                "reason": "趋势清晰",
            }
        ],
        "decision_trace": [
            {
                "node_id": "D1",
                "phase": "decision",
                "title": "回调位置评估",
                "answer": "yes",
                "branch": "yes",
                "reason": "接近 EMA20",
            },
            {
                "node_id": "D2",
                "phase": "decision",
                "title": "信号 K 确认",
                "answer": "no",
                "branch": "no",
                "reason": "等待收盘",
            },
        ],
        "terminal": {"node_id": "T1", "outcome": "standby", "summary": "继续观察"},
        "gate_result": "proceed",
        "gate_shortcircuited": False,
    }


def test_schedule_play_path_cancelled_when_panel_closed_and_deleted(
    qapp: QApplication,
    qtbot: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deferred playback must not fire after the panel is closed and deleted."""
    uncaught: list[BaseException] = []
    orig_hook = sys.excepthook
    monkeypatch.setattr(sys, "excepthook", lambda _t, exc, _tb: uncaught.append(exc))

    panel = DecisionFlowVizPanel()
    assert panel.set_trace(**_sample_trace_kwargs()) is True

    play_calls = 0
    orig_play = DecisionFlowVizPanel.play_path

    def spy_play(self_panel: DecisionFlowVizPanel) -> bool:
        nonlocal play_calls
        play_calls += 1
        return orig_play(self_panel)

    monkeypatch.setattr(DecisionFlowVizPanel, "play_path", spy_play)

    panel.schedule_play_path(25)
    panel.close()
    panel.deleteLater()
    qapp.processEvents()

    # Wait past the 25ms scheduled timer; no callback or Qt RuntimeError may occur.
    qtbot.wait(80)
    monkeypatch.setattr(sys, "excepthook", orig_hook)

    assert play_calls == 0
    assert uncaught == []


def test_clear_cancels_pending_scheduled_play_path(
    qapp: QApplication,
    qtbot: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clearing the panel cancels any queued auto-play timer."""
    panel = DecisionFlowVizPanel()
    try:
        assert panel.set_trace(**_sample_trace_kwargs()) is True

        triggered: list[bool] = []
        monkeypatch.setattr(
            DecisionFlowVizPanel,
            "play_path",
            lambda _self: (triggered.append(True) or True),
        )

        panel.schedule_play_path(25)
        panel.clear()
        qtbot.wait(80)
        assert triggered == []
    finally:
        panel.stop_timers()
        panel.close()
        panel.deleteLater()
        qapp.processEvents()


def test_schedule_play_path_debounces_repeated_calls(
    qapp: QApplication,
    qtbot: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated schedule_play_path calls coalesce into a single playback start."""
    panel = DecisionFlowVizPanel()
    try:
        assert panel.set_trace(**_sample_trace_kwargs()) is True
        triggered: list[bool] = []
        orig_play = DecisionFlowVizPanel.play_path

        def spy_play(self_panel: DecisionFlowVizPanel) -> bool:
            triggered.append(True)
            return orig_play(self_panel)

        monkeypatch.setattr(DecisionFlowVizPanel, "play_path", spy_play)

        panel.schedule_play_path(30)
        panel.schedule_play_path(30)
        panel.schedule_play_path(30)
        qtbot.wait(90)

        assert len(triggered) == 1
        assert panel.is_playing() is True
    finally:
        panel.stop_timers()
        panel.close()
        panel.deleteLater()
        qapp.processEvents()


def test_play_path_after_widget_deleted_returns_false_without_raising(
    qapp: QApplication,
    qtbot: Any,
) -> None:
    """Direct play_path() on a deleted panel returns False rather than raising RuntimeError."""
    panel = DecisionFlowVizPanel()
    assert panel.set_trace(**_sample_trace_kwargs()) is True
    panel.close()
    panel.deleteLater()
    qapp.processEvents()
    qtbot.wait(10)
    assert sip.isdeleted(panel)

    assert panel.play_path() is False


def test_main_window_close_cancels_deferred_flow_playback_without_qt_error(
    qapp: QApplication,
    qtbot: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closing MainWindow right after scheduling flow playback leaves zero orphaned Qt timers."""
    uncaught: list[BaseException] = []
    monkeypatch.setattr(sys, "excepthook", lambda _t, exc, _tb: uncaught.append(exc))
    monkeypatch.setattr(QMessageBox, "exec", lambda *_a, **_k: QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(QMessageBox, "information", lambda *_a, **_k: QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *_a, **_k: QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(QMessageBox, "critical", lambda *_a, **_k: QMessageBox.StandardButton.Ok)

    settings = Settings()
    settings.provider.api_key = "sk-test-key"
    settings.provider.model = "test-model"
    settings.general.decision_flow_auto_play = True
    settings.general.last_data_source = "mt5"

    ctx = AppContext()
    ctx.settings = settings
    ctx.data_source = SimpleNamespace(
        _connected=True,
        _symbol="XAUUSDm",
        _timeframe="15m",
        supported_timeframes=lambda: ["15m", "1h"],
        subscribe=lambda *_a, **_k: None,
        unsubscribe=lambda *_a, **_k: None,
    )
    ctx.client = MagicMock()
    ctx.assembler = MagicMock()
    ctx.router = MagicMock()
    ctx.adjudicator = MagicMock()
    ctx.pending_writer = MagicMock()
    ctx.exp_reader = MagicMock()
    window = MainWindow(ctx)

    flow_viz = window.findChild(DecisionFlowVizPanel)
    assert flow_viz is not None
    assert flow_viz.set_trace(**_sample_trace_kwargs()) is True
    flow_viz.schedule_play_path(40)

    # Close and destroy immediately before the deferred playback timer fires.
    window.close()
    window.deleteLater()
    qapp.processEvents()

    # Wait past both the 40ms custom timer and the default 120ms playback delay.
    qtbot.wait(160)
    assert uncaught == []
