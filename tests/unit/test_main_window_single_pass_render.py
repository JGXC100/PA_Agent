"""Seam tests for MainWindow single-pass render cutover, stale-worker guard & followup delegation."""
from __future__ import annotations

import ast
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox, QPushButton

from pa_agent.app_context import AppContext
from pa_agent.config.settings import Settings
from pa_agent.data.base import IndicatorBundle, KlineBar, KlineFrame
from pa_agent.gui import analysis_presenter, chart_decision_overlay, main_window, stage2_payload
from pa_agent.gui.chart_widget import ChartWidget
from pa_agent.gui.decision_panel import DecisionPanel
from pa_agent.gui.decision_tree_panel import DecisionTreePanel
from pa_agent.gui.future_trend_panel import FutureTrendPanel
from pa_agent.gui.main_window import MainWindow
from pa_agent.gui.widgets.summary_strip import SummaryStrip
from pa_agent.records.schema import AnalysisRecord, RecordMeta
from pa_agent.records.trade_logger import TradeRecordResult


def _make_bars(count: int = 80) -> list[KlineBar]:
    base_ts = 1_760_236_200_000
    step_ms = 3_600_000
    return [
        KlineBar(
            seq=i + 1,
            ts_open=base_ts - (i + 1) * step_ms,
            open=2650.0 + (count - i) * 0.5,
            high=2655.0 + (count - i) * 0.5,
            low=2648.0 + (count - i) * 0.5,
            close=2653.0 + (count - i) * 0.5,
            volume=100.0 + i,
            closed=True,
        )
        for i in range(count)
    ]


def _make_frame(symbol: str = "XAUUSD", timeframe: str = "1h", count: int = 20) -> KlineFrame:
    bars = tuple(_make_bars(count))
    return KlineFrame(
        symbol=symbol,
        timeframe=timeframe,
        bars=bars,
        snapshot_ts_local_ms=1_760_236_200_000,
        indicators=IndicatorBundle(
            ema20=tuple(2650.0 + (count - i) * 0.4 for i in range(count)),
            atr14=tuple([5.0] * count),
        ),
    )


def _make_record(
    *,
    symbol: str = "XAUUSD",
    timeframe: str = "1h",
    decision_stance: str = "aggressive",
    order_type: str = "限价单",
    with_decision: bool = True,
    exception: dict[str, Any] | None = None,
) -> AnalysisRecord:
    bars = _make_bars(5)
    kline_dicts = [
        {
            "seq": b.seq,
            "ts_open": b.ts_open // 1000,
            "open": b.open,
            "high": b.high,
            "low": b.low,
            "close": b.close,
            "volume": b.volume,
            "closed": True,
        }
        for b in bars
    ]
    stage1_diagnosis = {
        "cycle_position": "broad_channel",
        "direction": "bullish",
        "gate_result": "proceed",
        "gate_trace": [{"node_id": "0.1", "answer": "是", "reason": "结构清晰"}],
        "support_levels": [{"price": 2645.0, "label": "前低支撑"}],
        "resistance_levels": [{"price": 2675.0, "label": "前高阻力"}],
    }
    stage2_decision: dict[str, Any] | None = None
    if with_decision:
        decision_inner: dict[str, Any] = {
            "order_type": order_type,
            "reasoning": "顺势回调支撑位确认，计划挂单入场。",
            "diagnosis_confidence": 82,
            "trade_confidence": 78,
        }
        if order_type != "不下单":
            decision_inner.update(
                {
                    "order_direction": "做多",
                    "entry_price": 2652.0,
                    "stop_loss_price": 2645.0,
                    "take_profit_price": 2666.0,
                    "take_profit_price_2": 2675.0,
                    "estimated_win_rate": 60,
                }
            )
        stage2_decision = {
            "diagnosis_summary": {
                "cycle_position": "broad_channel",
                "direction": "bullish",
                "key_signals": ["H2 回调确认"],
            },
            "next_cycle_prediction": {
                "direction": "bullish",
                "probabilities": {"tight_channel": 60, "trading_range": 40},
                "reasoning": "延续多头概率更高",
            },
            "decision": decision_inner,
            "decision_trace": [
                {"node_id": "3.1", "answer": "是", "reason": "多头回调挂单"}
            ],
            "terminal": {"node_id": "3.1", "outcome": "order", "label": order_type},
        }
    return AnalysisRecord(
        meta=RecordMeta(
            timestamp_local_iso="2026-10-12T10:30:00+08:00",
            timestamp_local_ms=1_760_236_200_000,
            symbol=symbol,
            timeframe=timeframe,
            bar_count=len(kline_dicts),
            ai_provider={"model": "test-model", "base_url": "https://example.invalid/v1"},
            decision_stance=decision_stance,
        ),
        kline_data=kline_dicts,
        htf_text="4H: 上涨通道",
        stage1_messages=[
            {"role": "system", "content": "stage1 system"},
            {"role": "user", "content": "stage1 user"},
        ],
        stage1_response={
            "content": json.dumps(stage1_diagnosis, ensure_ascii=False),
            "reasoning_content": "stage1 reasoning",
            "usage": {"cache_hit_rate_pct": 50.0},
        },
        stage1_diagnosis=stage1_diagnosis,
        stage2_messages=[
            {"role": "system", "content": "stage2 system"},
            {"role": "user", "content": "stage2 user"},
        ],
        stage2_response={
            "content": json.dumps(stage2_decision or {}, ensure_ascii=False),
            "reasoning_content": "stage2 reasoning",
            "usage": {"cache_hit_rate_pct": 75.0},
        },
        stage2_decision=stage2_decision,
        strategy_files_used=["上涨通道交易策略.txt"],
        experience_loaded=[],
        exception=exception,
        usage_total={
            "prompt_tokens": 1200,
            "cached_prompt_tokens": 600,
            "completion_tokens": 300,
            "total_tokens": 1500,
        },
    )


def _find_button(window: MainWindow, label: str) -> QPushButton:
    for btn in window.findChildren(QPushButton):
        if btn.text().strip() == label:
            return btn
    raise AssertionError(f"Button {label!r} not found")


def _find_action(window: MainWindow, text: str) -> QAction:
    for action in window.findChildren(QAction):
        if action.text().strip() == text:
            return action
    raise AssertionError(f"Action {text!r} not found")


class _RenderSpies:
    """Tracks calls to panel update/clear seams and stage2 preparation."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.prepare_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.enrich_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.decision_panel_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.future_trend_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.decision_tree_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.chart_decision_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.summary_strip_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

        self.chart_clear_overlay_calls = 0
        self.chart_clear_sr_calls = 0
        self.decision_panel_clear_calls = 0
        self.future_trend_clear_calls = 0
        self.decision_tree_clear_calls = 0
        self.summary_strip_reset_calls = 0

        orig_prepare = stage2_payload.prepare_stage2_for_ui

        def spy_prepare(*args: Any, **kwargs: Any) -> Any:
            self.prepare_calls.append((args, kwargs))
            return orig_prepare(*args, **kwargs)

        monkeypatch.setattr(stage2_payload, "prepare_stage2_for_ui", spy_prepare)
        monkeypatch.setattr(analysis_presenter, "prepare_stage2_for_ui", spy_prepare)

        orig_enrich = chart_decision_overlay.enrich_decision_for_chart_overlay

        def spy_enrich(*args: Any, **kwargs: Any) -> Any:
            self.enrich_calls.append((args, kwargs))
            return orig_enrich(*args, **kwargs)

        monkeypatch.setattr(chart_decision_overlay, "enrich_decision_for_chart_overlay", spy_enrich)
        monkeypatch.setattr(analysis_presenter, "enrich_decision_for_chart_overlay", spy_enrich)

        orig_dp = DecisionPanel.set_decision

        def spy_dp(panel_self: DecisionPanel, *args: Any, **kwargs: Any) -> Any:
            self.decision_panel_calls.append((args, kwargs))
            return orig_dp(panel_self, *args, **kwargs)

        monkeypatch.setattr(DecisionPanel, "set_decision", spy_dp)

        orig_ftp = FutureTrendPanel.set_prediction

        def spy_ftp(panel_self: FutureTrendPanel, *args: Any, **kwargs: Any) -> Any:
            self.future_trend_calls.append((args, kwargs))
            return orig_ftp(panel_self, *args, **kwargs)

        monkeypatch.setattr(FutureTrendPanel, "set_prediction", spy_ftp)

        orig_dtp = DecisionTreePanel.set_trace

        def spy_dtp(panel_self: DecisionTreePanel, *args: Any, **kwargs: Any) -> Any:
            self.decision_tree_calls.append((args, kwargs))
            return orig_dtp(panel_self, *args, **kwargs)

        monkeypatch.setattr(DecisionTreePanel, "set_trace", spy_dtp)

        orig_chart = ChartWidget.set_decision

        def spy_chart(chart_self: ChartWidget, *args: Any, **kwargs: Any) -> Any:
            self.chart_decision_calls.append((args, kwargs))
            return orig_chart(chart_self, *args, **kwargs)

        monkeypatch.setattr(ChartWidget, "set_decision", spy_chart)

        orig_strip = SummaryStrip.set_metrics

        def spy_strip(strip_self: SummaryStrip, *args: Any, **kwargs: Any) -> Any:
            self.summary_strip_calls.append((args, kwargs))
            return orig_strip(strip_self, *args, **kwargs)

        monkeypatch.setattr(SummaryStrip, "set_metrics", spy_strip)

        orig_clear_overlay = ChartWidget.clear_decision_overlay

        def spy_clear_overlay(chart_self: ChartWidget) -> Any:
            self.chart_clear_overlay_calls += 1
            return orig_clear_overlay(chart_self)

        monkeypatch.setattr(ChartWidget, "clear_decision_overlay", spy_clear_overlay)

        orig_clear_sr = ChartWidget.clear_support_resistance

        def spy_clear_sr(chart_self: ChartWidget) -> Any:
            self.chart_clear_sr_calls += 1
            return orig_clear_sr(chart_self)

        monkeypatch.setattr(ChartWidget, "clear_support_resistance", spy_clear_sr)

        orig_dp_clear = DecisionPanel.clear

        def spy_dp_clear(panel_self: DecisionPanel) -> Any:
            self.decision_panel_clear_calls += 1
            return orig_dp_clear(panel_self)

        monkeypatch.setattr(DecisionPanel, "clear", spy_dp_clear)

        orig_ftp_clear = FutureTrendPanel.clear

        def spy_ftp_clear(panel_self: FutureTrendPanel) -> Any:
            self.future_trend_clear_calls += 1
            return orig_ftp_clear(panel_self)

        monkeypatch.setattr(FutureTrendPanel, "clear", spy_ftp_clear)

        orig_dtp_clear = DecisionTreePanel.clear

        def spy_dtp_clear(panel_self: DecisionTreePanel) -> Any:
            self.decision_tree_clear_calls += 1
            return orig_dtp_clear(panel_self)

        monkeypatch.setattr(DecisionTreePanel, "clear", spy_dtp_clear)

        orig_strip_reset = SummaryStrip.reset

        def spy_strip_reset(strip_self: SummaryStrip) -> Any:
            self.summary_strip_reset_calls += 1
            return orig_strip_reset(strip_self)

        monkeypatch.setattr(SummaryStrip, "reset", spy_strip_reset)

    def reset(self) -> None:
        self.prepare_calls.clear()
        self.enrich_calls.clear()
        self.decision_panel_calls.clear()
        self.future_trend_calls.clear()
        self.decision_tree_calls.clear()
        self.chart_decision_calls.clear()
        self.summary_strip_calls.clear()
        self.chart_clear_overlay_calls = 0
        self.chart_clear_sr_calls = 0
        self.decision_panel_clear_calls = 0
        self.future_trend_clear_calls = 0
        self.decision_tree_clear_calls = 0
        self.summary_strip_reset_calls = 0


@pytest.fixture
def modal_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent any modal dialog from blocking the offscreen Qt event loop."""
    monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: QMessageBox.StandardButton.Ok)


@pytest.fixture
def window_harness(
    monkeypatch: pytest.MonkeyPatch,
    modal_safe: None,
) -> Any:
    """Create a real MainWindow with intercepted worker launches (no background threads)."""
    app = QApplication.instance() or QApplication([])

    settings = Settings()
    settings.provider.api_key = "sk-test-key"
    settings.provider.model = "test-model"
    settings.general.last_symbol = "XAUUSDm"
    settings.general.last_timeframe = "15m"
    settings.general.decision_stance = "conservative"
    settings.general.alert_on_order_opportunity = False
    settings.general.last_data_source = "mt5"
    settings.general.analysis_bar_count = 60

    data_source = SimpleNamespace(
        _connected=True,
        _symbol="XAUUSDm",
        _timeframe="15m",
        supported_timeframes=lambda: ["1m", "5m", "15m", "1h", "4h", "1d"],
        subscribe=lambda *_a, **_k: None,
        unsubscribe=lambda *_a, **_k: None,
    )

    ctx = AppContext()
    ctx.settings = settings
    ctx.data_source = data_source
    ctx.client = MagicMock()
    ctx.assembler = MagicMock()
    ctx.router = MagicMock()
    ctx.adjudicator = MagicMock()
    ctx.pending_writer = MagicMock()
    ctx.exp_reader = MagicMock()
    ctx.ledger = MagicMock()

    bars = _make_bars(120)
    frame = _make_frame("XAUUSDm", "15m", 20)
    captured_workers: list[Any] = []
    captured_replayers: list[Any] = []

    def fake_start_tracked(worker: Any, *, name: str = "") -> Any:
        if name == "SnapshotFetchWorker":
            worker.bars_ready.emit(bars)
        elif name == "AnalysisPrepWorker":
            worker.ready.emit(
                SimpleNamespace(
                    frame=frame,
                    previous_record=None,
                    incremental_new_bar_count=None,
                    incremental_detail=None,
                )
            )
        elif name == "AnalysisWorker":
            captured_workers.append(worker)
        elif name == "DemoReplayer":
            captured_replayers.append(worker)
        return worker

    monkeypatch.setattr(main_window, "start_tracked", fake_start_tracked)
    monkeypatch.setattr(main_window, "finish_thread", lambda *_a, **_k: None)

    spies = _RenderSpies(monkeypatch)
    window = MainWindow(ctx=ctx)
    try:
        yield SimpleNamespace(
            app=app,
            ctx=ctx,
            settings=settings,
            window=window,
            spies=spies,
            workers=captured_workers,
            replayers=captured_replayers,
            frame=frame,
        )
    finally:
        window.close()
        app.processEvents()


def test_live_analysis_renders_single_pass_and_preserves_record_stance(
    window_harness: Any,
) -> None:
    """Live record_ready -> finished renders every panel exactly once with record.meta.decision_stance."""
    window = window_harness.window
    spies = window_harness.spies

    # Settings stance differs from record.meta.decision_stance.
    window_harness.settings.general.decision_stance = "conservative"
    record = _make_record(decision_stance="aggressive", order_type="不下单")

    _find_button(window, "提交分析").click()
    assert len(window_harness.workers) == 1
    worker = window_harness.workers[-1]
    spies.reset()

    worker.record_ready.emit(record)
    worker.finished.emit(record.stage2_decision)
    window_harness.app.processEvents()

    assert len(spies.prepare_calls) == 1
    assert len(spies.enrich_calls) == 1
    assert len(spies.decision_panel_calls) == 1
    assert len(spies.future_trend_calls) == 1
    assert len(spies.decision_tree_calls) == 1
    assert len(spies.chart_decision_calls) == 1
    assert len(spies.summary_strip_calls) == 1

    _, dp_kwargs = spies.decision_panel_calls[0]
    assert dp_kwargs["decision_stance"] == "aggressive"


def test_demo_replay_renders_single_pass_and_preserves_record_stance(
    window_harness: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DemoReplayer record_ready -> finished renders panels once with authoritative record stance."""
    window = window_harness.window
    spies = window_harness.spies

    window_harness.settings.general.decision_stance = "conservative"
    record = _make_record(decision_stance="aggressive", order_type="不下单")
    demo_path = tmp_path / "2026-10-12_10-30-00_XAUUSD_1h.json"
    demo_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")

    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *_a, **_k: (str(demo_path), "分析记录 (*.json)"),
    )

    _find_action(window, "手动选择记录…").trigger()
    assert len(window_harness.replayers) == 1
    replayer = window_harness.replayers[-1]
    spies.reset()

    replayer.record_ready.emit(record)
    replayer.finished.emit(record.stage2_decision)
    window_harness.app.processEvents()

    assert len(spies.prepare_calls) == 1
    assert len(spies.enrich_calls) == 1
    assert len(spies.decision_panel_calls) == 1
    assert len(spies.future_trend_calls) == 1
    assert len(spies.decision_tree_calls) == 1
    assert len(spies.chart_decision_calls) == 1
    assert len(spies.summary_strip_calls) == 1

    _, dp_kwargs = spies.decision_panel_calls[0]
    assert dp_kwargs["decision_stance"] == "aggressive"


def test_stale_worker_record_ready_is_ignored_after_superseding_run(
    window_harness: Any,
) -> None:
    """A late record_ready from a superseded worker_id must not touch any panel."""
    window = window_harness.window
    spies = window_harness.spies

    # Run 1 starts and completes empty; worker1 remains alive with its old worker_id closure.
    _find_button(window, "提交分析").click()
    assert len(window_harness.workers) == 1
    stale_worker = window_harness.workers[-1]
    stale_worker.finished.emit({})
    window_harness.app.processEvents()

    # Run 2 supersedes run 1 with a new worker_id.
    _find_button(window, "提交分析").click()
    assert len(window_harness.workers) == 2
    active_worker = window_harness.workers[-1]
    spies.reset()

    # Late record_ready from stale worker must be silently dropped.
    stale_record = _make_record(decision_stance="conservative", order_type="限价单")
    stale_worker.record_ready.emit(stale_record)
    window_harness.app.processEvents()

    assert len(spies.prepare_calls) == 0
    assert len(spies.decision_panel_calls) == 0
    assert len(spies.future_trend_calls) == 0
    assert len(spies.decision_tree_calls) == 0
    assert len(spies.chart_decision_calls) == 0

    # Active worker still renders normally (once).
    fresh_record = _make_record(decision_stance="aggressive", order_type="不下单")
    active_worker.record_ready.emit(fresh_record)
    active_worker.finished.emit(fresh_record.stage2_decision)
    window_harness.app.processEvents()

    assert len(spies.prepare_calls) == 1
    assert len(spies.decision_panel_calls) == 1
    _, dp_kwargs = spies.decision_panel_calls[0]
    assert dp_kwargs["decision_stance"] == "aggressive"


def test_cancel_without_record_ready_clears_decision_views_cleanly(
    window_harness: Any,
) -> None:
    """When finished({}) arrives without prior record_ready (e.g. CancelledError), panels clear."""
    window = window_harness.window
    spies = window_harness.spies

    # First run populates decision views.
    _find_button(window, "提交分析").click()
    worker1 = window_harness.workers[-1]
    rec1 = _make_record(decision_stance="balanced", order_type="不下单")
    worker1.record_ready.emit(rec1)
    worker1.finished.emit(rec1.stage2_decision)
    window_harness.app.processEvents()

    # Second run cancels without emitting record_ready.
    _find_button(window, "提交分析").click()
    worker2 = window_harness.workers[-1]
    spies.reset()

    worker2.finished.emit({})
    window_harness.app.processEvents()

    assert len(spies.prepare_calls) == 0
    assert len(spies.decision_panel_calls) == 0
    assert spies.chart_clear_overlay_calls == 1
    assert spies.chart_clear_sr_calls == 1
    assert spies.decision_panel_clear_calls == 1
    assert spies.future_trend_clear_calls == 1
    assert spies.decision_tree_clear_calls == 1
    assert spies.summary_strip_reset_calls == 1


def test_order_opportunity_delegates_to_run_post_order_followup_without_double_render(
    window_harness: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Order opportunity triggers run_post_order_followup with authoritative stance, still single-pass."""
    from pa_agent.gui import order_opportunity, post_order_followup

    monkeypatch.chdir(tmp_path)
    window = window_harness.window
    spies = window_harness.spies

    window_harness.settings.general.alert_on_order_opportunity = True
    window_harness.settings.general.decision_stance = "conservative"

    monkeypatch.setattr(order_opportunity, "play_order_alert_sound", lambda: False)
    monkeypatch.setattr(order_opportunity, "show_order_opportunity_alert", lambda *_a, **_k: None)

    followup_done = threading.Event()
    followup_calls: list[dict[str, Any]] = []

    def spy_followup(**kwargs: Any) -> TradeRecordResult:
        followup_calls.append(kwargs)
        followup_done.set()
        return TradeRecordResult()

    monkeypatch.setattr(post_order_followup, "run_post_order_followup", spy_followup)

    record = _make_record(
        symbol="BTCUSDT",
        timeframe="15m",
        decision_stance="aggressive",
        order_type="限价单",
    )

    _find_button(window, "提交分析").click()
    worker = window_harness.workers[-1]
    spies.reset()

    worker.record_ready.emit(record)
    worker.finished.emit(record.stage2_decision)
    window_harness.app.processEvents()

    assert followup_done.wait(timeout=3.0), "Post-order followup daemon thread did not run"
    assert len(followup_calls) == 1
    call_kw = followup_calls[0]
    assert call_kw["decision_stance"] == "aggressive"
    assert call_kw["symbol"] == "BTCUSDT"
    assert call_kw["timeframe"] == "15m"
    assert call_kw["stage1_diagnosis"] == record.stage1_diagnosis
    assert call_kw["stage2_full"] == record.stage2_decision
    assert call_kw["settings"] is window_harness.settings

    # Still single-pass rendered!
    assert len(spies.prepare_calls) == 1
    assert len(spies.decision_panel_calls) == 1
    assert len(spies.chart_decision_calls) == 1


def test_exception_record_uses_presenter_bundle_and_clears_views_without_double_work(
    window_harness: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exception record shows the presenter debug bundle once and clears stale decision views."""
    window = window_harness.window
    spies = window_harness.spies

    dialogs: list[dict[str, Any]] = []
    monkeypatch.setattr(
        main_window,
        "show_validation_debug_dialog",
        lambda _parent, **kwargs: dialogs.append(kwargs),
    )

    exc_info = {
        "stage": "stage2",
        "type": "validation_error",
        "category": "schema",
        "message": "missing decision field",
        "raw_text": '{"broken": true}',
    }
    record = _make_record(with_decision=False, exception=exc_info)

    _find_button(window, "提交分析").click()
    worker = window_harness.workers[-1]
    spies.reset()

    worker.record_ready.emit(record)
    worker.finished.emit({})
    window_harness.app.processEvents()

    assert len(dialogs) == 1
    expected_bundle = analysis_presenter.build_exception_debug_bundle(exc_info, record=record)
    assert dialogs[0]["body"] == expected_bundle
    assert len(spies.decision_panel_calls) == 0
    assert spies.decision_panel_clear_calls == 1
    assert spies.chart_clear_overlay_calls == 1


def test_main_window_ast_has_no_trade_records_dir_or_png_glob_and_delegates() -> None:
    """Guardrail: main_window.py delegates to presenter/followup with zero _TRADE_RECORDS_DIR/glob."""
    mw_path = Path(__file__).resolve().parents[2] / "pa_agent" / "gui" / "main_window.py"
    source = mw_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(mw_path))

    referenced_names: set[str] = set()
    defined_funcs: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            defined_funcs.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "_TRADE_RECORDS_DIR"
                referenced_names.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                assert alias.name != "_TRADE_RECORDS_DIR", "Forbidden _TRADE_RECORDS_DIR import"
                referenced_names.add(alias.name)
        elif isinstance(node, ast.Name):
            assert node.id != "_TRADE_RECORDS_DIR", "Forbidden _TRADE_RECORDS_DIR reference"
            referenced_names.add(node.id)
        elif isinstance(node, ast.Attribute):
            assert node.attr != "_TRADE_RECORDS_DIR", "Forbidden _TRADE_RECORDS_DIR attribute"
            referenced_names.add(node.attr)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr != "glob", "Forbidden .glob() call in main_window.py"

    assert "_best_probability_key" not in defined_funcs
    assert "project_analysis_result" in referenced_names
    assert "build_exception_debug_bundle" in referenced_names
    assert "run_post_order_followup" in referenced_names

    # Single source of truth: no duplicated truncation keywords or call-error title logic in main_window.py
    assert "思考占满输出额度" not in source
    assert "正文 content 为空" not in source
    assert "format_call_error_dialog" not in referenced_names

    from pa_agent.ai import provider_errors

    assert callable(getattr(provider_errors, "detect_truncation_hint", None))


def test_main_window_consumes_projected_trace_kwargs_and_decision_inner(
    window_harness: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MainWindow passes projection.decision_trace_kwargs and projection.decision_inner to decision tree binding."""
    from dataclasses import replace

    from pa_agent.gui.ai_sidebar import AISidebar
    from pa_agent.gui.decision_flow_viz import DecisionFlowVizPanel

    window = window_harness.window
    spies = window_harness.spies

    # Raw stage2_decision claims "限价单", whereas projected decision_inner was normalized to "不下单".
    window_harness.settings.general.alert_on_order_opportunity = True
    record = _make_record(decision_stance="balanced", order_type="限价单")

    sentinel_trace_kwargs = {
        "gate_trace": [{"node_id": "0.1", "answer": "是", "reason": "projected-sentinel"}],
        "decision_trace": [{"node_id": "3.1", "answer": "否", "reason": "projected-wait"}],
        "terminal": {"node_id": "3.1", "outcome": "wait", "label": "观望"},
        "gate_result": "proceed",
        "gate_shortcircuited": False,
    }
    projected_wait_inner = {
        "order_type": "不下单",
        "reasoning": "投影后的不下单决策",
    }

    real_project = analysis_presenter.project_analysis_result

    def custom_project(*args: Any, **kwargs: Any) -> Any:
        proj = real_project(*args, **kwargs)
        return replace(
            proj,
            decision_trace_kwargs=sentinel_trace_kwargs,
            decision_inner=projected_wait_inner,
        )

    monkeypatch.setattr(main_window, "project_analysis_result", custom_project)

    # Make flow_viz report a valid path + auto-play enabled, and spy on public AISidebar.focus_decision_flow_viz.
    monkeypatch.setattr(DecisionFlowVizPanel, "set_trace", lambda *_a, **_k: True)
    monkeypatch.setattr(DecisionFlowVizPanel, "should_auto_play_after_load", lambda _self: True)
    monkeypatch.setattr(DecisionFlowVizPanel, "play_path", lambda _self: None)
    focus_flow_calls = 0
    orig_focus_flow = AISidebar.focus_decision_flow_viz

    def spy_focus_flow(sidebar_self: AISidebar) -> None:
        nonlocal focus_flow_calls
        focus_flow_calls += 1
        orig_focus_flow(sidebar_self)

    monkeypatch.setattr(AISidebar, "focus_decision_flow_viz", spy_focus_flow)

    _find_button(window, "提交分析").click()
    worker = window_harness.workers[-1]
    spies.reset()

    worker.record_ready.emit(record)
    worker.finished.emit(record.stage2_decision)
    window_harness.app.processEvents()

    assert len(spies.decision_tree_calls) == 1
    _, tree_kwargs = spies.decision_tree_calls[0]
    assert tree_kwargs == sentinel_trace_kwargs

    # Because projection.decision_inner is "不下单" (not raw stage2 "限价单"),
    # flow-viz auto-play was NOT skipped on record_ready.
    assert focus_flow_calls == 1


def test_demo_replay_triggers_flow_playback_on_finished_not_record_ready(
    window_harness: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Demo replay defers forced decision-flow playback until finished, never on record_ready."""
    from pa_agent.gui.ai_sidebar import AISidebar
    from pa_agent.gui.decision_flow_viz import DecisionFlowVizPanel

    window = window_harness.window
    spies = window_harness.spies

    record = _make_record(decision_stance="balanced", order_type="不下单")
    demo_path = tmp_path / "2026-10-12_10-30-00_XAUUSD_1h.json"
    demo_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")

    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *_a, **_k: (str(demo_path), "分析记录 (*.json)"),
    )
    # Disable auto-play so ONLY force_play=True can focus the decision-flow tab.
    monkeypatch.setattr(DecisionFlowVizPanel, "set_trace", lambda *_a, **_k: True)
    monkeypatch.setattr(DecisionFlowVizPanel, "should_auto_play_after_load", lambda _self: False)
    monkeypatch.setattr(DecisionFlowVizPanel, "play_path", lambda _self: None)

    focus_flow_calls = 0
    orig_focus_flow = AISidebar.focus_decision_flow_viz

    def spy_focus_flow(sidebar_self: AISidebar) -> None:
        nonlocal focus_flow_calls
        focus_flow_calls += 1
        orig_focus_flow(sidebar_self)

    monkeypatch.setattr(AISidebar, "focus_decision_flow_viz", spy_focus_flow)

    _find_action(window, "手动选择记录…").trigger()
    assert len(window_harness.replayers) == 1
    replayer = window_harness.replayers[-1]
    spies.reset()

    # Step 1: record_ready renders panels once, but does NOT start flow playback.
    replayer.record_ready.emit(record)
    window_harness.app.processEvents()

    assert len(spies.decision_panel_calls) == 1
    assert focus_flow_calls == 0

    # Step 2: finished triggers forced flow playback (force_play=True) without re-rendering.
    replayer.finished.emit(record.stage2_decision)
    window_harness.app.processEvents()

    assert focus_flow_calls == 1
    assert len(spies.decision_panel_calls) == 1
    assert len(spies.prepare_calls) == 1


def test_standalone_finished_renders_once_and_subsequent_empty_finished_clears_without_replaying_side_effects(
    window_harness: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Standalone finished(decision) projects & renders once; a later finished({}) clears views without replaying stale side effects."""
    from pa_agent.gui import order_opportunity, post_order_followup

    window = window_harness.window
    spies = window_harness.spies

    # Part A: standalone finished(decision) without preceding record_ready projects and renders once.
    record_standalone = _make_record(decision_stance="balanced", order_type="不下单")
    _find_button(window, "提交分析").click()
    worker_a = window_harness.workers[-1]
    spies.reset()

    worker_a.finished.emit(record_standalone.stage2_decision)
    window_harness.app.processEvents()

    assert len(spies.prepare_calls) == 1
    assert len(spies.decision_panel_calls) == 1
    assert len(spies.future_trend_calls) == 1
    assert len(spies.decision_tree_calls) == 1
    assert len(spies.chart_decision_calls) == 1
    assert len(spies.summary_strip_calls) == 1

    # Part B: completed record_ready -> finished run with order opportunity, followed by finished({}).
    window_harness.settings.general.alert_on_order_opportunity = True
    alert_calls: list[dict[str, Any]] = []
    followup_calls: list[dict[str, Any]] = []

    monkeypatch.setattr(order_opportunity, "play_order_alert_sound", lambda: False)
    monkeypatch.setattr(
        order_opportunity,
        "show_order_opportunity_alert",
        lambda _parent, decision: alert_calls.append(decision),
    )
    monkeypatch.setattr(
        post_order_followup,
        "run_post_order_followup",
        lambda **kwargs: (followup_calls.append(kwargs), TradeRecordResult())[1],
    )

    order_record = _make_record(decision_stance="aggressive", order_type="限价单")
    _find_button(window, "提交分析").click()
    worker_b = window_harness.workers[-1]
    spies.reset()

    worker_b.record_ready.emit(order_record)
    worker_b.finished.emit(order_record.stage2_decision)
    window_harness.app.processEvents()

    assert len(alert_calls) == 1

    # Now emit an empty finished({}) after the run already completed:
    # must clear views and MUST NOT replay the stale cached projection's alert/followup side effects.
    spies.reset()
    worker_b.finished.emit({})
    window_harness.app.processEvents()

    assert len(alert_calls) == 1
    assert spies.decision_panel_clear_calls == 1
    assert spies.chart_clear_overlay_calls == 1
    assert spies.chart_clear_sr_calls == 1
    assert spies.future_trend_clear_calls == 1
    assert spies.decision_tree_clear_calls == 1
    assert spies.summary_strip_reset_calls == 1


def test_error_before_render_in_record_ready_leaves_rendered_flag_false(
    window_harness: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If an error occurs in record_ready before decision views render, finished does not treat views as rendered."""
    from pa_agent.gui.prompt_files_panel import PromptFilesPanel

    window = window_harness.window
    spies = window_harness.spies

    record = _make_record(decision_stance="balanced", order_type="不下单")

    # Fail inside record_ready right before decision views are rendered.
    monkeypatch.setattr(
        PromptFilesPanel,
        "set_latest_run",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom before render")),
    )

    _find_button(window, "提交分析").click()
    worker = window_harness.workers[-1]
    spies.reset()

    worker.record_ready.emit(record)
    window_harness.app.processEvents()

    # Decision views did not render because record_ready aborted early.
    assert len(spies.decision_panel_calls) == 0

    # Because rendered flag stayed False, finished(decision) falls back to rendering views cleanly.
    worker.finished.emit(record.stage2_decision)
    window_harness.app.processEvents()

    assert len(spies.decision_panel_calls) == 1
    assert len(spies.future_trend_calls) == 1
    assert len(spies.decision_tree_calls) == 1
    assert len(spies.chart_decision_calls) == 1


def test_truncation_exception_record_prompts_help_dialog_once_and_deduplicates(
    window_harness: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Truncation exception record uses presenter's truncation_key to prompt help dialog and deduplicates repeats."""
    window = window_harness.window

    monkeypatch.setattr(main_window, "show_validation_debug_dialog", lambda *_a, **_k: None)

    shown_infos: list[tuple[str, str]] = []

    def spy_exec(box_self: QMessageBox) -> QMessageBox.StandardButton:
        shown_infos.append((box_self.text(), box_self.informativeText()))
        return QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QMessageBox, "exec", spy_exec)

    exc_info = {
        "stage": "stage2",
        "type": "validation_error",
        "category": "a",
        "message": "思考占满输出额度，正文被截断",
    }
    record = _make_record(with_decision=False, exception=exc_info)

    # First run shows the truncation help dialog once.
    _find_button(window, "提交分析").click()
    worker1 = window_harness.workers[-1]
    worker1.record_ready.emit(record)
    worker1.finished.emit({})
    window_harness.app.processEvents()

    assert len(shown_infos) == 1
    assert "被截断" in shown_infos[0][0]
    assert "思考占满输出额度，正文被截断" in shown_infos[0][1]

    # Second run with the identical truncation message deduplicates the popup.
    _find_button(window, "提交分析").click()
    worker2 = window_harness.workers[-1]
    worker2.record_ready.emit(record)
    worker2.finished.emit({})
    window_harness.app.processEvents()

    assert len(shown_infos) == 1

