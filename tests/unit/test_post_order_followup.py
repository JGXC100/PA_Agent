"""Tests for TradeRecordResult and Qt-free post-order followup coordination."""
from __future__ import annotations

import ast
import csv
from dataclasses import FrozenInstanceError
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from pa_agent.data.base import IndicatorBundle, KlineBar, KlineFrame
from pa_agent.notify import feishu_notifier, pushplus_notifier
from pa_agent.records import trade_logger
from pa_agent.records.trade_logger import TradeRecordResult, save_trade_record


def _sample_frame(symbol: str = "XAUUSDm", timeframe: str = "5m") -> KlineFrame:
    bars = (
        KlineBar(
            seq=1,
            ts_open=1_700_000_300.0,
            open=2350.0,
            high=2355.0,
            low=2348.0,
            close=2354.0,
            volume=100.0,
            closed=True,
        ),
        KlineBar(
            seq=2,
            ts_open=1_700_000_000.0,
            open=2346.0,
            high=2351.0,
            low=2345.0,
            close=2350.0,
            volume=90.0,
            closed=True,
        ),
    )
    return KlineFrame(
        symbol=symbol,
        timeframe=timeframe,
        bars=bars,
        indicators=IndicatorBundle(ema20=(2349.0, 2348.0), atr14=(5.0, 5.0)),
        snapshot_ts_local_ms=1_700_000_600_000,
    )


def _sample_decision_inner() -> dict[str, Any]:
    return {
        "order_direction": "做多",
        "order_type": "限价单",
        "entry_price": 2351.0,
        "stop_loss_price": 2346.0,
        "take_profit_price": 2361.0,
        "take_profit_price_2": 2370.0,
        "diagnosis_confidence": "80",
        "trade_confidence": "75",
        "estimated_win_rate": "60%",
        "reasoning": "回调测试 EMA20 后出现多头信号K",
    }


def _sample_stage2_full() -> dict[str, Any]:
    return {
        "decision": _sample_decision_inner(),
        "diagnosis_summary": {
            "cycle_position": "窄幅多头通道",
            "direction": "做多",
            "key_signals": ["H1"],
        },
        "bar_analysis": {},
        "terminal": {"node_id": "T1", "outcome": "order", "label": "限价单"},
        "next_cycle_prediction": {"cycle": "多头通道", "probabilities": {"多头通道": 0.7}},
        "decision_trace": [{"node_id": "N1", "answer": "是"}],
    }


def _install_fake_matplotlib(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_on_savefig: bool = False,
) -> None:
    """Install a lightweight fake matplotlib in sys.modules at the external library seam."""

    class _FakeAxis:
        def __init__(self) -> None:
            self.spines: dict[str, Any] = {}
            self.transAxes = object()
            self.yaxis = SimpleNamespace(
                tick_right=lambda: None,
                set_label_position=lambda _pos: None,
            )

        def set_facecolor(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def plot(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def add_patch(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def text(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def set_xlim(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def tick_params(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def set_title(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def axhline(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def annotate(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def legend(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def grid(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def set_xticks(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    matplotlib_mod = ModuleType("matplotlib")
    matplotlib_mod.use = lambda _backend: None  # type: ignore[attr-defined]
    matplotlib_mod.rcParams = {}  # type: ignore[attr-defined]

    pyplot_mod = ModuleType("matplotlib.pyplot")
    pyplot_mod.subplots = lambda **_kwargs: (object(), _FakeAxis())  # type: ignore[attr-defined]
    pyplot_mod.tight_layout = lambda: None  # type: ignore[attr-defined]
    pyplot_mod.close = lambda _fig: None  # type: ignore[attr-defined]

    def _savefig(path: str, **_kwargs: Any) -> None:
        if fail_on_savefig:
            raise OSError("simulated chart write failure")
        Path(path).write_bytes(b"\x89PNG\r\n\x1a\nfake-chart")

    pyplot_mod.savefig = _savefig  # type: ignore[attr-defined]

    patches_mod = ModuleType("matplotlib.patches")
    patches_mod.FancyBboxPatch = lambda *_args, **_kwargs: object()  # type: ignore[attr-defined]

    lines_mod = ModuleType("matplotlib.lines")
    lines_mod.Line2D = lambda *_args, **_kwargs: object()  # type: ignore[attr-defined]

    font_manager_mod = ModuleType("matplotlib.font_manager")
    font_manager_mod.fontManager = SimpleNamespace(ttflist=[])  # type: ignore[attr-defined]

    matplotlib_mod.pyplot = pyplot_mod  # type: ignore[attr-defined]
    matplotlib_mod.patches = patches_mod  # type: ignore[attr-defined]
    matplotlib_mod.lines = lines_mod  # type: ignore[attr-defined]
    matplotlib_mod.font_manager = font_manager_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "matplotlib", matplotlib_mod)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", pyplot_mod)
    monkeypatch.setitem(sys.modules, "matplotlib.patches", patches_mod)
    monkeypatch.setitem(sys.modules, "matplotlib.lines", lines_mod)
    monkeypatch.setitem(sys.modules, "matplotlib.font_manager", font_manager_mod)


def test_save_trade_record_returns_frozen_paths_when_chart_renders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    _install_fake_matplotlib(monkeypatch)

    result = save_trade_record(
        decision_inner=_sample_decision_inner(),
        stage2_full=_sample_stage2_full(),
        stage1_diagnosis={"direction": "做多"},
        frame=_sample_frame(),
        meta_symbol="XAUUSDm",
        meta_timeframe="5m",
        decision_stance="neutral",
        model_name="gpt-5",
    )

    assert isinstance(result, TradeRecordResult)
    with pytest.raises(FrozenInstanceError):
        result.csv_path = None  # type: ignore[misc]

    assert result.csv_path is not None
    assert result.chart_image_path is not None
    assert result.csv_path.exists()
    assert result.chart_image_path.exists()
    assert result.csv_path.resolve() == (tmp_path / "trade_records" / "XAUUSDm_5m.csv").resolve()
    assert result.chart_image_path.resolve().parent == (tmp_path / "trade_records").resolve()
    assert result.chart_image_path.suffix == ".png"

    with open(result.csv_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["chart_image"] == result.chart_image_path.name


def test_save_trade_record_returns_none_chart_when_frame_missing_despite_old_png(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    records_dir = tmp_path / "trade_records"
    records_dir.mkdir(parents=True)
    old_png = records_dir / "XAUUSDm_5m_20250101_000000.png"
    old_png.write_bytes(b"stale-png")

    result = save_trade_record(
        decision_inner=_sample_decision_inner(),
        stage2_full=_sample_stage2_full(),
        stage1_diagnosis=None,
        frame=None,
        meta_symbol="XAUUSDm",
        meta_timeframe="5m",
        decision_stance="neutral",
        model_name="gpt-5",
    )

    assert result.csv_path is not None
    assert result.csv_path.exists()
    assert result.chart_image_path is None
    assert old_png.exists()


def test_save_trade_record_returns_none_chart_when_render_fails_despite_old_png(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    _install_fake_matplotlib(monkeypatch, fail_on_savefig=True)
    records_dir = tmp_path / "trade_records"
    records_dir.mkdir(parents=True)
    old_png = records_dir / "XAUUSDm_5m_20250101_000000.png"
    old_png.write_bytes(b"stale-png")

    result = save_trade_record(
        decision_inner=_sample_decision_inner(),
        stage2_full=_sample_stage2_full(),
        stage1_diagnosis=None,
        frame=_sample_frame(),
        meta_symbol="XAUUSDm",
        meta_timeframe="5m",
        decision_stance="neutral",
        model_name="gpt-5",
    )

    assert result.csv_path is not None
    assert result.csv_path.exists()
    assert result.chart_image_path is None


def test_save_trade_record_returns_empty_result_on_error_without_raising(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    # Place a regular file where trade_records/ directory would be created so mkdir fails.
    (tmp_path / "trade_records").write_text("not a directory", encoding="utf-8")

    result = save_trade_record(
        decision_inner=_sample_decision_inner(),
        stage2_full=_sample_stage2_full(),
        stage1_diagnosis=None,
        frame=None,
        meta_symbol="XAUUSDm",
        meta_timeframe="5m",
        decision_stance="neutral",
        model_name="gpt-5",
    )

    assert result == TradeRecordResult(csv_path=None, chart_image_path=None)


def test_post_order_followup_module_is_qt_free_and_glob_free() -> None:
    module_path = Path(__file__).resolve().parents[2] / "pa_agent" / "gui" / "post_order_followup.py"
    source = module_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(module_path))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("PyQt6"), f"Forbidden PyQt6 import: {alias.name}"
                assert alias.name != "_TRADE_RECORDS_DIR"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("PyQt6"), f"Forbidden PyQt6 import from: {mod}"
            for alias in node.names:
                assert not alias.name.startswith("PyQt6"), f"Forbidden PyQt6 import: {alias.name}"
                assert alias.name != "_TRADE_RECORDS_DIR", "Forbidden _TRADE_RECORDS_DIR import"
        elif isinstance(node, ast.Name):
            assert node.id != "_TRADE_RECORDS_DIR", "Forbidden _TRADE_RECORDS_DIR reference"
        elif isinstance(node, ast.Attribute):
            assert node.attr != "_TRADE_RECORDS_DIR", "Forbidden _TRADE_RECORDS_DIR attribute"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr != "glob", "Forbidden .glob() call in post_order_followup.py"


def test_run_post_order_followup_forwards_rendered_chart_to_feishu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pa_agent.gui.post_order_followup import run_post_order_followup

    monkeypatch.chdir(tmp_path)
    _install_fake_matplotlib(monkeypatch)

    feishu_calls: list[dict[str, Any]] = []
    pushplus_calls: list[dict[str, Any]] = []

    monkeypatch.setattr(
        feishu_notifier,
        "send_order_signal",
        lambda **kwargs: feishu_calls.append(kwargs) or True,
    )
    monkeypatch.setattr(pushplus_notifier, "pushplus_is_active", lambda _settings: False)
    monkeypatch.setattr(
        pushplus_notifier,
        "send_order_signal",
        lambda **kwargs: pushplus_calls.append(kwargs) or True,
    )

    settings = SimpleNamespace(general=SimpleNamespace(structure_flip_cooldown_bars=5))
    decision_inner = _sample_decision_inner()
    stage2_full = _sample_stage2_full()

    saved = run_post_order_followup(
        decision_inner=decision_inner,
        stage2_full=stage2_full,
        stage1_diagnosis={"direction": "做多"},
        frame=_sample_frame(),
        symbol="XAUUSDm",
        timeframe="5m",
        decision_stance="neutral",
        model_name="gpt-5",
        settings=settings,
    )

    assert saved.csv_path is not None and saved.csv_path.exists()
    assert saved.chart_image_path is not None and saved.chart_image_path.exists()
    assert len(feishu_calls) == 1
    assert feishu_calls[0]["chart_image_path"] == saved.chart_image_path
    assert feishu_calls[0]["symbol"] == "XAUUSDm"
    assert feishu_calls[0]["timeframe"] == "5m"
    assert feishu_calls[0]["decision_inner"] is decision_inner
    assert feishu_calls[0]["stage2_full"] is stage2_full
    assert feishu_calls[0]["settings"] is settings
    assert pushplus_calls == []


def test_run_post_order_followup_never_attaches_stale_png_when_frame_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pa_agent.gui.post_order_followup import run_post_order_followup

    monkeypatch.chdir(tmp_path)
    records_dir = tmp_path / "trade_records"
    records_dir.mkdir(parents=True)
    stale_png = records_dir / "XAUUSDm_5m_20250101_000000.png"
    stale_png.write_bytes(b"stale-png")

    feishu_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        feishu_notifier,
        "send_order_signal",
        lambda **kwargs: feishu_calls.append(kwargs) or True,
    )
    monkeypatch.setattr(pushplus_notifier, "pushplus_is_active", lambda _settings: False)

    saved = run_post_order_followup(
        decision_inner=_sample_decision_inner(),
        stage2_full=_sample_stage2_full(),
        stage1_diagnosis=None,
        frame=None,
        symbol="XAUUSDm",
        timeframe="5m",
        decision_stance="neutral",
        model_name="gpt-5",
        settings=None,
    )

    assert saved.csv_path is not None and saved.csv_path.exists()
    assert saved.chart_image_path is None
    assert len(feishu_calls) == 1
    assert feishu_calls[0]["chart_image_path"] is None
    assert stale_png.exists()


def test_run_post_order_followup_never_attaches_stale_png_when_chart_render_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pa_agent.gui.post_order_followup import run_post_order_followup

    monkeypatch.chdir(tmp_path)
    _install_fake_matplotlib(monkeypatch, fail_on_savefig=True)
    records_dir = tmp_path / "trade_records"
    records_dir.mkdir(parents=True)
    stale_png = records_dir / "XAUUSDm_5m_20250101_000000.png"
    stale_png.write_bytes(b"stale-png")

    feishu_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        feishu_notifier,
        "send_order_signal",
        lambda **kwargs: feishu_calls.append(kwargs) or True,
    )
    monkeypatch.setattr(pushplus_notifier, "pushplus_is_active", lambda _settings: False)

    saved = run_post_order_followup(
        decision_inner=_sample_decision_inner(),
        stage2_full=_sample_stage2_full(),
        stage1_diagnosis=None,
        frame=_sample_frame(),
        symbol="XAUUSDm",
        timeframe="5m",
        decision_stance="neutral",
        model_name="gpt-5",
        settings=None,
    )

    assert saved.csv_path is not None and saved.csv_path.exists()
    assert saved.chart_image_path is None
    assert len(feishu_calls) == 1
    assert feishu_calls[0]["chart_image_path"] is None


def test_run_post_order_followup_isolates_save_trade_record_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pa_agent.gui.post_order_followup import run_post_order_followup

    def _boom(**_kwargs: Any) -> TradeRecordResult:
        raise RuntimeError("unexpected logger crash")

    feishu_calls: list[dict[str, Any]] = []
    pushplus_calls: list[dict[str, Any]] = []

    monkeypatch.setattr(trade_logger, "save_trade_record", _boom)
    monkeypatch.setattr(
        feishu_notifier,
        "send_order_signal",
        lambda **kwargs: feishu_calls.append(kwargs) or True,
    )
    monkeypatch.setattr(pushplus_notifier, "pushplus_is_active", lambda _settings: True)
    monkeypatch.setattr(
        pushplus_notifier,
        "send_order_signal",
        lambda **kwargs: pushplus_calls.append(kwargs) or True,
    )

    settings = SimpleNamespace(general=SimpleNamespace(structure_flip_cooldown_bars=4))
    saved = run_post_order_followup(
        decision_inner=_sample_decision_inner(),
        stage2_full=_sample_stage2_full(),
        stage1_diagnosis=None,
        frame=None,
        symbol="XAUUSDm",
        timeframe="5m",
        decision_stance="neutral",
        model_name="gpt-5",
        settings=settings,
    )

    assert saved == TradeRecordResult()
    assert len(feishu_calls) == 1
    assert feishu_calls[0]["chart_image_path"] is None
    assert len(pushplus_calls) == 1
    assert pushplus_calls[0]["symbol"] == "XAUUSDm"
    assert pushplus_calls[0]["timeframe"] == "5m"
    assert pushplus_calls[0]["settings"] is settings


def test_run_post_order_followup_isolates_notifier_exceptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pa_agent.gui.post_order_followup import run_post_order_followup

    expected = TradeRecordResult(
        csv_path=Path("trade_records/XAUUSDm_5m.csv"),
        chart_image_path=Path("trade_records/XAUUSDm_5m_20260101_120000.png"),
    )
    pushplus_calls: list[dict[str, Any]] = []

    monkeypatch.setattr(trade_logger, "save_trade_record", lambda **_kwargs: expected)

    def _feishu_boom(**_kwargs: Any) -> bool:
        raise RuntimeError("feishu timeout")

    def _pushplus_boom(**kwargs: Any) -> bool:
        pushplus_calls.append(kwargs)
        raise RuntimeError("pushplus timeout")

    monkeypatch.setattr(feishu_notifier, "send_order_signal", _feishu_boom)
    monkeypatch.setattr(pushplus_notifier, "pushplus_is_active", lambda _settings: True)
    monkeypatch.setattr(pushplus_notifier, "send_order_signal", _pushplus_boom)

    saved = run_post_order_followup(
        decision_inner=_sample_decision_inner(),
        stage2_full=_sample_stage2_full(),
        stage1_diagnosis=None,
        frame=None,
        symbol="XAUUSDm",
        timeframe="5m",
        decision_stance="neutral",
        model_name="gpt-5",
        settings=None,
    )

    # Feishu failure did not block PushPlus, and PushPlus failure did not raise.
    assert saved == expected
    assert len(pushplus_calls) == 1


@pytest.mark.parametrize(
    ("settings", "explicit_cooldown", "expected_cooldown"),
    [
        (None, None, 3),
        (SimpleNamespace(general=SimpleNamespace(structure_flip_cooldown_bars=7)), None, 7),
        (SimpleNamespace(general=SimpleNamespace(structure_flip_cooldown_bars=7)), 2, 2),
        (SimpleNamespace(general=SimpleNamespace(structure_flip_cooldown_bars=0)), None, 3),
        (SimpleNamespace(general=SimpleNamespace(structure_flip_cooldown_bars=7)), 0, 0),
    ],
)
def test_run_post_order_followup_resolves_structure_flip_cooldown_bars(
    monkeypatch: pytest.MonkeyPatch,
    settings: Any,
    explicit_cooldown: int | None,
    expected_cooldown: int,
) -> None:
    from pa_agent.gui.post_order_followup import run_post_order_followup

    recorded: list[dict[str, Any]] = []
    monkeypatch.setattr(
        trade_logger,
        "save_trade_record",
        lambda **kwargs: recorded.append(kwargs) or TradeRecordResult(),
    )
    monkeypatch.setattr(feishu_notifier, "send_order_signal", lambda **_kwargs: True)
    monkeypatch.setattr(pushplus_notifier, "pushplus_is_active", lambda _s: False)

    run_post_order_followup(
        decision_inner=_sample_decision_inner(),
        stage2_full=_sample_stage2_full(),
        stage1_diagnosis=None,
        frame=None,
        symbol="XAUUSDm",
        timeframe="5m",
        decision_stance="neutral",
        model_name="gpt-5",
        settings=settings,
        structure_flip_cooldown_bars=explicit_cooldown,
    )

    assert len(recorded) == 1
    assert recorded[0]["structure_flip_cooldown_bars"] == expected_cooldown
