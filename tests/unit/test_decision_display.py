import copy

from pa_agent.ai import decision_display
from pa_agent.gui.stage2_payload import prepare_stage2_for_ui
from pa_agent.util.trade_metrics import validate_take_profit_2_geometry


def test_tp2_geometry_is_always_strict_without_allow_single_target():
    import inspect
    from pa_agent.util.trade_metrics import validate_order_trade_metrics

    assert "allow_single_target" not in inspect.signature(validate_take_profit_2_geometry).parameters
    assert "allow_single_target" not in inspect.signature(validate_order_trade_metrics).parameters

    same_tp = {
        "order_direction": "做多",
        "entry_price": 100,
        "stop_loss_price": 98,
        "take_profit_price": 104,
        "take_profit_price_2": 104,
        "target_2_source": "same_as_target_1_compatibility",
    }
    assert validate_take_profit_2_geometry(same_tp)

    missing_tp2 = {
        "order_direction": "做多",
        "entry_price": 100,
        "stop_loss_price": 98,
        "take_profit_price": 104,
    }
    assert validate_take_profit_2_geometry(missing_tp2)
    assert "take_profit_price_2" not in missing_tp2
    assert "target_2_source" not in missing_tp2


def test_decision_display_has_no_lite_reconcile_or_min_rr_helpers():
    assert not hasattr(decision_display, "ensure_min_rr")
    assert not hasattr(decision_display, "reconcile_lite_decision")


def test_prepare_stage2_for_ui_does_not_lift_legacy_lite_target():
    legacy = {
        "trace_source": "local_rules",
        "decision": {
            "order_type": "限价单",
            "order_direction": "做多",
            "entry_price": 4048.7,
            "stop_loss_price": 4045.4,
            "take_profit_price": 4050.0,
            "take_profit_price_2": None,
            "reasoning": "历史记录原文",
        },
    }
    before = copy.deepcopy(legacy)
    shown = prepare_stage2_for_ui(legacy)
    assert shown["order_type"] == "限价单"
    assert shown["take_profit_price"] == 4050.0
    assert legacy == before


def test_old_record_ui_fixed_without_modifying_original_or_inventing_cause():
    original = {"trace_source": "local_rules", "decision": {"order_type": "不下单", "reasoning": "突破单做多，以当前收盘价作为入场价"}}
    before = copy.deepcopy(original)
    shown = prepare_stage2_for_ui(original)
    assert shown["order_type"] == "不下单"
    assert "突破单做多" not in shown["reasoning"]
    assert "未保留具体调整原因" in shown["reasoning"]
    assert shown["model_decision"]["reasoning"] == before["decision"]["reasoning"]
    assert original == before


_REAL_REFUSAL = (
    "周期为趋势型交易区间且偏空，价格已接近下沿支撑（收盘分位0.30），追空空间有限；"
    "唯一顺势方案是等反弹至上方阻力3877.57做空限价，但程序自动外扩止损后风险约2.59点，"
    "超过区间宽度10%（1.7755点），按§10.2判止损过大，放弃入场，等待价格反弹至阻力位或结构变化。"
)


def test_readable_refusal_reason_is_kept_verbatim():
    """A text that already explains the refusal must not be replaced."""
    original = {"decision": {"order_type": "不下单", "reasoning": _REAL_REFUSAL}}
    shown = prepare_stage2_for_ui(copy.deepcopy(original))
    assert shown["reasoning"] == _REAL_REFUSAL
    assert "未保留具体调整原因" not in shown["reasoning"]
    assert "止损过大" in shown["reasoning"]
    assert not shown.get("decision_adjustment")


def test_refusal_with_contradiction_wording_is_kept():
    text = (
        "价格位于区间下部，靠下边界；按§6.3 方向偏空时在下边界不做多。但做空止损仅 0.001 点，"
        "属噪音内止损无意义；若放到更远结构位则超过失效位，逻辑矛盾。因此当前无合理三价方案，等待价格反弹。"
    )
    original = {"decision": {"order_type": "不下单", "reasoning": text}}
    shown = prepare_stage2_for_ui(copy.deepcopy(original))
    assert shown["reasoning"] == text


def test_equation_failed_refusal_is_kept_verbatim():
    """真实记录（2026-11-02 300006 日线）：方程不通过+无合格方案+选择等待，必须保留原文。

    这段文字含「限价做多 / 止损 / 入场」等入场计划用语，旧的白名单没收录
    「不通过 / 无合格 / 选择等待」，结果整段被兜底句覆盖，用户看不到真原因。
    """
    text = (
        "当前处于宽通道上沿附近（收盘位置分位0.86），且已出现买进高潮后的衰竭组合。"
        "阶段一明确提示禁止在当前位置追多；做空又被direction=bullish禁止。"
        "若等回调到支撑9.42再限价做多，止损需放在8.18（K4低点下方），风险1.24，"
        "而最近阻力10.66仅给出1.24回报，RR=1.0，胜率估计约45%，交易者方程不通过。"
        "综上无合格入场方案，选择等待。"
    )
    original = {"decision": {"order_type": "不下单", "reasoning": text}}
    shown = prepare_stage2_for_ui(copy.deepcopy(original))
    assert shown["reasoning"] == text
    assert "未保留具体调整原因" not in shown["reasoning"]


def test_pure_entry_instruction_still_gets_placeholder():
    """真正的旧记录（纯入场计划、无任何拒绝理由）仍应被兜底句替换。"""
    text = (
        "下跌常规通道，回撤约48%至K2高点4088.78，计划型限价做空，顺AIS主方向。"
        "止损设于上方阻力4092.16上方，TP1取近端支撑4084.28，TP2取前低4080.84。交易者方程通过。"
    )
    original = {"decision": {"order_type": "不下单", "reasoning": text}}
    shown = prepare_stage2_for_ui(copy.deepcopy(original))
    assert "该历史记录未保留具体调整原因" in shown["reasoning"]


def test_decision_panel_renders_legacy_local_rules_record_without_lite_bypass():
    from PyQt6.QtWidgets import QApplication
    from pa_agent.gui.decision_panel import DecisionPanel

    app = QApplication.instance() or QApplication([])
    panel = DecisionPanel()
    # Legacy no-order record renders without crashing
    panel.set_decision({
        "trace_source": "local_rules",
        "order_type": "不下单",
        "reasoning": "当前不下单，等待确认。",
        "diagnosis_confidence": 50,
        "trade_confidence": 50,
    })
    assert panel._conclusion_label.text() == "不下单"

    # Legacy order record still runs RR / trader-equation checks (no lite bypass)
    panel.set_decision({
        "trace_source": "local_rules",
        "order_type": "限价单",
        "order_direction": "做多",
        "entry_price": 100.0,
        "stop_loss_price": 98.0,
        "take_profit_price": 101.0,
        "take_profit_price_2": 102.0,
        "estimated_win_rate": 40,
        "reasoning": "历史记录",
    })
    assert "方程不通过" in panel._rr_inline_label.text()
    assert "#f85149" in panel._rr_inline_label.styleSheet()
    panel.clear()
    panel.close()
    app.processEvents()


def test_future_trend_panel_renders_legacy_local_rules_without_synthesizing_probs():
    from PyQt6.QtWidgets import QApplication
    from pa_agent.gui.future_trend_panel import FutureTrendPanel

    app = QApplication.instance() or QApplication([])
    panel = FutureTrendPanel()
    legacy = {
        "trace_source": "local_rules",
        "next_bar_prediction": {"direction": "bullish", "reasoning": "旧记录下一根"},
        "next_cycle_prediction": {"direction": "bullish", "reasoning": "旧记录周期"},
    }
    before = copy.deepcopy(legacy)
    panel.set_prediction(legacy)
    assert legacy == before
    # No fabricated local_cycle_forecast percentages or lite-only banner
    assert all("%" not in lbl.text() for lbl in panel._chip_labels)
    assert panel._chip_labels[0].text() == "—"
    assert panel._bar_direction_label.text() == "—"
    assert panel._cycle_reasoning_edit.toPlainText() == "旧记录周期"
    panel.clear()
    panel.close()
    app.processEvents()


def test_removed_lite_and_salvage_modules_are_deleted():
    import importlib
    import pytest

    for mod in (
        "pa_agent.ai.lite_contract",
        "pa_agent.ai.lite_output_normalize",
        "pa_agent.ai.json_salvage",
    ):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(mod)


def test_main_window_displays_legacy_lite_record_without_error():
    import json
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from pa_agent.gui.main_window import MainWindow

    record = SimpleNamespace(
        exception=None,
        meta=SimpleNamespace(decision_stance="balanced", timestamp_local_iso="2026-01-01T00:00:00"),
        stage1_diagnosis={
            "cycle_position": "unknown",
            "direction": "bullish",
            "diagnosis_source": "local_compatibility",
            "trace_source": "local_rules",
            "gate_trace": [{"node_id": "0.1", "answer": "是"}],
            "gate_result": "proceed",
        },
        stage1_response={"source": "local_compatibility"},
        stage2_decision={
            "trace_source": "local_rules",
            "analysis_contract": "lite_contract",
            "local_gate_trace": [],
            "diagnosis_summary": {
                "cycle_position": "unknown",
                "direction": "bullish",
                "key_signals": [],
            },
            "next_cycle_prediction": {
                "cycle": "trading_range",
                "direction": "bearish",
                "reasoning": "历史周期预期",
            },
            "decision": {
                "order_type": "不下单",
                "reasoning": "当前不下单，等待确认。",
            },
            "decision_trace": [
                {"node_id": "9.0", "answer": "否", "reason": "观望", "source": "local_rules"}
            ],
            "terminal": {"node_id": "9.0", "outcome": "wait", "label": "观望"},
        },
        stage2_response={},
        usage_total={},
    )

    host = SimpleNamespace(
        _ctx=SimpleNamespace(settings=None, client=None, assembler=None, pending_writer=None, ledger=None),
        _debug_widget=None,
        _prompt_files_panel=None,
        _decision_panel=MagicMock(),
        _future_trend_panel=MagicMock(),
        _stream_panel=MagicMock(),
        _decision_tree_panel=MagicMock(),
        _decision_flow_viz_panel=None,
        _demo_mode=True,
        _confidence_threshold=lambda: 0,
    )
    host._bind_decision_tree = lambda s2, s1: MainWindow._bind_decision_tree(host, s2, s1)

    MainWindow._on_record_ready_impl(host, record)

    # Decision panel gets unpatched diagnosis_summary (no lite cycle/direction override)
    _, dp_kwargs = host._decision_panel.set_decision.call_args
    assert dp_kwargs["diagnosis_summary"]["cycle_position"] == "unknown"
    assert dp_kwargs["diagnosis_summary"]["direction"] == "bullish"

    # Stream panel gets standard JSON rendering for both stages (no lite text formatting)
    stage_calls = host._stream_panel.show_stage_result.call_args_list
    assert len(stage_calls) == 2
    assert json.loads(stage_calls[0].args[1])["diagnosis_source"] == "local_compatibility"
    assert json.loads(stage_calls[1].args[1])["trace_source"] == "local_rules"

    # Decision tree receives stage1 gate_trace directly (no local_gate_trace override)
    _, tree_kwargs = host._decision_tree_panel.set_trace.call_args
    assert tree_kwargs["gate_trace"] == [{"node_id": "0.1", "answer": "是"}]
