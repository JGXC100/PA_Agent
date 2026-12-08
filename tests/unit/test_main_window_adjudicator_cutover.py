"""Tests for MainWindow cutover to Stage Adjudicator and format_exception_diagnostics."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

pytest.importorskip("PyQt6")

from pa_agent.ai.adjudicator import Stage1Request, StageAdjudicator, StageRejected
from pa_agent.ai.router import route_strategy_files
from pa_agent.app_context import AppContext
from pa_agent.config.settings import ValidationSettings
from pa_agent.gui.main_window import MainWindow
from pa_agent.orchestrator.two_stage import TwoStageOrchestrator
from tests.fixtures.ai_payloads import VALID_STAGE1


def _minimal_ctx() -> AppContext:
    ctx = AppContext()
    ctx.pending_writer = MagicMock()
    ctx.data_source = MagicMock()
    return ctx


def test_failure_dialog_formats_structured_and_legacy_diagnostics(qtbot) -> None:
    """MainWindow failure dialog uses format_exception_diagnostics for new and legacy records."""
    window = MainWindow(ctx=_minimal_ctx())
    qtbot.addWidget(window)

    # 1. New structured StageRejected with missing field only (invalid_fields == [])
    missing_payload = {k: v for k, v in VALID_STAGE1.items() if k != "cycle_position"}
    import json

    outcome = StageAdjudicator(ValidationSettings(retry_enabled=False)).adjudicate(
        json.dumps(missing_payload, ensure_ascii=False),
        Stage1Request(),
    )
    assert isinstance(outcome, StageRejected)
    structured_exc = outcome.to_record_exception()
    assert structured_exc["invalid_fields"] == []

    bundle_new = window._build_exception_debug_bundle(structured_exc)
    assert "规则摘要" in bundle_new
    assert "缺少字段: cycle_position" in bundle_new

    # 2. Legacy prefix-encoded record lacking `diagnostics`
    legacy_exc = {
        "type": "validation_error",
        "stage": "stage2",
        "category": "c",
        "message": "validation failed",
        "missing_fields": ["decision.entry_price"],
        "invalid_fields": ["metrics:RR < 1.5", "s2:direction conflict"],
    }
    bundle_legacy = window._build_exception_debug_bundle(legacy_exc)
    assert "规则摘要" in bundle_legacy
    assert "缺少字段: decision.entry_price" in bundle_legacy
    assert "【盈亏比/方程】" in bundle_legacy
    assert "【阶段二】" in bundle_legacy

    # 3. Call error with no diagnostics / invalid_fields / missing_fields -> no rule summary block
    call_exc = {
        "type": "network_error",
        "stage": "stage1",
        "message": "连接超时",
        "error_summary": "timed out",
        "status_code": None,
    }
    bundle_call = window._build_exception_debug_bundle(call_exc)
    assert "规则摘要" not in bundle_call


def test_main_window_builds_orchestrator_with_ctx_adjudicator(qtbot) -> None:
    """MainWindow._build_orchestrator wires ctx.adjudicator into TwoStageOrchestrator."""
    ctx = _minimal_ctx()
    ctx.client = MagicMock()
    ctx.assembler = MagicMock()
    ctx.router = route_strategy_files
    ctx.exp_reader = MagicMock()
    ctx.adjudicator = StageAdjudicator()

    window = MainWindow(ctx=ctx)
    qtbot.addWidget(window)

    orch = window._build_orchestrator()
    assert isinstance(orch, TwoStageOrchestrator)

    ctx.adjudicator = None
    assert window._build_orchestrator() is None
