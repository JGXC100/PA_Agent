"""Tests for MainWindow & AppContext cutover to Stage Adjudicator public seams."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from pa_agent.ai.adjudicator import (
    Stage1Request,
    StageAdjudicator,
    StageRejected,
    format_exception_diagnostics,
)
from pa_agent.ai.router import route_strategy_files
from pa_agent.app_context import AppContext
from pa_agent.config.settings import Settings, ValidationSettings
from pa_agent.orchestrator.two_stage import TwoStageOrchestrator
from tests.fixtures.ai_payloads import VALID_STAGE1

_MAIN_WINDOW_PATH = Path(__file__).resolve().parents[2] / "pa_agent" / "gui" / "main_window.py"
_PRESENTER_PATH = Path(__file__).resolve().parents[2] / "pa_agent" / "gui" / "analysis_presenter.py"


def test_structured_and_legacy_exception_diagnostics_via_public_seam() -> None:
    """format_exception_diagnostics formats both structured StageRejected and legacy records."""
    # 1. New structured StageRejected with missing field only (invalid_fields == [])
    missing_payload = {k: v for k, v in VALID_STAGE1.items() if k != "cycle_position"}
    outcome = StageAdjudicator(ValidationSettings(retry_enabled=False)).adjudicate(
        json.dumps(missing_payload, ensure_ascii=False),
        Stage1Request(),
    )
    assert isinstance(outcome, StageRejected)
    structured_exc = outcome.to_record_exception()
    assert structured_exc["invalid_fields"] == []

    summary_new = format_exception_diagnostics(structured_exc)
    assert "缺少字段: cycle_position" in summary_new

    # 2. Legacy prefix-encoded record lacking `diagnostics`
    legacy_exc = {
        "type": "validation_error",
        "stage": "stage2",
        "category": "c",
        "message": "validation failed",
        "missing_fields": ["decision.entry_price"],
        "invalid_fields": ["metrics:RR < 1.5", "s2:direction conflict"],
    }
    summary_legacy = format_exception_diagnostics(legacy_exc)
    assert "缺少字段: decision.entry_price" in summary_legacy
    assert "【盈亏比/方程】" in summary_legacy
    assert "【阶段二】" in summary_legacy

    # 3. Call error with no diagnostics / invalid_fields / missing_fields -> empty rule summary
    call_exc = {
        "type": "network_error",
        "stage": "stage1",
        "message": "连接超时",
        "error_summary": "timed out",
        "status_code": None,
    }
    assert format_exception_diagnostics(call_exc) == ""


def test_app_context_bootstrap_wires_adjudicator_and_two_stage_orchestrator(tmp_path: Path) -> None:
    """AppContext.bootstrap creates a StageAdjudicator that plugs cleanly into TwoStageOrchestrator."""
    settings = Settings()
    fake_source = MagicMock()

    with (
        patch("pa_agent.config.settings.load_settings", return_value=settings),
        patch("pa_agent.util.logging.configure_logging"),
        patch("pa_agent.data.factory.create_data_source", return_value=fake_source),
        patch("pa_agent.config.paths.RECORDS_PENDING_DIR", tmp_path / "pending"),
        patch("pa_agent.config.paths.EXPERIENCE_DIR", tmp_path / "exp"),
    ):
        ctx = AppContext.bootstrap()

    assert isinstance(ctx.adjudicator, StageAdjudicator)
    orch = TwoStageOrchestrator(
        client=ctx.client,
        assembler=ctx.assembler,
        router=route_strategy_files,
        adjudicator=ctx.adjudicator,
        pending_writer=ctx.pending_writer,
        exp_reader=ctx.exp_reader,
        settings=ctx.settings,
    )
    assert isinstance(orch, TwoStageOrchestrator)


def test_main_window_wires_public_adjudicator_seam_without_legacy_validator() -> None:
    """AST guard: MainWindow/presenter consume public adjudicator seams and drop legacy validator imports."""
    mw_tree = ast.parse(_MAIN_WINDOW_PATH.read_text(encoding="utf-8"), filename=str(_MAIN_WINDOW_PATH))
    presenter_tree = ast.parse(_PRESENTER_PATH.read_text(encoding="utf-8"), filename=str(_PRESENTER_PATH))

    mw_imported_names: set[str] = set()
    presenter_imported_names: set[str] = set()
    orchestrator_kwarg_sets: list[set[str]] = []

    for node in ast.walk(mw_tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                mw_imported_names.add(alias.name)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "TwoStageOrchestrator":
                orchestrator_kwarg_sets.append(
                    {kw.arg for kw in node.keywords if kw.arg is not None}
                )

    for node in ast.walk(presenter_tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                presenter_imported_names.add(alias.name)

    assert "build_exception_debug_bundle" in mw_imported_names
    assert "format_exception_diagnostics" in presenter_imported_names
    for imported in (mw_imported_names, presenter_imported_names):
        assert "JsonValidator" not in imported
        assert "format_invalid_fields_summary" not in imported
    assert orchestrator_kwarg_sets, "Expected MainWindow to construct TwoStageOrchestrator"
    for kwargs in orchestrator_kwarg_sets:
        assert "adjudicator" in kwargs
        assert "validator" not in kwargs
