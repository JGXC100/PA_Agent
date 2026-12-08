"""Seam tests verifying GUI status labels, worker cancellation, and production cutover."""
from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PyQt6.QtWidgets import QApplication, QLabel

from pa_agent.ai.provider import CancelledError
from pa_agent.config.settings import AIProviderSettings, Settings
from pa_agent.gui.ai_stream_window import AIStreamPanel
from pa_agent.gui.main_window import MainWindow, _AnalysisWorker
from pa_agent.util.threading import CancelToken

_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize(
    ("provider_kwargs", "expected_label"),
    [
        (
            {
                "base_url": "https://api.deepseek.com/v1",
                "model": "deepseek-reasoner",
                "thinking": True,
                "reasoning_effort": "high",
            },
            "DeepSeek: 思考=开 · effort=high · deepseek-reasoner",
        ),
        (
            {
                "base_url": "https://api.minimax.io/v1",
                "model": "MiniMax-M2.5",
                "thinking": True,
                "reasoning_effort": "medium",
            },
            "MiniMax: 思考=开 (adaptive) · MiniMax-M2.5",
        ),
        (
            {
                "base_url": "https://api.kkone.vip/v1",
                "model": "claude-3-7-sonnet",
                "thinking": True,
                "reasoning_effort": "high",
            },
            "KKAI: 思考=开 · budget≈high · claude-3-7-sonnet (部分线路不回传 reasoning_content)",
        ),
        (
            {
                "base_url": "https://yunwu.ai/v1",
                "model": "claude-opus-4-7",
                "thinking": True,
                "reasoning_effort": "high",
            },
            "云雾: 思考=开 · adaptive=high · claude-opus-4-7",
        ),
        (
            {
                "base_url": "https://api.packyapi.com/v1",
                "model": "claude-sonnet-4-6",
                "thinking": False,
                "reasoning_effort": "high",
            },
            "PackyAPI: 思考=关 · adaptive=— · claude-sonnet-4-6",
        ),
        (
            {
                "base_url": "https://api.b.ai/v1",
                "model": "deepseek-v4-flash",
                "thinking": True,
                "reasoning_effort": "medium",
            },
            "B.AI: 思考=开 · effort=medium · deepseek-v4-flash",
        ),
        (
            {
                "base_url": "https://api.xiaomimimo.com/v1",
                "model": "mimo-v2.5-pro",
                "thinking": True,
                "reasoning_effort": "low",
            },
            "MiMo: 思考=开 · effort=low · mimo-v2.5-pro",
        ),
        (
            {
                "base_url": "https://gateway.example.com/v1",
                "model": "gpt-4o",
                "thinking": False,
                "reasoning_effort": "low",
            },
            "OpenAI: 思考=关 · effort=— · gpt-4o",
        ),
    ],
    ids=[
        "deepseek",
        "minimax",
        "kkai",
        "yunwu_adaptive",
        "packyapi_off",
        "bai",
        "mimo",
        "openai_compat",
    ],
)
def test_ai_stream_panel_bind_settings_renders_provider_status_label(
    qapp,
    provider_kwargs: dict[str, object],
    expected_label: str,
) -> None:
    panel = AIStreamPanel()
    settings = Settings(provider=AIProviderSettings(api_key="sk-test", **provider_kwargs))
    panel.bind_settings(settings)

    label_texts = [lbl.text() for lbl in panel.findChildren(QLabel)]
    assert expected_label in label_texts
    panel.close()


def test_ai_stream_panel_bind_none_clears_mode_label(qapp) -> None:
    panel = AIStreamPanel()
    panel.bind_settings(
        Settings(
            provider=AIProviderSettings(
                base_url="https://api.b.ai/v1",
                model="deepseek-v4-flash",
                api_key="sk-test",
            )
        )
    )
    panel.bind_settings(None)
    assert all("B.AI" not in lbl.text() for lbl in panel.findChildren(QLabel))
    panel.close()


@pytest.mark.parametrize(
    ("provider_kwargs", "expected_label"),
    [
        (
            {
                "base_url": "https://api.deepseek.com/v1",
                "model": "deepseek-reasoner",
                "thinking": True,
                "reasoning_effort": "high",
            },
            "DeepSeek 思考: 开 · effort=high · deepseek-reasoner",
        ),
        (
            {
                "base_url": "https://api.kkone.vip/v1",
                "model": "claude-3-7-sonnet",
                "thinking": True,
                "reasoning_effort": "medium",
            },
            "KKAI 思考: 开 · budget≈medium · claude-3-7-sonnet",
        ),
        (
            {
                "base_url": "https://yunwu.ai/v1",
                "model": "claude-opus-4-7",
                "thinking": True,
                "reasoning_effort": "high",
            },
            "云雾 思考: 开 · adaptive=high · claude-opus-4-7",
        ),
        (
            {
                "base_url": "https://api.b.ai/v1",
                "model": "deepseek-v4-flash",
                "thinking": True,
                "reasoning_effort": "medium",
            },
            "B.AI 思考: 开 · effort=medium · deepseek-v4-flash",
        ),
        (
            {
                "base_url": "https://gateway.example.com/v1",
                "model": "gpt-4o",
                "thinking": False,
                "reasoning_effort": "low",
            },
            "OpenAI 思考: 关 · effort=— · gpt-4o",
        ),
    ],
    ids=["deepseek", "kkai", "yunwu_adaptive", "bai", "openai_compat"],
)
def test_main_window_toolbar_label_renders_provider_status_label(
    qapp,
    provider_kwargs: dict[str, object],
    expected_label: str,
) -> None:
    fake_win = MagicMock()
    fake_win._ctx = MagicMock()
    fake_win._ctx.settings = Settings(
        provider=AIProviderSettings(api_key="sk-test", **provider_kwargs)
    )
    fake_win._ai_mode_label = QLabel("")

    MainWindow._update_ai_mode_label(fake_win)
    assert fake_win._ai_mode_label.text() == expected_label


def test_main_window_toolbar_label_clears_when_settings_missing(qapp) -> None:
    fake_win = MagicMock()
    fake_win._ctx = MagicMock()
    fake_win._ctx.settings = None
    fake_win._ai_mode_label = QLabel("stale")

    MainWindow._update_ai_mode_label(fake_win)
    assert fake_win._ai_mode_label.text() == ""


def test_analysis_worker_recognizes_provider_cancelled_error(qapp) -> None:
    orchestrator = MagicMock()
    orchestrator.submit.side_effect = CancelledError("user stopped")
    worker = _AnalysisWorker(
        orchestrator=orchestrator,
        frame=MagicMock(),
        cancel_token=CancelToken(),
    )
    worker._persist_program_error_record = MagicMock()

    records: list[object] = []
    errors: list[str] = []
    finished: list[dict] = []
    worker.record_ready.connect(records.append)
    worker.error_occurred.connect(errors.append)
    worker.finished.connect(finished.append)

    worker.run()

    worker._persist_program_error_record.assert_not_called()
    assert records == []
    assert errors == ["user stopped"]
    assert finished == [{}]


def test_gui_status_views_contain_zero_provider_url_sniffing() -> None:
    """MainWindow and AIStreamPanel must delegate status labels without URL sniffing."""
    forbidden_hosts = (
        "deepseek.com",
        "kkone.vip",
        "yunwu.ai",
        "packyapi.com",
        "minimax.io",
        "minimax.com",
        "xiaomimimo.com",
        "sensenova.cn",
        "volces.com",
        "api.b.ai",
    )
    for rel_path in (
        "pa_agent/gui/main_window.py",
        "pa_agent/gui/ai_stream_window.py",
    ):
        src = (_REPO_ROOT / rel_path).read_text(encoding="utf-8")
        for host in forbidden_hosts:
            assert host not in src, f"{rel_path} still sniffs provider host {host!r}"


def test_all_production_provider_symbols_import_from_public_provider_seam() -> None:
    """All production callers outside pa_agent.ai.provider must import provider symbols from the public seam."""
    provider_symbols = {
        "LLMClient",
        "AIReply",
        "AIUsage",
        "ProviderProfile",
        "resolve_provider_profile",
        "supports_kv_prefix_chain",
        "format_assistant_turn",
        "format_provider_status_label",
    }
    violations: list[tuple[str, int, str]] = []
    for py in sorted((_REPO_ROOT / "pa_agent").rglob("*.py")):
        rel = py.relative_to(_REPO_ROOT).as_posix()
        if rel.startswith("pa_agent/ai/provider/"):
            continue
        tree = ast.parse(py.read_text(encoding="utf-8-sig"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for alias in node.names:
                    if alias.name in provider_symbols and mod != "pa_agent.ai.provider":
                        violations.append((rel, node.lineno, f"{mod}.{alias.name}"))

    assert violations == []
