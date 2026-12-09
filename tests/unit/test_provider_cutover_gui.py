"""Seam tests verifying GUI status labels and production cutover wiring."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
from PyQt6.QtWidgets import QApplication, QLabel

from pa_agent.config.settings import AIProviderSettings, Settings
from pa_agent.gui.ai_stream_window import AIStreamPanel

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
                "thinking": True,
                "reasoning_effort": "high",
            },
            "PackyAPI: 思考=开 · budget≈high · claude-sonnet-4-6",
        ),
        (
            {
                "base_url": "https://api.packyapi.com/v1",
                "model": "claude-sonnet-4-6",
                "thinking": False,
                "reasoning_effort": "high",
            },
            "PackyAPI: 思考=关 · budget≈— · claude-sonnet-4-6",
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
        "packyapi_on",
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


def _parse_gui_module(rel_path: str) -> ast.Module:
    src = (_REPO_ROOT / rel_path).read_text(encoding="utf-8-sig")
    return ast.parse(src, filename=rel_path)


def _provider_imports_in(tree: ast.Module) -> set[str]:
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "pa_agent.ai.provider":
            for alias in node.names:
                imported.add(alias.name)
    return imported


def _status_label_styles_called_in(tree: ast.Module) -> set[str]:
    styles: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func_name = node.func.id if isinstance(node.func, ast.Name) else None
        if func_name != "format_provider_status_label":
            continue
        for kw in node.keywords:
            if (
                kw.arg == "style"
                and isinstance(kw.value, ast.Constant)
                and isinstance(kw.value.value, str)
            ):
                styles.add(kw.value.value)
    return styles


def test_gui_views_delegate_status_labels_and_provider_symbols_to_public_seam() -> None:
    """MainWindow and AIStreamPanel wire directly to pa_agent.ai.provider public symbols."""
    main_tree = _parse_gui_module("pa_agent/gui/main_window.py")
    main_imports = _provider_imports_in(main_tree)
    assert {"format_provider_status_label", "CancelledError"}.issubset(main_imports)
    assert "LLMClient" not in main_imports
    assert "toolbar" in _status_label_styles_called_in(main_tree)

    app_ctx_tree = _parse_gui_module("pa_agent/app_context.py")
    assert "LLMClient" in _provider_imports_in(app_ctx_tree)

    stream_tree = _parse_gui_module("pa_agent/gui/ai_stream_window.py")
    assert "format_provider_status_label" in _provider_imports_in(stream_tree)
    assert "panel" in _status_label_styles_called_in(stream_tree)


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
        "CancelledError",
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
