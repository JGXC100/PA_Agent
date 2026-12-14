"""PA Agent GUI package.

Desktop PyQt6/pyqtgraph widgets are resolved lazily via PEP 562 ``__getattr__``
so Qt-free presentation modules (e.g. ``pa_agent.gui.analysis_presenter``) can
be imported without pulling in ``PyQt6`` or ``pyqtgraph``.
"""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pa_agent.gui.chart_widget import ChartWidget
    from pa_agent.gui.debug_widget import DebugWidget
    from pa_agent.gui.decision_panel import DecisionPanel
    from pa_agent.gui.main_window import MainWindow

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "MainWindow": ("pa_agent.gui.main_window", "MainWindow"),
    "ChartWidget": ("pa_agent.gui.chart_widget", "ChartWidget"),
    "DecisionPanel": ("pa_agent.gui.decision_panel", "DecisionPanel"),
    "DebugWidget": ("pa_agent.gui.debug_widget", "DebugWidget"),
}

__all__ = [
    "ChartWidget",
    "DebugWidget",
    "DecisionPanel",
    "MainWindow",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        value = getattr(import_module(mod_name), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
