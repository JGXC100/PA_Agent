"""Demo mode: replay saved analysis records in the UI.

``DemoReplayer`` (PyQt6-backed) is resolved lazily via PEP 562 ``__getattr__``
so Qt-free submodules remain importable in headless environments.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pa_agent.demo.record_loader import (
    frame_from_record_klines,
    is_demo_playable,
    list_pending_record_paths,
    load_analysis_record,
    pick_playable_demo_record,
    pick_random_record_path,
    try_load_analysis_record,
)

if TYPE_CHECKING:
    from pa_agent.demo.replayer import DemoReplayer

__all__ = [
    "DemoReplayer",
    "frame_from_record_klines",
    "is_demo_playable",
    "list_pending_record_paths",
    "load_analysis_record",
    "pick_playable_demo_record",
    "pick_random_record_path",
    "try_load_analysis_record",
]


def __getattr__(name: str) -> Any:
    if name == "DemoReplayer":
        from pa_agent.demo.replayer import DemoReplayer

        globals()["DemoReplayer"] = DemoReplayer
        return DemoReplayer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
