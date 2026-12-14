"""PA Agent utility package.

Qt-backed utilities (``EventBus``) are resolved lazily via PEP 562 ``__getattr__``
so headless callers (such as ``pa_agent.web``) can import Qt-free submodules
without requiring ``PyQt6``.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pa_agent.util.logging import configure_logging, update_api_key
from pa_agent.util.threading import CancelToken, OrchestratorEvent

if TYPE_CHECKING:
    from pa_agent.util.event_bus import EventBus

__all__ = [
    "CancelToken",
    "EventBus",
    "OrchestratorEvent",
    "configure_logging",
    "update_api_key",
]


def __getattr__(name: str) -> Any:
    if name == "EventBus":
        from pa_agent.util.event_bus import EventBus

        globals()["EventBus"] = EventBus
        return EventBus
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
