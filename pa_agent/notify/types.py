"""Shared result types for notification channel test probes."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

NotifyChannel = Literal["feishu", "pushplus"]
HttpPostFn = Callable[..., Any]


@dataclass(frozen=True, slots=True)
class NotifyTestResult:
    """Structured diagnostic outcome of a notification channel test ping."""

    ok: bool
    channel: NotifyChannel
    latency_ms: int
    message: str
    error_code: str | None = None
