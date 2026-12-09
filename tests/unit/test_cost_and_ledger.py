"""Tests for SessionTokenLedger token thresholds (pricing removed)."""
from __future__ import annotations

import pytest

from pa_agent.ai.provider import AIUsage
import pa_agent.ai.session_ledger as session_ledger_mod
from pa_agent.ai.session_ledger import SessionTokenLedger


def _usage(prompt: int, completion: int, cached: int = 0) -> AIUsage:
    return AIUsage(
        prompt_tokens=prompt,
        cached_prompt_tokens=cached,
        completion_tokens=completion,
        total_tokens=prompt + completion,
    )


def test_ledger_accumulates_tokens():
    ledger = SessionTokenLedger(context_window=1_000_000)
    ledger.add(_usage(100, 50))
    ledger.add(_usage(200, 80))
    assert ledger.total_input == 300
    assert ledger.total_output == 130
    assert ledger.context_used == 430


def test_ledger_breakdown_keys():
    ledger = SessionTokenLedger(context_window=10_000)
    ledger.add(_usage(1000, 500))
    bd = ledger.breakdown()
    assert "total_input" in bd
    assert "context_used" in bd
    assert "total_cny" not in bd


def test_yellow_threshold_at_80_pct():
    ledger = SessionTokenLedger(context_window=1000, warn_pct=80.0)
    events: list[tuple[str, dict]] = []
    ledger.threshold_crossed.connect(lambda level, data: events.append((level, data)))
    ledger.add(_usage(800, 0))
    assert len(events) == 1
    assert events[0][0] == "yellow"


def test_red_threshold_at_95_pct():
    ledger = SessionTokenLedger(context_window=1000, warn_pct=80.0)
    events: list[tuple[str, dict]] = []
    ledger.threshold_crossed.connect(lambda level, data: events.append((level, data)))
    ledger.add(_usage(950, 0))
    assert any(e[0] == "red" for e in events)


def test_warnings_disabled_when_threshold_at_max():
    ledger = SessionTokenLedger(context_window=1000, warn_pct=99_999_999.0)
    events: list[tuple[str, dict]] = []
    ledger.threshold_crossed.connect(lambda level, data: events.append((level, data)))
    ledger.add(_usage(950, 50))
    assert events == []


def test_reset_clears_counters():
    ledger = SessionTokenLedger(context_window=1000)
    ledger.add(_usage(500, 100))
    ledger.reset()
    assert ledger.total_input == 0
    assert ledger.total_output == 0


def test_session_ledger_binds_provider_ai_usage():
    assert session_ledger_mod.AIUsage is AIUsage


def test_update_limits_preserves_counters_and_emits_updated():
    ledger = SessionTokenLedger(context_window=1000, warn_pct=80.0)
    ledger.add(_usage(500, 100, cached=50))

    updated_events: list[dict] = []
    ledger.updated.connect(updated_events.append)

    ledger.update_limits(context_window=2000, warn_pct=75.0)

    assert ledger.total_input == 500
    assert ledger.total_cached_input == 50
    assert ledger.total_output == 100
    assert ledger.context_used == 600
    assert len(updated_events) == 1
    assert updated_events[0]["context_window"] == 2000
    assert updated_events[0]["context_used"] == 600
    assert updated_events[0]["context_pct"] == 30.0
    assert ledger.breakdown() == updated_events[0]


def test_update_limits_rearms_yellow_and_red_when_window_grows():
    ledger = SessionTokenLedger(context_window=1000, warn_pct=80.0)
    events: list[tuple[str, dict]] = []
    ledger.threshold_crossed.connect(lambda level, data: events.append((level, data)))

    ledger.add(_usage(850, 0))
    ledger.add(_usage(100, 0))
    assert [lvl for lvl, _ in events] == ["yellow", "red"]

    # Enlarging context window drops 950 / 2000 = 47.5% below both thresholds.
    ledger.update_limits(context_window=2000, warn_pct=80.0)

    ledger.add(_usage(700, 0))  # 1650 / 2000 = 82.5% -> yellow fires again
    assert [lvl for lvl, _ in events] == ["yellow", "red", "yellow"]

    ledger.add(_usage(300, 0))  # 1950 / 2000 = 97.5% -> red fires again
    assert [lvl for lvl, _ in events] == ["yellow", "red", "yellow", "red"]


def test_update_limits_rearms_when_warnings_disabled_at_100_or_above():
    ledger = SessionTokenLedger(context_window=1000, warn_pct=80.0)
    events: list[tuple[str, dict]] = []
    ledger.threshold_crossed.connect(lambda level, data: events.append((level, data)))

    ledger.add(_usage(800, 0))
    ledger.add(_usage(150, 0))
    assert [lvl for lvl, _ in events] == ["yellow", "red"]

    # Disabling warnings (warn_pct >= 100) suppresses alerts and re-arms both flags.
    ledger.update_limits(context_window=1000, warn_pct=100.0)
    ledger.add(_usage(10, 0))
    assert [lvl for lvl, _ in events] == ["yellow", "red"]

    # Re-enabling warnings allows threshold crossing to fire again on next add().
    ledger.update_limits(context_window=1000, warn_pct=80.0)
    ledger.add(_usage(10, 0))  # 970 / 1000 = 97.0% -> red fires again
    assert [lvl for lvl, _ in events] == ["yellow", "red", "red"]


def test_update_limits_does_not_rearm_when_still_above_threshold():
    ledger = SessionTokenLedger(context_window=1000, warn_pct=80.0)
    events: list[tuple[str, dict]] = []
    ledger.threshold_crossed.connect(lambda level, data: events.append((level, data)))

    ledger.add(_usage(850, 0))  # 85% -> yellow fired
    ledger.add(_usage(110, 0))  # 96% -> red fired
    assert [lvl for lvl, _ in events] == ["yellow", "red"]

    # Window stays small enough that usage (960 / 1000 = 96%) is still above both thresholds.
    ledger.update_limits(context_window=1000, warn_pct=85.0)
    ledger.add(_usage(10, 0))  # 97% -> neither yellow nor red should double-fire
    assert [lvl for lvl, _ in events] == ["yellow", "red"]


@pytest.mark.parametrize("bad_window", [0, -1, -10_000])
def test_update_limits_rejects_non_positive_context_window(bad_window: int):
    ledger = SessionTokenLedger(context_window=1000, warn_pct=80.0)
    ledger.add(_usage(250, 50))
    updated_events: list[dict] = []
    ledger.updated.connect(updated_events.append)

    with pytest.raises(ValueError, match="context_window must be positive"):
        ledger.update_limits(context_window=bad_window, warn_pct=80.0)

    assert updated_events == []
    assert ledger.breakdown()["context_window"] == 1000
    assert ledger.context_used == 300


def test_validate_limits_coerces_valid_values_and_rejects_invalid():
    assert SessionTokenLedger.validate_limits(context_window=2000, warn_pct=75) == (2000, 75.0)

    with pytest.raises(ValueError, match="context_window must be positive"):
        SessionTokenLedger.validate_limits(context_window=0, warn_pct=80.0)

    with pytest.raises(ValueError):
        SessionTokenLedger.validate_limits(context_window=2000, warn_pct="not-a-number")  # type: ignore[arg-type]


def test_update_limits_rejects_invalid_warn_pct_atomically():
    ledger = SessionTokenLedger(context_window=1000, warn_pct=80.0)
    ledger.add(_usage(500, 0))
    updated_events: list[dict] = []
    threshold_events: list[str] = []
    ledger.updated.connect(updated_events.append)
    ledger.threshold_crossed.connect(lambda level, _bd: threshold_events.append(level))

    with pytest.raises(ValueError):
        ledger.update_limits(context_window=2000, warn_pct="not-a-number")  # type: ignore[arg-type]

    # Context window, breakdown, and signals must remain untouched.
    assert updated_events == []
    assert ledger.breakdown()["context_window"] == 1000
    assert ledger.breakdown()["context_pct"] == 50.0

    # Original 80% threshold on the 1000-token window still fires at 800 tokens.
    ledger.add(_usage(300, 0))
    assert threshold_events == ["yellow"]
