"""TradingView outbound connectivity probe."""
from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock, patch

import pytest

from pa_agent.data.tradingview_connectivity import check_tradingview_connectivity


def _install_fake_tvdatafeed(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[MagicMock, MagicMock]:
    mock_interval = MagicMock()
    mock_interval.in_1_minute = object()
    tv_cls = MagicMock()
    fake_mod = types.ModuleType("tvDatafeed")
    fake_mod.Interval = mock_interval  # type: ignore[attr-defined]
    fake_mod.TvDatafeed = tv_cls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tvDatafeed", fake_mod)
    return mock_interval, tv_cls


def test_check_tradingview_connectivity_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    _, tv_cls = _install_fake_tvdatafeed(monkeypatch)
    mock_df = MagicMock()
    mock_df.empty = False
    tv_cls.return_value.get_hist.return_value = mock_df

    ok, detail = check_tradingview_connectivity(
        timeout_s=5.0, max_attempts=3, retry_delay_s=0.0
    )
    assert ok is True
    assert detail is None


def test_check_tradingview_connectivity_empty_data(monkeypatch: pytest.MonkeyPatch) -> None:
    _, tv_cls = _install_fake_tvdatafeed(monkeypatch)
    mock_df = MagicMock()
    mock_df.empty = True
    tv_cls.return_value.get_hist.return_value = mock_df

    ok, detail = check_tradingview_connectivity(
        timeout_s=5.0, max_attempts=1, retry_delay_s=0.0
    )
    assert ok is False
    assert detail


def test_check_tradingview_connectivity_retries_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, tv_cls = _install_fake_tvdatafeed(monkeypatch)
    mock_df = MagicMock()
    mock_df.empty = False
    tv_cls.return_value.get_hist.side_effect = [RuntimeError("transient"), mock_df]

    with patch("pa_agent.data.tradingview_connectivity.time.sleep"):
        ok, detail = check_tradingview_connectivity(
            timeout_s=5.0, max_attempts=3, retry_delay_s=0.0
        )
    assert ok is True
    assert detail is None
    assert tv_cls.return_value.get_hist.call_count == 2


def test_check_tradingview_connectivity_exhausts_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, tv_cls = _install_fake_tvdatafeed(monkeypatch)
    tv_cls.return_value.get_hist.side_effect = RuntimeError("still down")

    with patch("pa_agent.data.tradingview_connectivity.time.sleep"):
        ok, detail = check_tradingview_connectivity(
            timeout_s=5.0, max_attempts=3, retry_delay_s=0.0
        )
    assert ok is False
    assert detail is not None
    assert "已自动重试 3 次" in detail
    assert tv_cls.return_value.get_hist.call_count == 3
