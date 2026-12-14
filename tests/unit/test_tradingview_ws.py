"""Unit tests for the built-in Qt-free TradingView WebSocket client fallback."""
from __future__ import annotations

import json
import sys
from typing import Any

import pytest

from pa_agent.data.tradingview import TradingViewSource
from pa_agent.data.tradingview_connectivity import check_tradingview_connectivity
from pa_agent.data.tradingview_ws import (
    NativeTvDatafeed,
    NativeTvInterval,
    encode_tv_message,
    encode_tv_packet,
    iter_tv_frames,
)


class _FakeWebSocket:
    """In-memory stand-in for websockets.sync.client.ClientConnection."""

    def __init__(self, incoming: list[str]) -> None:
        self._incoming = list(incoming)
        self.sent: list[str] = []
        self.closed = False

    def __enter__(self) -> _FakeWebSocket:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def send(self, data: str) -> None:
        self.sent.append(data)

    def recv(self, timeout: float | None = None) -> str:
        if not self._incoming:
            raise TimeoutError("no more frames")
        return self._incoming.pop(0)

    def close(self) -> None:
        self.closed = True


def _tv_frame_json(obj: dict[str, Any]) -> str:
    return encode_tv_message(json.dumps(obj, separators=(",", ":")))


def test_tv_frame_round_trip_handles_multiple_frames_and_heartbeats() -> None:
    msg1 = encode_tv_message("~h~1")
    msg2 = encode_tv_packet("set_auth_token", ["unauthorized_user_token"])
    msg3 = encode_tv_message('{"note":"contains ~m~3~m~ inside payload"}')

    frames = iter_tv_frames(msg1 + msg2 + msg3)

    assert frames == [
        "~h~1",
        '{"m":"set_auth_token","p":["unauthorized_user_token"]}',
        '{"note":"contains ~m~3~m~ inside payload"}',
    ]


def test_native_tv_datafeed_parses_bars_and_echoes_heartbeat() -> None:
    incoming = [
        encode_tv_message('{"session_id":"abc"}') + encode_tv_message("~h~7"),
        _tv_frame_json(
            {
                "m": "timescale_update",
                "p": [
                    "cs_test",
                    {
                        "s1": {
                            "s": [
                                {"i": 0, "v": [1735689600.0, 3300.0, 3400.0, 3250.0, 3350.0, 12000.5]},
                                {"i": 1, "v": [1735776000.0, 3350.0, 3450.0, 3320.0, 3420.0, 15500.25]},
                            ]
                        }
                    },
                ],
            }
        ),
    ]
    fake_ws = _FakeWebSocket(incoming)
    captured_connect: dict[str, Any] = {}

    def _connect(uri: str, **kwargs: Any) -> _FakeWebSocket:
        captured_connect["uri"] = uri
        captured_connect["kwargs"] = kwargs
        return fake_ws

    client = NativeTvDatafeed(ws_connect=_connect, ws_timeout=5.0)
    df = client.get_hist(
        symbol="ETHUSDT",
        exchange="BINANCE",
        interval=NativeTvInterval.in_daily,
        n_bars=2,
    )

    assert df is not None
    assert len(df) == 2
    assert list(df.columns) == ["symbol", "open", "high", "low", "close", "volume"]
    assert df.index.name == "datetime"
    assert df["symbol"].iloc[0] == "BINANCE:ETHUSDT"
    assert df["close"].iloc[-1] == pytest.approx(3420.0)
    assert df["volume"].iloc[0] == pytest.approx(12000.5)
    assert fake_ws.closed is True
    assert client.ws is None
    # Heartbeat ~h~7 must be echoed back cleanly
    assert encode_tv_message("~h~7") in fake_ws.sent
    assert captured_connect["uri"] == "wss://data.tradingview.com/socket.io/websocket"


def test_native_tv_datafeed_returns_none_fast_on_symbol_error() -> None:
    incoming = [
        _tv_frame_json({"m": "symbol_error", "p": ["cs_test", "symbol_1", "invalid symbol"]}),
    ]
    fake_ws = _FakeWebSocket(incoming)

    client = NativeTvDatafeed(ws_connect=lambda *_a, **_kw: fake_ws)
    df = client.get_hist(
        symbol="NONEXISTENT",
        exchange="BINANCE",
        interval=NativeTvInterval.in_1_hour,
        n_bars=10,
    )

    assert df is None
    assert fake_ws.closed is True


def test_tradingview_source_connects_and_fetches_without_tvdatafeed_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Block optional third-party tvDatafeed package to force native WebSocket fallback
    monkeypatch.setitem(sys.modules, "tvDatafeed", None)

    incoming = [
        _tv_frame_json(
            {
                "m": "timescale_update",
                "p": [
                    "cs_test",
                    {
                        "s1": {
                            "s": [
                                {"i": 0, "v": [1735689600.0, 3300.0, 3400.0, 3250.0, 3350.0, 100.0]},
                                {"i": 1, "v": [1735776000.0, 3350.0, 3450.0, 3320.0, 3420.0, 200.0]},
                                {"i": 2, "v": [1735862400.0, 3420.0, 3500.0, 3400.0, 3480.0, 300.0]},
                            ]
                        }
                    },
                ],
            }
        ),
    ]
    monkeypatch.setattr(
        "pa_agent.data.tradingview_ws._default_ws_connect",
        lambda *_a, **_kw: _FakeWebSocket(incoming),
    )

    src = TradingViewSource()
    src.connect()
    src.subscribe("ETHUSDT", "1d")
    bars = src.latest_snapshot(2)

    assert len(bars) == 2
    # Newest-first ordering preserved
    assert bars[0].close == pytest.approx(3480.0)
    assert bars[1].close == pytest.approx(3420.0)
    assert bars[0].ts_open > bars[1].ts_open


def test_connectivity_probe_falls_back_to_native_client_when_tvdatafeed_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "tvDatafeed", None)
    incoming = [
        _tv_frame_json(
            {
                "m": "timescale_update",
                "p": [
                    "cs_test",
                    {
                        "s1": {
                            "s": [
                                {"i": 0, "v": [1735689600.0, 2600.0, 2610.0, 2595.0, 2605.0, 10.0]},
                                {"i": 1, "v": [1735776000.0, 2605.0, 2620.0, 2600.0, 2615.0, 12.0]},
                            ]
                        }
                    },
                ],
            }
        ),
    ]
    monkeypatch.setattr(
        "pa_agent.data.tradingview_ws._default_ws_connect",
        lambda *_a, **_kw: _FakeWebSocket(incoming),
    )

    ok, detail = check_tradingview_connectivity(timeout_s=5.0, max_attempts=1, retry_delay_s=0.0)

    assert ok is True
    assert detail is None
