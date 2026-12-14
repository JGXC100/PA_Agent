"""Unit & integration tests for PA Agent Web Backtest Lab API (/api/backtest/*)."""
from __future__ import annotations

import csv
import io
import json
import math
import threading
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from pa_agent.ai.provider import AIReply, AIUsage, LLMClient
from pa_agent.backtest import BacktestDecisionEngine, OrderIntent
from pa_agent.config.paths import RECORDS_PENDING_DIR
from pa_agent.config.settings import AIProviderSettings, Settings, save_settings
from pa_agent.data.base import DataSource, KlineBar, KlineFrame
from pa_agent.util.threading import CancelToken
from pa_agent.web.app import create_app
from pa_agent.web.auth import resolve_auth_config
from pa_agent.web.backtest_service import BacktestRunParams, BacktestService
from pa_agent.web.jobs import JobManager
from pa_agent.web.market import MarketService
from pa_agent.web.store import WebStore

_DAY_MS = 86_400_000
_START_TS = 1_704_153_600_000  # 2024-01-02 UTC


def _make_multi_regime_bars_newest_first(n: int = 180) -> list[KlineBar]:
    """Generate deterministic multi-regime daily bars newest-first (matches DataSource contract)."""
    asc: list[KlineBar] = []
    px = 50.0
    for i in range(n):
        if i < 95:
            o, c = px, px + 0.55
            h, lo = c + 0.25, o - 0.20
        elif i < 115:
            o, c = px, px - 0.35
            h, lo = o + 0.15, c - 0.18
        elif i < 150:
            o, c = px, px + 0.65
            h, lo = c + 0.28, o - 0.15
        else:
            o, c = px, px - 0.60
            h, lo = o + 0.22, c - 0.25
        px = c
        asc.append(
            KlineBar(
                seq=n - i,
                ts_open=float(_START_TS + i * _DAY_MS),
                open=round(o, 3),
                high=round(h, 3),
                low=round(lo, 3),
                close=round(c, 3),
                volume=120_000.0 + i * 500.0,
                amount=round(c * (120_000.0 + i * 500.0), 2),
                closed=True,
            )
        )
    return list(reversed(asc))


class _FakeDataSource(DataSource):
    def __init__(self, bars: list[KlineBar], timeframes: list[str] | None = None) -> None:
        self._bars = bars
        self._timeframes = timeframes or ["15m", "1h", "4h", "1d", "1w"]
        self.disconnected = False
        self.exchange = ""

    def set_exchange(self, exchange: str) -> None:
        self.exchange = exchange

    def connect(self) -> None:
        return None

    def disconnect(self) -> None:
        self.disconnected = True

    def list_symbols(self) -> list[str]:
        return ["600519", "XAUUSD"]

    def supported_timeframes(self) -> list[str]:
        return list(self._timeframes)

    def subscribe(self, symbol: str, timeframe: str) -> None:
        if timeframe not in self._timeframes:
            raise ValueError(f"Unsupported timeframe: {timeframe}")

    def unsubscribe(self) -> None:
        return None

    def latest_snapshot(self, n: int) -> list[KlineBar]:
        return list(self._bars[:n])


def _parse_sse_stream_text(body: str) -> list[tuple[int, str, dict[str, Any]]]:
    events: list[tuple[int, str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_id = 0
        ev_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith(":") or not line:
                continue
            if line.startswith("id:"):
                ev_id = int(line.split(":", 1)[1].strip())
            elif line.startswith("event:"):
                ev_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((ev_id, ev_name, json.loads("\n".join(data_lines))))
    return events


def _wait_for_job_terminal(client: TestClient, job_id: str, timeout_s: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(f"/api/backtest/jobs/{job_id}")
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in ("completed", "cancelled", "failed"):
            return body
        time.sleep(0.02)
    raise AssertionError(f"Backtest job {job_id} did not reach terminal status within {timeout_s}s")


def _make_test_app(
    tmp_path: Path,
    *,
    bars: list[KlineBar] | None = None,
    engine_factory: Any = None,
    llm_client_factory: Any = None,
    settings_path: Path | None = None,
    store: WebStore | None = None,
) -> tuple[Any, BacktestService, WebStore]:
    bars_data = bars if bars is not None else _make_multi_regime_bars_newest_first(180)
    resolved_store = store or WebStore(db_path=tmp_path / "web_index.db")
    job_manager = JobManager(max_workers=2)
    market_service = MarketService(
        source_factory=lambda _kind: _FakeDataSource(bars_data),
        universe_loader=lambda: (["600519", "300750"], {"600519": "贵州茅台", "300750": "宁德时代"}),
    )
    bt_service = BacktestService(
        job_manager=job_manager,
        store=resolved_store,
        market_service=market_service,
        source_factory=lambda _kind: _FakeDataSource(bars_data),
        logs_dir=tmp_path / "logs" / "backtest",
        settings_path=settings_path,
        engine_factory=engine_factory,
        llm_client_factory=llm_client_factory,
    )
    app = create_app(
        auth_config=resolve_auth_config(host="127.0.0.1", password=""),
        job_manager=job_manager,
        market_service=market_service,
        static_dir=None,
    )
    app.state.web_store = resolved_store
    app.state.backtest_service = bt_service
    return app, bt_service, resolved_store


def test_prefilter_backtest_job_stream_detail_history_and_restart_recovery(tmp_path: Path) -> None:
    app, _svc, store = _make_test_app(tmp_path)
    with TestClient(app) as client:
        submit_resp = client.post(
            "/api/backtest/jobs",
            json={
                "source": "ashare",
                "symbol": "600519",
                "timeframe": "1d",
                "engine": "prefilter",
                "bars": 180,
                "window_bars": 60,
                "warmup_bars": 20,
                "step_bars": 5,
                "market_rule": "ashare",
                "long_only": True,
                "prefilter_min_score": 65,
                "order_expiry_bars": 3,
                "max_hold_bars": 15,
                "initial_equity": 100000.0,
                "risk_per_trade_pct": 0.01,
                "use_cache": True,
            },
        )
        assert submit_resp.status_code == 200
        job_id = submit_resp.json()["job_id"]
        assert job_id

        # Stream SSE to completion
        stream_resp = client.get(f"/api/backtest/jobs/{job_id}/stream")
        assert stream_resp.status_code == 200
        assert "text/event-stream" in stream_resp.headers["content-type"]
        sse_events = _parse_sse_stream_text(stream_resp.text)
        event_names = [name for _, name, _ in sse_events]
        assert "progress" in event_names
        assert "completed" in event_names

        detail = client.get(f"/api/backtest/jobs/{job_id}").json()
        assert detail["status"] == "completed"
        report = detail["report"]
        assert report["symbol"] == "600519"
        assert report["display_name"] == "贵州茅台"
        assert report["engine"] == "prefilter"
        assert report["total_evaluations"] > 0
        assert report["filled_trades"] >= 1
        assert report["total_ai_cost_cny"] == 0.0

        # Display bars are ascending with Unix seconds and finite EMA20 after warmup
        bars = detail["bars"]
        assert len(bars) == 180
        times = [b["time"] for b in bars]
        assert times == sorted(times)
        assert bars[-1]["ema20"] is not None and math.isfinite(bars[-1]["ema20"])

        # Signals, trades, equity_curve, by_cycle present & consistent
        assert len(detail["trades"]) == report["filled_trades"]
        assert len(detail["equity_curve"]) == report["filled_trades"] + 1
        assert len(detail["by_cycle"]) >= 1
        assert len(detail["signals"]) == report["actionable_intents"]
        assert sum(1 for s in detail["signals"] if s["filled"]) == report["filled_trades"]

        # History endpoint lists the job
        hist_resp = client.get("/api/backtest/jobs")
        assert hist_resp.status_code == 200
        items = hist_resp.json()["items"]
        assert any(it["job_id"] == job_id and it["status"] == "completed" for it in items)

    # Simulate server restart: brand new JobManager + BacktestService reading the same SQLite DB
    app2, _svc2, _ = _make_test_app(tmp_path, store=store)
    with TestClient(app2) as client2:
        hist2 = client2.get("/api/backtest/jobs").json()["items"]
        assert any(it["job_id"] == job_id for it in hist2)
        recovered = client2.get(f"/api/backtest/jobs/{job_id}").json()
        assert recovered["status"] == "completed"
        assert recovered["report"]["filled_trades"] == report["filled_trades"]
        assert len(recovered["bars"]) == 180
        assert len(recovered["signals"]) == len(detail["signals"])

        # SSE stream reconnect after restart returns terminal event cleanly
        replayed_stream = client2.get(f"/api/backtest/jobs/{job_id}/stream")
        assert replayed_stream.status_code == 200
        replayed_events = _parse_sse_stream_text(replayed_stream.text)
        assert any(name == "completed" for _, name, _ in replayed_events)


def test_long_short_signals_cache_reuse_and_long_only_cache_isolation(tmp_path: Path) -> None:
    """Bidirectional runs emit both 做多/做空 + filled/planned signals, reuse cache, and never collide with long_only."""
    bars = _make_multi_regime_bars_newest_first(120)
    call_log: list[tuple[bool, int]] = []

    class _DirectionalEngine:
        def __init__(self, long_only: bool) -> None:
            self._long_only = long_only
            self._step = 0

        @property
        def name(self) -> str:
            # Deliberately omit long_only to verify BacktestService namespaces cache keys!
            return "mock_directional"

        def evaluate(self, frame: KlineFrame, *, cancel_token: CancelToken) -> OrderIntent:
            _ = cancel_token
            self._step += 1
            k1 = frame.bars[0]
            ts_ms = int(k1.ts_open)
            call_log.append((self._long_only, ts_ms))
            if self._step == 1:
                # Planned unfilled long limit (far below market)
                return OrderIntent(
                    symbol=frame.symbol,
                    timeframe=frame.timeframe,
                    decision_bar_ts_ms=ts_ms,
                    order_type="限价单",
                    order_direction="做多",
                    entry_price=round(k1.close * 0.4, 4),
                    stop_loss_price=round(k1.close * 0.35, 4),
                    take_profit_price=round(k1.close * 0.55, 4),
                    cycle_position="trading_range",
                    trade_confidence=72,
                    reasoning="planned-unfilled-long",
                )
            if self._step == 2:
                # Filled market long
                return OrderIntent(
                    symbol=frame.symbol,
                    timeframe=frame.timeframe,
                    decision_bar_ts_ms=ts_ms,
                    order_type="市价单",
                    order_direction="做多",
                    entry_price=k1.close,
                    stop_loss_price=round(k1.close * 0.90, 4),
                    take_profit_price=round(k1.close * 1.03, 4),
                    cycle_position="normal_channel",
                    trade_confidence=86,
                    reasoning="filled-long",
                )
            if self._step == 3 and not self._long_only:
                # Filled market short (only emitted when bidirectional!)
                return OrderIntent(
                    symbol=frame.symbol,
                    timeframe=frame.timeframe,
                    decision_bar_ts_ms=ts_ms,
                    order_type="市价单",
                    order_direction="做空",
                    entry_price=k1.close,
                    stop_loss_price=round(k1.close * 1.10, 4),
                    take_profit_price=round(k1.close * 0.96, 4),
                    cycle_position="broad_channel",
                    trade_confidence=82,
                    reasoning="filled-short",
                )
            return OrderIntent(
                symbol=frame.symbol,
                timeframe=frame.timeframe,
                decision_bar_ts_ms=ts_ms,
                order_type="不下单",
                reasoning="wait",
            )

    def _factory(params: BacktestRunParams, _stock_name: str) -> BacktestDecisionEngine:
        return _DirectionalEngine(long_only=params.long_only)

    app, _svc, _store = _make_test_app(tmp_path, bars=bars, engine_factory=_factory)
    base_payload = {
        "source": "tradingview",
        "symbol": "XAUUSD",
        "exchange": "OANDA",
        "timeframe": "1d",
        "engine": "prefilter",
        "bars": 120,
        "window_bars": 50,
        "warmup_bars": 10,
        "step_bars": 5,
        "market_rule": "general",
        "order_expiry_bars": 2,
        "max_hold_bars": 4,
        "use_cache": True,
    }

    with TestClient(app) as client:
        # 1. Run long_only=True first -> populates long-only cache
        r1 = client.post("/api/backtest/jobs", json={**base_payload, "long_only": True})
        assert r1.status_code == 200
        d1 = _wait_for_job_terminal(client, r1.json()["job_id"])
        assert d1["status"] == "completed"
        assert all(s["order_direction"] == "做多" for s in d1["signals"])
        assert any(s["filled"] is False for s in d1["signals"])
        assert any(s["filled"] is True for s in d1["signals"])
        calls_after_long = len(call_log)
        assert calls_after_long > 0

        # 2. Run long_only=False on same symbol/tf -> MUST NOT hit long_only=True cache!
        r2 = client.post("/api/backtest/jobs", json={**base_payload, "long_only": False})
        assert r2.status_code == 200
        d2 = _wait_for_job_terminal(client, r2.json()["job_id"])
        assert d2["status"] == "completed"
        assert len(call_log) > calls_after_long  # fresh evaluation ran!
        directions = {s["order_direction"] for s in d2["signals"]}
        assert directions == {"做多", "做空"}
        assert any(t["order_direction"] == "做空" for t in d2["trades"])
        assert any(s["filled"] is False for s in d2["signals"])
        calls_after_both = len(call_log)

        # 3. Re-run long_only=False with use_cache=True -> 100% cache hit, 0 new engine calls, ALL signals preserved!
        r3 = client.post("/api/backtest/jobs", json={**base_payload, "long_only": False})
        assert r3.status_code == 200
        d3 = _wait_for_job_terminal(client, r3.json()["job_id"])
        assert d3["status"] == "completed"
        assert len(call_log) == calls_after_both
        assert len(d3["signals"]) == len(d2["signals"])
        assert all(s["from_cache"] is True for s in d3["signals"])
        assert {s["order_direction"] for s in d3["signals"]} == {"做多", "做空"}
        assert any(s["filled"] is False for s in d3["signals"])
        assert any(s["filled"] is True for s in d3["signals"])


def test_mocked_fast_and_deep_ai_backtests_enforce_budget_and_lookahead_isolation(
    tmp_path: Path,
) -> None:
    """Fast AI obeys budget cap; Deep AI isolates ExperienceReader & PendingWriter in temp dirs."""
    bars = _make_multi_regime_bars_newest_first(110)
    settings_path = tmp_path / "settings.json"
    cfg = Settings()
    cfg.provider.api_key = "sk-test-secret-9999"
    cfg.provider.model = "deepseek-flash"
    cfg.provider.base_url = "https://api.deepseek.com"
    cfg.prompt.experience_max_entries = 5
    save_settings(cfg, settings_path)

    # 1. Mocked Fast AI client
    fast_calls = 0

    class _FakeFastLLMClient(LLMClient):
        def __init__(self, settings: AIProviderSettings) -> None:
            super().__init__(settings)

        def chat(self, messages: list[dict[str, Any]], **_kwargs: Any) -> AIReply:
            nonlocal fast_calls
            fast_calls += 1
            payload = {
                "direction": "bullish",
                "cycle_position": "normal_channel",
                "setup_type": "H2",
                "score": 82,
                "action": "deep_dive",
                "order_direction": "做多",
                "entry_hint": 100.0,
                "stop_hint": 95.0,
                "tp1_hint": 108.0,
                "summary": "mock fast pullback",
            }
            return AIReply(
                content=json.dumps(payload, ensure_ascii=False),
                reasoning_content="",
                raw={},
                usage=AIUsage(
                    prompt_tokens=20_000,
                    cached_prompt_tokens=0,
                    completion_tokens=10_000,
                    total_tokens=30_000,
                ),
                request_id=f"fast-{fast_calls}",
                latency_ms=12.0,
            )

    app_fast, _, _ = _make_test_app(
        tmp_path / "fast_run",
        bars=bars,
        settings_path=settings_path,
        llm_client_factory=lambda provider: _FakeFastLLMClient(provider),
    )
    with TestClient(app_fast) as client:
        r_fast = client.post(
            "/api/backtest/jobs",
            json={
                "source": "ashare",
                "symbol": "600519",
                "timeframe": "1d",
                "engine": "fast",
                "bars": 110,
                "window_bars": 50,
                "warmup_bars": 10,
                "step_bars": 5,
                "market_rule": "ashare",
                "long_only": True,
                "max_budget_cny": 0.05,  # stops after first call (~0.06 CNY)
                "use_cache": False,
            },
        )
        assert r_fast.status_code == 200
        d_fast = _wait_for_job_terminal(client, r_fast.json()["job_id"])
        assert d_fast["status"] == "completed"
        assert d_fast["report"]["budget_stopped"] is True
        assert d_fast["report"]["total_ai_cost_cny"] > 0.0
        assert fast_calls == 1

    # 2. Mocked Deep AI client: verify live records/pending/ is untouched and temp dir cleaned up
    before_pending = (
        {p.name for p in RECORDS_PENDING_DIR.glob("*")}
        if RECORDS_PENDING_DIR.exists()
        else set()
    )
    seen_system_prompts: list[str] = []

    class _FakeDeepLLMClient(LLMClient):
        def __init__(self, settings: AIProviderSettings) -> None:
            super().__init__(settings)

        def stream_chat(
            self,
            messages: list[dict[str, Any]],
            *,
            on_reasoning_token: Any = None,
            on_content_token: Any = None,
            **_kwargs: Any,
        ) -> AIReply:
            _ = (on_reasoning_token, on_content_token)
            seen_system_prompts.append(str(messages[0].get("content", "")))
            # Stage 1 gate=wait short-circuits cleanly and saves a record to temp PendingWriter
            stage1_wait = {
                "market_cycle": {
                    "current_cycle": "trading_range",
                    "next_cycle": "trading_range",
                    "cycle_transition": "横盘震荡",
                },
                "direction": "neutral",
                "trend_strength": "weak",
                "key_levels": {"support": [95.0], "resistance": [105.0]},
                "bar_by_bar_analysis": "窄幅震荡观察",
                "gate_result": "wait",
                "gate_reason": "无高胜率架构",
            }
            content = json.dumps(stage1_wait, ensure_ascii=False)
            return AIReply(
                content=content,
                reasoning_content="",
                raw={},
                usage=AIUsage(
                    prompt_tokens=1_000,
                    cached_prompt_tokens=0,
                    completion_tokens=200,
                    total_tokens=1_200,
                ),
                request_id="deep-1",
                latency_ms=15.0,
            )

        def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> AIReply:
            return self.stream_chat(messages, **kwargs)

    app_deep, _, _ = _make_test_app(
        tmp_path / "deep_run",
        bars=bars,
        settings_path=settings_path,
        llm_client_factory=lambda provider: _FakeDeepLLMClient(provider),
    )
    with TestClient(app_deep) as client:
        r_deep = client.post(
            "/api/backtest/jobs",
            json={
                "source": "ashare",
                "symbol": "600519",
                "timeframe": "1d",
                "engine": "deep",
                "bars": 110,
                "window_bars": 50,
                "warmup_bars": 10,
                "step_bars": 25,
                "market_rule": "ashare",
                "long_only": True,
                "use_cache": False,
            },
        )
        assert r_deep.status_code == 200
        d_deep = _wait_for_job_terminal(client, r_deep.json()["job_id"])
        assert d_deep["status"] == "completed"
        assert d_deep["report"]["engine"] == "deep"
        assert d_deep["report"]["total_evaluations"] >= 1

    after_pending = (
        {p.name for p in RECORDS_PENDING_DIR.glob("*")}
        if RECORDS_PENDING_DIR.exists()
        else set()
    )
    assert after_pending == before_pending
    assert len(seen_system_prompts) >= 1
    assert all("历史复盘经验" not in prompt for prompt in seen_system_prompts)


def test_backtest_job_cancellation_and_exports_and_error_envelopes(tmp_path: Path) -> None:
    bars = _make_multi_regime_bars_newest_first(160)
    started_ev = threading.Event()

    class _SlowEngine:
        @property
        def name(self) -> str:
            return "slow_cancel_engine"

        def evaluate(self, frame: KlineFrame, *, cancel_token: CancelToken) -> OrderIntent:
            started_ev.set()
            # Sleep cooperatively until cancelled
            for _ in range(50):
                if cancel_token.is_set():
                    break
                time.sleep(0.02)
            return OrderIntent(
                symbol=frame.symbol,
                timeframe=frame.timeframe,
                decision_bar_ts_ms=int(frame.bars[0].ts_open),
                order_type="不下单",
                reasoning="slow",
            )

    app_cancel, _, _ = _make_test_app(
        tmp_path / "cancel_case",
        bars=bars,
        engine_factory=lambda _p, _n: _SlowEngine(),
    )
    with TestClient(app_cancel) as client:
        sub = client.post(
            "/api/backtest/jobs",
            json={
                "source": "ashare",
                "symbol": "600519",
                "timeframe": "1d",
                "engine": "prefilter",
                "bars": 160,
                "window_bars": 50,
                "warmup_bars": 10,
                "step_bars": 1,
                "use_cache": False,
            },
        )
        assert sub.status_code == 200
        job_id = sub.json()["job_id"]
        assert started_ev.wait(timeout=3.0)

        cancel_resp = client.post(f"/api/backtest/jobs/{job_id}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["cancelled"] is True

        final = _wait_for_job_terminal(client, job_id)
        assert final["status"] == "cancelled"

        # Stream replay for cancelled job includes cancelled event
        stream_events = _parse_sse_stream_text(
            client.get(f"/api/backtest/jobs/{job_id}/stream").text
        )
        assert any(name == "cancelled" for _, name, _ in stream_events)

        # Exporting an incomplete/cancelled job returns 409
        exp_409 = client.get(f"/api/backtest/jobs/{job_id}/export", params={"format": "csv"})
        assert exp_409.status_code == 409
        assert exp_409.json()["error"]["code"] == "job_not_completed"

    # Exports & validation errors on normal prefilter run
    app_ok, _, _ = _make_test_app(tmp_path / "export_case", bars=bars)
    with TestClient(app_ok) as client:
        # Invalid source
        bad_src = client.post(
            "/api/backtest/jobs",
            json={"source": "mt5", "symbol": "XAUUSD", "timeframe": "1d"},
        )
        assert bad_src.status_code == 400
        assert bad_src.json()["error"]["code"] == "invalid_source"

        # window_bars >= bars
        bad_win = client.post(
            "/api/backtest/jobs",
            json={"source": "ashare", "symbol": "600519", "timeframe": "1d", "bars": 80, "window_bars": 80},
        )
        assert bad_win.status_code == 400
        assert bad_win.json()["error"]["code"] == "invalid_parameter"

        # Unknown job 404
        assert client.get("/api/backtest/jobs/no-such-job").status_code == 404
        assert client.get("/api/backtest/jobs/no-such-job/stream").status_code == 404
        assert client.post("/api/backtest/jobs/no-such-job/cancel").status_code == 404

        ok_sub = client.post(
            "/api/backtest/jobs",
            json={
                "source": "ashare",
                "symbol": "600519",
                "timeframe": "1d",
                "engine": "prefilter",
                "bars": 160,
                "window_bars": 60,
                "warmup_bars": 20,
                "step_bars": 5,
                "prefilter_min_score": 65,
                "use_cache": False,
            },
        )
        assert ok_sub.status_code == 200
        ok_id = ok_sub.json()["job_id"]
        done = _wait_for_job_terminal(client, ok_id)
        assert done["status"] == "completed"

        # CSV export (UTF-8-BOM + parseable rows)
        csv_resp = client.get(f"/api/backtest/jobs/{ok_id}/export", params={"format": "csv"})
        assert csv_resp.status_code == 200
        assert "attachment;" in csv_resp.headers["content-disposition"]
        assert csv_resp.content.startswith(b"\xef\xbb\xbf")
        rows = list(csv.DictReader(io.StringIO(csv_resp.content.decode("utf-8-sig"))))
        assert len(rows) == done["report"]["filled_trades"]

        # Markdown export
        md_resp = client.get(f"/api/backtest/jobs/{ok_id}/export", params={"format": "md"})
        assert md_resp.status_code == 200
        assert "历史回测报告" in md_resp.text
        assert "600519" in md_resp.text

        # JSON export
        json_resp = client.get(f"/api/backtest/jobs/{ok_id}/export", params={"format": "json"})
        assert json_resp.status_code == 200
        exported = json_resp.json()
        assert exported["report"]["symbol"] == "600519"
        assert len(exported["trades"]) == done["report"]["filled_trades"]
        assert len(exported["signals"]) == len(done["signals"])


def test_backtest_service_reconciles_orphaned_running_and_queued_jobs_on_restart(
    tmp_path: Path,
) -> None:
    """Stale running/queued backtest rows with no live JobManager task transition cleanly to cancelled."""
    store = WebStore(tmp_path / "restart.db")
    store.upsert_job(
        job_id="bt-orphan-running",
        kind="backtest",
        status="running",
        params={"symbol": "600519", "timeframe": "1d", "engine": "fast"},
        summary={"symbol": "600519", "timeframe": "1d", "engine": "fast"},
    )
    store.upsert_job(
        job_id="bt-orphan-queued",
        kind="backtest",
        status="queued",
        params={"symbol": "000001", "timeframe": "1d", "engine": "prefilter"},
        summary={"symbol": "000001", "timeframe": "1d", "engine": "prefilter"},
    )

    # Fresh JobManager simulating a server restart (no live tasks)
    fresh_jm = JobManager(max_workers=2)
    try:
        svc = BacktestService(
            job_manager=fresh_jm,
            store=store,
            logs_dir=tmp_path / "logs",
        )

        # 1. Reconciled immediately on init
        listed = svc.list_jobs()
        by_id = {row["job_id"]: row for row in listed}
        assert by_id["bt-orphan-running"]["status"] == "cancelled"
        assert by_id["bt-orphan-running"]["summary"].get("interrupted") is True
        assert by_id["bt-orphan-running"]["summary"].get("interrupted_reason")
        assert by_id["bt-orphan-queued"]["status"] == "cancelled"
        assert by_id["bt-orphan-queued"]["summary"].get("interrupted") is True

        # 2. Stale row inserted later is also reconciled on get & cancel
        store.upsert_job(
            job_id="bt-orphan-late-get",
            kind="backtest",
            status="running",
            params={"symbol": "300725", "timeframe": "1d", "engine": "deep"},
            summary={"symbol": "300725"},
        )
        detail = svc.get_job_detail("bt-orphan-late-get")
        assert detail["status"] == "cancelled"

        store.upsert_job(
            job_id="bt-orphan-late-cancel",
            kind="backtest",
            status="running",
            params={"symbol": "300750", "timeframe": "1d", "engine": "fast"},
            summary={"symbol": "300750"},
        )
        cancel_res = svc.cancel_job("bt-orphan-late-cancel")
        assert cancel_res["status"] == "cancelled"
        assert cancel_res["cancelled"] is True
        reloaded = store.get_job("bt-orphan-late-cancel")
        assert reloaded is not None
        assert reloaded.status == "cancelled"
        assert reloaded.summary.get("interrupted") is True
    finally:
        fresh_jm.shutdown(wait=True)
