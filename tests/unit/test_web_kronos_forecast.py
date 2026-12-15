"""End-to-end HTTP/SSE integration tests for standalone Web Kronos forecasting API."""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from fastapi.testclient import TestClient

from pa_agent.config.settings import (
    AIProviderSettings,
    KronosModelSize,
    KronosSettings,
    Settings,
    save_settings,
)
from pa_agent.data.base import DataSource, KlineBar
from pa_agent.kronos import (
    KRONOS_REQUIRED_PACKAGES,
    KronosBackendPredictRequest,
    KronosBackendPredictResponse,
    KronosBackendStatus,
    KronosCancelledError,
    KronosDependencyError,
    KronosPreloadResult,
    KronosService,
    KronosUnloadResult,
)
from pa_agent.util.threading import CancelToken
from pa_agent.web.app import create_app
from pa_agent.web.auth import resolve_auth_config
from pa_agent.web.market import MarketService
from pa_agent.web.routes.settings import SettingsService

_CN_TZ = ZoneInfo("Asia/Shanghai")


def _make_ashare_bars_newest_first(
    count: int = 450,
    *,
    include_forming_head: bool = False,
    start_dt: datetime | None = None,
) -> list[KlineBar]:
    base = start_dt or datetime(2024, 1, 2, 0, 0, tzinfo=_CN_TZ)
    asc: list[KlineBar] = []
    price = 50.0
    cur = base
    built = 0
    while built < count:
        if cur.weekday() < 5:
            ts_ms = float(int(cur.timestamp() * 1000))
            o = round(price, 2)
            c = round(price + (0.25 if built % 3 != 0 else -0.10), 2)
            h = round(max(o, c) + 0.30, 2)
            lo = round(min(o, c) - 0.20, 2)
            vol = 200_000.0 + built * 500.0
            asc.append(
                KlineBar(
                    seq=count - built,
                    ts_open=ts_ms,
                    open=o,
                    high=h,
                    low=lo,
                    close=c,
                    volume=vol,
                    amount=round(c * vol, 2),
                    pct_chg=round((c - o) / o * 100.0, 2),
                    closed=True,
                )
            )
            price = c
            built += 1
        cur += timedelta(days=1)

    newest_first = list(reversed(asc))
    if include_forming_head:
        # Dated "now" so has_forming_bar_at_head detects the unclosed candle deterministically
        now_ms = float(int(datetime.now(tz=_CN_TZ).timestamp() * 1000))
        forming_bar = KlineBar(
            seq=0,
            ts_open=now_ms,
            open=price,
            high=price + 0.5,
            low=price - 0.3,
            close=price + 0.2,
            volume=50_000.0,
            amount=price * 50_000.0,
            closed=False,
        )
        newest_first.insert(0, forming_bar)
    return newest_first


class _FakeDataSource(DataSource):
    def __init__(
        self,
        bars: list[KlineBar],
        *,
        timeframes: list[str] | None = None,
        fail_with: Exception | None = None,
    ) -> None:
        self._bars = list(bars)
        self._timeframes = timeframes or ["15m", "1h", "4h", "1d", "1w"]
        self._fail_with = fail_with
        self.exchange: str = ""
        self.requested_ns: list[int] = []

    def set_exchange(self, exchange: str) -> None:
        self.exchange = exchange

    def connect(self) -> None:
        return None

    def disconnect(self) -> None:
        return None

    def list_symbols(self) -> list[str]:
        return ["300725", "600519", "XAUUSD", "BTCUSDT"]

    def supported_timeframes(self) -> list[str]:
        return list(self._timeframes)

    def subscribe(self, symbol: str, timeframe: str) -> None:
        _ = (symbol, timeframe)

    def unsubscribe(self) -> None:
        return None

    def latest_snapshot(self, n: int) -> list[KlineBar]:
        self.requested_ns.append(n)
        if self._fail_with is not None:
            raise self._fail_with
        return list(self._bars[:n])


class _FakeForecastBackend:
    """Controllable KronosInferenceBackend double for Web forecast tests."""

    def __init__(
        self,
        *,
        available: bool = True,
        resolved_device: str = "cpu",
        preload_error: Exception | None = None,
        predict_hook: Callable[[KronosBackendPredictRequest, CancelToken | None], np.ndarray]
        | None = None,
    ) -> None:
        self.available = available
        self.resolved_device = resolved_device
        self.preload_error = preload_error
        self.predict_hook = predict_hook
        self.loaded_model: KronosModelSize | None = None
        self.loaded_device: str | None = None
        self.preload_calls: list[KronosModelSize] = []
        self.predict_calls: list[KronosBackendPredictRequest] = []

    def probe_status(self, settings: KronosSettings) -> KronosBackendStatus:
        return KronosBackendStatus(
            available=self.available,
            missing_packages=() if self.available else KRONOS_REQUIRED_PACKAGES,
            resolved_device=self.resolved_device if self.available else "cpu",
            cuda_available=False,
            mps_available=(self.resolved_device == "mps" and self.available),
            loaded=self.loaded_model is not None,
            loaded_model_size=self.loaded_model,
            loaded_device=self.loaded_device,
            loaded_weight_source="huggingface:https://huggingface.co"
            if self.loaded_model
            else None,
        )

    def preload(
        self,
        settings: KronosSettings,
        *,
        model_size: KronosModelSize | None = None,
        cancel_token: CancelToken | None = None,
    ) -> KronosPreloadResult:
        if cancel_token is not None and cancel_token.is_set():
            raise KronosCancelledError("preload cancelled")
        if self.preload_error is not None:
            raise self.preload_error
        if not self.available:
            raise KronosDependencyError(KRONOS_REQUIRED_PACKAGES)
        target = model_size or settings.model_size
        self.preload_calls.append(target)
        already = self.loaded_model == target and self.loaded_device == self.resolved_device
        self.loaded_model = target
        self.loaded_device = self.resolved_device
        return KronosPreloadResult(
            ok=True,
            model_size=target,
            resolved_device=self.resolved_device,
            weight_source="huggingface:https://huggingface.co",
            already_loaded=already,
            load_time_ms=0 if already else 15,
            message=f"Kronos-{target} ready on {self.resolved_device}",
        )

    def unload(self) -> KronosUnloadResult:
        prev = self.loaded_model
        self.loaded_model = None
        self.loaded_device = None
        return KronosUnloadResult(
            ok=True,
            unloaded=prev is not None,
            previous_model_size=prev,
            previous_device=self.resolved_device if prev else None,
            message="unloaded",
        )

    def predict_trajectories(
        self,
        request: KronosBackendPredictRequest,
        *,
        cancel_token: CancelToken | None = None,
    ) -> KronosBackendPredictResponse:
        if cancel_token is not None and cancel_token.is_set():
            raise KronosCancelledError("predict cancelled")
        if not self.available:
            raise KronosDependencyError(KRONOS_REQUIRED_PACKAGES)
        self.predict_calls.append(request)
        if self.predict_hook is not None:
            trajectories = self.predict_hook(request, cancel_token)
        else:
            last_close = float(request.ohlcv_history[-1, 3])
            trajectories = np.zeros(
                (request.sample_count, request.pred_len, 6), dtype=np.float64
            )
            for s in range(request.sample_count):
                drift = 0.004 * (s - request.sample_count / 3.0)
                prev = last_close
                for t in range(request.pred_len):
                    o = prev
                    c = max(0.01, o * (1.0 + drift + 0.002))
                    h = max(o, c) * 1.006
                    lo = min(o, c) * 0.994
                    trajectories[s, t] = [o, h, lo, c, 10_000.0, c * 10_000.0]
                    prev = c
        return KronosBackendPredictResponse(
            trajectories=trajectories,
            resolved_device=self.resolved_device,
            weight_source="huggingface:https://huggingface.co",
        )


def _parse_sse(body: str) -> list[tuple[int, str, dict[str, Any]]]:
    frames: list[tuple[int, str, dict[str, Any]]] = []
    for raw_block in body.split("\n\n"):
        block = raw_block.strip()
        if not block or block.startswith(":"):
            continue
        eid = 0
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("id:"):
                eid = int(line.split(":", 1)[1].strip())
            elif line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            frames.append((eid, event_name, json.loads("\n".join(data_lines))))
    return frames


def _wait_for_terminal(
    client: TestClient,
    job_id: str,
    *,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(f"/api/kronos/forecasts/{job_id}")
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in ("completed", "cancelled", "failed"):
            return body
        time.sleep(0.02)
    raise AssertionError(f"Kronos forecast job {job_id} did not reach terminal status in {timeout_s}s")


def _build_app(
    tmp_path: Path,
    *,
    bars: list[KlineBar] | None = None,
    data_source: _FakeDataSource | None = None,
    backend: _FakeForecastBackend | None = None,
    kronos_settings: KronosSettings | None = None,
    password: str = "",
):
    settings_path = tmp_path / "settings.json"
    save_settings(
        Settings(
            provider=AIProviderSettings(
                model="deepseek-flash",
                base_url="https://api.deepseek.com",
                api_key="sk-secret-kronos-test-9999",
            ),
            kronos=kronos_settings or KronosSettings(),
        ),
        settings_path,
    )
    ds = data_source or _FakeDataSource(bars if bars is not None else _make_ashare_bars_newest_first(450))
    market_svc = MarketService(source_factory=lambda _kind: ds)
    settings_svc = SettingsService(settings_path=settings_path)
    cfg = resolve_auth_config(
        host="127.0.0.1",
        password=password,
        session_secret="kronos-forecast-test-secret",
        secret_path=tmp_path / ".web_secret",
    )
    core = KronosService(backend=backend) if backend is not None else None
    app = create_app(
        auth_config=cfg,
        market_service=market_svc,
        settings_service=settings_svc,
        kronos_service=core,
        static_dir=None,
    )
    return app, ds


def test_forecast_lifecycle_independent_lookback_and_sse_reconnect_replay(tmp_path: Path) -> None:
    bars = _make_ashare_bars_newest_first(450, include_forming_head=True)
    backend = _FakeForecastBackend(available=True, resolved_device="mps")
    app, ds = _build_app(tmp_path, bars=bars, backend=backend)

    with TestClient(app) as client:
        # Chart klines request uses 60 bars (LLM window) — must remain unaffected by Kronos 400 lookback
        chart_resp = client.get(
            "/api/market/klines",
            params={"source": "ashare", "symbol": "300725", "tf": "1d", "bars": 60},
        )
        assert chart_resp.status_code == 200
        assert chart_resp.json()["bar_count"] == 60
        chart_k1_ts_ms = chart_resp.json()["bars"][-1]["ts_open_ms"]

        # Submit standalone Kronos forecast with horizon=10, sample_count=6
        post_resp = client.post(
            "/api/kronos/forecasts",
            json={
                "source": "ashare",
                "symbol": "300725",
                "timeframe": "1d",
                "pred_len": 10,
                "sample_count": 6,
            },
        )
        assert post_resp.status_code == 200
        created = post_resp.json()
        job_id = created["job_id"]
        assert job_id
        assert created["cached"] is False
        assert created["pred_len"] == 10
        assert created["sample_count"] == 6
        assert created["lookback"] == 400

        # Stream full SSE lifecycle
        stream_resp = client.get(f"/api/kronos/forecasts/{job_id}/stream")
        assert stream_resp.status_code == 200
        assert stream_resp.headers["content-type"].startswith("text/event-stream")
        frames = _parse_sse(stream_resp.text)
        events = [ev for _, ev, _ in frames]
        assert events == [
            "queued",
            "fetching_bars",
            "loading_model",
            "predicting",
            "completed",
        ]

        completed_data = frames[-1][2]
        assert completed_data["cached"] is False
        result = completed_data["result"]
        assert result["lookback_used"] == 400
        assert result["k1_ts_open_ms"] == chart_k1_ts_ms
        assert len(result["predicted_bars"]) == 10
        assert len(result["quantiles"]) == 10
        assert all(b["ts_open_ms"] > chart_k1_ts_ms for b in result["predicted_bars"])
        assert len(backend.predict_calls) == 1
        assert backend.predict_calls[0].ohlcv_history.shape == (400, 6)
        # Amount column (index 5) preserved from closed A-share bars
        assert float(backend.predict_calls[0].ohlcv_history[-1, 5]) > 0.0

        # Snapshot endpoint returns full completed result
        snap_resp = client.get(f"/api/kronos/forecasts/{job_id}")
        assert snap_resp.status_code == 200
        snap = snap_resp.json()
        assert snap["status"] == "completed"
        assert snap["current_stage"] == "completed"
        assert snap["cached"] is False
        assert snap["result"]["k1_ts_open_ms"] == chart_k1_ts_ms
        assert snap["error"] is None

        # Sticky reconnect replay via Last-Event-ID & after_id only returns events strictly after cursor
        second_id = frames[1][0]
        replay_hdr = client.get(
            f"/api/kronos/forecasts/{job_id}/stream",
            headers={"Last-Event-ID": str(second_id)},
        )
        assert replay_hdr.status_code == 200
        replay_frames = _parse_sse(replay_hdr.text)
        assert [ev for _, ev, _ in replay_frames] == ["loading_model", "predicting", "completed"]
        assert all(eid > second_id for eid, _, _ in replay_frames)

        replay_q = client.get(
            f"/api/kronos/forecasts/{job_id}/stream",
            params={"after_id": frames[-2][0]},
        )
        assert replay_q.status_code == 200
        assert [ev for _, ev, _ in _parse_sse(replay_q.text)] == ["completed"]

        # Chart klines request still respects 60 bars independently
        chart_again = client.get(
            "/api/market/klines",
            params={"source": "ashare", "symbol": "300725", "tf": "1d", "bars": 60},
        )
        assert chart_again.status_code == 200
        assert chart_again.json()["bar_count"] == 60
        assert ds.requested_ns[-1] < 400


def test_forecast_short_history_degradation_and_large_mini_lookback_and_context_clamp(
    tmp_path: Path,
) -> None:
    # 1. Short history (35 closed + 1 forming on 1h) gracefully degrades from default 400 lookback
    short_bars = _make_ashare_bars_newest_first(35, include_forming_head=True)
    short_backend = _FakeForecastBackend(available=True, resolved_device="cpu")
    app_short, _ = _build_app(tmp_path / "short", bars=short_bars, backend=short_backend)
    with TestClient(app_short) as client:
        r = client.post(
            "/api/kronos/forecasts",
            json={"source": "ashare", "symbol": "000001", "timeframe": "1h", "pred_len": 5},
        )
        assert r.status_code == 200
        job_id = r.json()["job_id"]
        done = _wait_for_terminal(client, job_id)
        assert done["status"] == "completed"
        assert done["result"]["lookback_requested"] == 400
        assert done["result"]["lookback_used"] == 35
        assert short_backend.predict_calls[0].ohlcv_history.shape == (35, 6)

    # 2. Kronos-mini supports lookback > 500 (e.g., 720 bars without 500-bar chart clamp),
    #    while Kronos-small clamps lookback=800 to its 512 max_context
    long_bars = _make_ashare_bars_newest_first(820, include_forming_head=False)
    long_backend = _FakeForecastBackend(available=True, resolved_device="cpu")
    app_long, _ = _build_app(tmp_path / "long", bars=long_bars, backend=long_backend)
    with TestClient(app_long) as client:
        r_mini = client.post(
            "/api/kronos/forecasts",
            json={
                "source": "ashare",
                "symbol": "600519",
                "timeframe": "1d",
                "model_size": "mini",
                "lookback": 720,
                "pred_len": 5,
                "sample_count": 3,
            },
        )
        assert r_mini.status_code == 200
        done_mini = _wait_for_terminal(client, r_mini.json()["job_id"])
        assert done_mini["status"] == "completed"
        assert done_mini["result"]["lookback_used"] == 720
        assert long_backend.predict_calls[0].ohlcv_history.shape == (720, 6)

        r_small = client.post(
            "/api/kronos/forecasts",
            json={
                "source": "ashare",
                "symbol": "600519",
                "timeframe": "1d",
                "model_size": "small",
                "lookback": 800,
                "pred_len": 5,
                "sample_count": 3,
            },
        )
        assert r_small.status_code == 200
        done_small = _wait_for_terminal(client, r_small.json()["job_id"])
        assert done_small["status"] == "completed"
        assert done_small["result"]["lookback_used"] == 512
        assert long_backend.predict_calls[1].ohlcv_history.shape == (512, 6)


def test_forecast_exact_cache_hits_and_force_refresh(tmp_path: Path) -> None:
    bars = _make_ashare_bars_newest_first(60)
    backend = _FakeForecastBackend(available=True, resolved_device="cpu")
    app, ds = _build_app(tmp_path, bars=bars, backend=backend)

    with TestClient(app) as client:
        base_payload = {
            "source": "ashare",
            "symbol": "300725",
            "timeframe": "1d",
            "pred_len": 10,
            "sample_count": 5,
        }
        # 1. Cold miss executes inference once
        r1 = client.post("/api/kronos/forecasts", json=base_payload)
        assert r1.status_code == 200
        done1 = _wait_for_terminal(client, r1.json()["job_id"])
        assert done1["status"] == "completed"
        assert done1["cached"] is False
        assert len(backend.predict_calls) == 1
        k1_ts_ms = done1["result"]["k1_ts_open_ms"]
        fetches_after_r1 = len(ds.requested_ns)

        # 2. Exact hit WITH k1_ts_open_ms shortcuts immediately (zero market fetch & zero inference)
        r2 = client.post(
            "/api/kronos/forecasts",
            json={**base_payload, "k1_ts_open_ms": k1_ts_ms},
        )
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["cached"] is True
        assert b2["status"] == "completed"
        assert b2["result"] == done1["result"]
        assert len(backend.predict_calls) == 1
        assert len(ds.requested_ns) == fetches_after_r1
        # SSE replay still works uniformly for cached shortcut jobs
        sse2 = _parse_sse(client.get(f"/api/kronos/forecasts/{b2['job_id']}/stream").text)
        assert [ev for _, ev, _ in sse2] == ["queued", "completed"]
        assert sse2[-1][2]["cached"] is True

        # 3. Exact hit WITHOUT k1_ts_open_ms checks live K1 and skips loading_model/predicting
        r3 = client.post("/api/kronos/forecasts", json=base_payload)
        assert r3.status_code == 200
        sse3 = _parse_sse(client.get(f"/api/kronos/forecasts/{r3.json()['job_id']}/stream").text)
        assert [ev for _, ev, _ in sse3] == ["queued", "fetching_bars", "completed"]
        assert sse3[-1][2]["cached"] is True
        assert len(backend.predict_calls) == 1
        done3 = client.get(f"/api/kronos/forecasts/{r3.json()['job_id']}").json()
        assert done3["cached"] is True
        assert done3["result"] == done1["result"]

        # 4. force_refresh=True bypasses cache and invokes backend again
        r4 = client.post(
            "/api/kronos/forecasts",
            json={**base_payload, "k1_ts_open_ms": k1_ts_ms, "force_refresh": True},
        )
        assert r4.status_code == 200
        assert r4.json()["cached"] is False
        done4 = _wait_for_terminal(client, r4.json()["job_id"])
        assert done4["status"] == "completed"
        assert done4["cached"] is False
        assert len(backend.predict_calls) == 2

        # 5. Different sample_count misses exact cache
        r5 = client.post(
            "/api/kronos/forecasts",
            json={**base_payload, "sample_count": 8, "k1_ts_open_ms": k1_ts_ms},
        )
        assert r5.status_code == 200
        assert r5.json()["cached"] is False
        done5 = _wait_for_terminal(client, r5.json()["job_id"])
        assert done5["status"] == "completed"
        assert len(backend.predict_calls) == 3


def test_forecast_cooperative_cancellation_stops_inference_cleanly(tmp_path: Path) -> None:
    entered_predict = threading.Event()

    def _cancellable_predict(
        req: KronosBackendPredictRequest, cancel_token: CancelToken | None
    ) -> np.ndarray:
        _ = req
        entered_predict.set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if cancel_token is not None and cancel_token.is_set():
                raise KronosCancelledError("cancelled during inference")
            time.sleep(0.01)
        raise AssertionError("Expected cancel_token to be set during inference")

    backend = _FakeForecastBackend(
        available=True,
        resolved_device="cpu",
        predict_hook=_cancellable_predict,
    )
    app, _ = _build_app(tmp_path, bars=_make_ashare_bars_newest_first(60), backend=backend)

    with TestClient(app) as client:
        r = client.post(
            "/api/kronos/forecasts",
            json={"source": "ashare", "symbol": "000001", "timeframe": "1d", "pred_len": 10},
        )
        assert r.status_code == 200
        job_id = r.json()["job_id"]
        assert entered_predict.wait(timeout=3.0), "Worker never entered predict_trajectories"

        cancel_resp = client.post(f"/api/kronos/forecasts/{job_id}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["job_id"] == job_id
        assert cancel_resp.json()["cancelled"] is True

        done = _wait_for_terminal(client, job_id)
        assert done["status"] == "cancelled"
        assert done["current_stage"] == "cancelled"
        assert done["result"] is None

        sse_frames = _parse_sse(client.get(f"/api/kronos/forecasts/{job_id}/stream").text)
        events = [ev for _, ev, _ in sse_frames]
        assert events[-1] == "cancelled"
        assert "predicting" in events
        # Cancelled run must not pollute LRU cache
        assert app.state.kronos_service.core.cache_size == 0


def test_forecast_missing_deps_error_envelopes_and_secret_redaction(tmp_path: Path) -> None:
    # 1. Default app without [kronos] deps returns 503 structured error envelope on POST /forecasts
    app_no_deps, _ = _build_app(tmp_path / "nodeps", backend=None)
    with TestClient(app_no_deps) as client:
        r_503 = client.post(
            "/api/kronos/forecasts",
            json={"source": "ashare", "symbol": "000001", "timeframe": "1d"},
        )
        assert r_503.status_code == 503
        err = r_503.json()["error"]
        assert err["code"] == "kronos_dependencies_missing"
        assert set(err["detail"]["missing_packages"]) == set(KRONOS_REQUIRED_PACKAGES)
        assert ".[kronos]" in err["detail"]["install_hint"]

    # 2. Worker failure redacts active secrets and surfaces structured error in SSE + snapshot
    from pa_agent.kronos import KronosModelLoadError

    secret_leak_backend = _FakeForecastBackend(
        available=True,
        preload_error=KronosModelLoadError(
            "Download failed with leaked key sk-secret-kronos-test-9999"
        ),
    )
    app_err, _ = _build_app(
        tmp_path / "err",
        bars=_make_ashare_bars_newest_first(60),
        backend=secret_leak_backend,
    )
    with TestClient(app_err) as client:
        r_job = client.post(
            "/api/kronos/forecasts",
            json={"source": "ashare", "symbol": "000001", "timeframe": "1d"},
        )
        assert r_job.status_code == 200
        job_id = r_job.json()["job_id"]
        done = _wait_for_terminal(client, job_id)
        assert done["status"] == "failed"
        assert done["current_stage"] == "failed"
        assert done["error"]["code"] == "kronos_model_load_failed"
        assert "sk-secret-kronos-test-9999" not in json.dumps(done)

        sse_text = client.get(f"/api/kronos/forecasts/{job_id}/stream").text
        assert "sk-secret-kronos-test-9999" not in sse_text
        events = [ev for _, ev, _ in _parse_sse(sse_text)]
        assert events[-1] == "failed"

        # 3. Unknown job_id -> 404 uniform envelope across GET/stream/cancel
        for method, path in (
            ("GET", "/api/kronos/forecasts/nonexistent-job"),
            ("GET", "/api/kronos/forecasts/nonexistent-job/stream"),
            ("POST", "/api/kronos/forecasts/nonexistent-job/cancel"),
        ):
            resp = client.request(method, path)
            assert resp.status_code == 404
            assert resp.json()["error"]["code"] == "kronos_job_not_found"

        # 4. Invalid source & out-of-range pred_len -> 400 / 422 uniform envelopes
        r_src = client.post(
            "/api/kronos/forecasts",
            json={"source": "mt5", "symbol": "XAUUSD", "timeframe": "1d"},
        )
        assert r_src.status_code == 400
        assert r_src.json()["error"]["code"] == "invalid_source"

        r_bad = client.post(
            "/api/kronos/forecasts",
            json={"source": "ashare", "symbol": "000001", "timeframe": "1d", "pred_len": 999},
        )
        assert r_bad.status_code == 422
        assert r_bad.json()["error"]["code"] == "validation_error"

    # 5. Insufficient closed bars (< 10) fails cleanly with kronos_validation_error
    app_tiny, _ = _build_app(
        tmp_path / "tiny",
        bars=_make_ashare_bars_newest_first(6),
        backend=_FakeForecastBackend(available=True),
    )
    with TestClient(app_tiny) as client:
        r_tiny = client.post(
            "/api/kronos/forecasts",
            json={"source": "ashare", "symbol": "000001", "timeframe": "1d"},
        )
        assert r_tiny.status_code == 200
        done_tiny = _wait_for_terminal(client, r_tiny.json()["job_id"])
        assert done_tiny["status"] == "failed"
        assert done_tiny["error"]["code"] == "kronos_validation_error"


def test_forecast_routes_enforce_adaptive_auth_middleware(tmp_path: Path) -> None:
    backend = _FakeForecastBackend(available=True, resolved_device="cpu")
    app, _ = _build_app(
        tmp_path,
        bars=_make_ashare_bars_newest_first(40),
        backend=backend,
        password="kronos-auth-password",
    )

    with TestClient(app) as client:
        for method, path, body in (
            ("POST", "/api/kronos/forecasts", {"source": "ashare", "symbol": "000001", "timeframe": "1d"}),
            ("GET", "/api/kronos/forecasts/any-id", None),
            ("GET", "/api/kronos/forecasts/any-id/stream", None),
            ("POST", "/api/kronos/forecasts/any-id/cancel", None),
        ):
            r = client.request(method, path, json=body)
            assert r.status_code == 401, f"{method} {path} must require auth"
            assert r.json()["error"]["code"] == "unauthorized"

        login = client.post("/api/auth/login", json={"password": "kronos-auth-password"})
        assert login.status_code == 200

        created = client.post(
            "/api/kronos/forecasts",
            json={"source": "ashare", "symbol": "000001", "timeframe": "1d", "pred_len": 5},
        )
        assert created.status_code == 200
        job_id = created.json()["job_id"]
        done = _wait_for_terminal(client, job_id)
        assert done["status"] == "completed"


def test_kronos_web_service_run_or_reuse_forecast_helper_for_preflight(tmp_path: Path) -> None:
    bars = _make_ashare_bars_newest_first(50)
    backend = _FakeForecastBackend(available=True, resolved_device="cpu")
    app, _ = _build_app(tmp_path, bars=bars, backend=backend)

    kronos_web = app.state.kronos_service
    stages: list[str] = []

    res1, cached1 = kronos_web.run_or_reuse_forecast(
        source="ashare",
        symbol="300725",
        timeframe="1d",
        pred_len=20,
        sample_count=12,
        reuse_analysis_cache=True,
        on_stage=lambda stage, _msg, _meta: stages.append(stage),
    )
    assert cached1 is False
    assert stages == ["fetching_bars", "loading_model", "predicting"]
    assert len(backend.predict_calls) == 1

    # Downstream T3 analysis preflight reuses matching (source, symbol, exchange, timeframe, k1_ts_open_ms, model_size, pred_len)
    # even when default sample_count differs from the standalone run's sample_count
    stages.clear()
    res2, cached2 = kronos_web.run_or_reuse_forecast(
        source="ashare",
        symbol="300725",
        timeframe="1d",
        k1_ts_open_ms=res1.k1_ts_open_ms,
        pred_len=20,
        sample_count=10,
        reuse_analysis_cache=True,
        on_stage=lambda stage, _msg, _meta: stages.append(stage),
    )
    assert cached2 is True
    assert res2 == res1
    assert stages == []
    assert len(backend.predict_calls) == 1

