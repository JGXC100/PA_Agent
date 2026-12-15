"""Integration tests for Web Settings Kronos config and /api/kronos lifecycle endpoints."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from pa_agent.config.settings import (
    AIProviderSettings,
    KronosModelSize,
    KronosSettings,
    Settings,
    load_settings,
    save_settings,
)
from pa_agent.kronos import (
    KRONOS_INSTALL_HINT,
    KRONOS_REQUIRED_PACKAGES,
    KronosBackendPredictRequest,
    KronosBackendPredictResponse,
    KronosBackendStatus,
    KronosDependencyError,
    KronosDeviceError,
    KronosModelLoadError,
    KronosPreloadResult,
    KronosService,
    KronosUnloadResult,
    PyTorchKronosBackend,
)
from pa_agent.util.threading import CancelToken
from pa_agent.web.app import create_app
from pa_agent.web.auth import resolve_auth_config
from pa_agent.web.kronos_service import KronosWebService
from pa_agent.web.routes.settings import SettingsService


class _FakeWebKronosBackend:
    """Controllable KronosInferenceBackend double for HTTP API tests."""

    def __init__(
        self,
        *,
        available: bool = True,
        resolved_device: str = "mps",
        preload_error: Exception | None = None,
    ) -> None:
        self.available = available
        self.resolved_device = resolved_device
        self.preload_error = preload_error
        self.loaded_model: KronosModelSize | None = None
        self.loaded_device: str | None = None
        self.loaded_weight_source: str | None = None
        self.last_preload_settings: KronosSettings | None = None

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
            loaded_weight_source=self.loaded_weight_source,
        )

    def preload(
        self,
        settings: KronosSettings,
        *,
        model_size: KronosModelSize | None = None,
        cancel_token: CancelToken | None = None,
    ) -> KronosPreloadResult:
        self.last_preload_settings = settings.model_copy(deep=True)
        if self.preload_error is not None:
            raise self.preload_error
        if not self.available:
            raise KronosDependencyError(KRONOS_REQUIRED_PACKAGES)
        target = model_size or settings.model_size
        weight_source = (
            f"local:{settings.local_model_dir}"
            if settings.local_model_dir
            else f"mirror:{settings.hf_endpoint}"
            if settings.hf_endpoint
            else "huggingface:https://huggingface.co"
        )
        already = (
            self.loaded_model == target
            and self.loaded_device == self.resolved_device
            and self.loaded_weight_source == weight_source
        )
        self.loaded_model = target
        self.loaded_device = self.resolved_device
        self.loaded_weight_source = weight_source
        return KronosPreloadResult(
            ok=True,
            model_size=target,
            resolved_device=self.resolved_device,
            weight_source=weight_source,
            already_loaded=already,
            load_time_ms=0 if already else 42,
            message=f"Kronos-{target} ready on {self.resolved_device}",
        )

    def unload(self) -> KronosUnloadResult:
        prev_model = self.loaded_model
        prev_device = self.loaded_device
        was_loaded = prev_model is not None
        self.loaded_model = None
        self.loaded_device = None
        self.loaded_weight_source = None
        return KronosUnloadResult(
            ok=True,
            unloaded=was_loaded,
            previous_model_size=prev_model,
            previous_device=prev_device,
            message="unloaded" if was_loaded else "idle",
        )

    def predict_trajectories(
        self,
        request: KronosBackendPredictRequest,
        *,
        cancel_token: CancelToken | None = None,
    ) -> KronosBackendPredictResponse:
        raise AssertionError("predict_trajectories not expected in lifecycle tests")


def _make_app(
    tmp_path: Path,
    *,
    kronos_service: Any = None,
    password: str = "",
):
    settings_path = tmp_path / "settings.json"
    if not settings_path.exists():
        save_settings(
            Settings(
                provider=AIProviderSettings(
                    model="deepseek-flash",
                    base_url="https://api.deepseek.com",
                    api_key="sk-keep-me-secret-4321",
                )
            ),
            settings_path,
        )
    cfg = resolve_auth_config(
        host="127.0.0.1",
        password=password,
        session_secret="kronos-web-test-secret",
        secret_path=tmp_path / ".web_secret",
    )
    settings_svc = SettingsService(settings_path=settings_path)
    app = create_app(
        auth_config=cfg,
        settings_service=settings_svc,
        kronos_service=kronos_service,
        static_dir=None,
    )
    return app, settings_path


def test_settings_api_round_trips_kronos_config_and_validates_inputs(tmp_path: Path) -> None:
    app, settings_path = _make_app(tmp_path, kronos_service=KronosService(backend=_FakeWebKronosBackend()))

    with TestClient(app) as client:
        # 1. GET returns backward-compatible defaults
        get_resp = client.get("/api/settings")
        assert get_resp.status_code == 200
        k_default = get_resp.json()["kronos"]
        assert k_default == {
            "model_size": "small",
            "device": "auto",
            "lookback": 400,
            "pred_len": 20,
            "sample_count": 10,
            "temperature": 1.0,
            "top_p": 0.9,
            "inject_into_analysis": False,
            "hf_endpoint": "",
            "local_model_dir": "",
        }

        # 2. PUT persists all 10 Kronos fields and preserves API key
        put_resp = client.put(
            "/api/settings",
            json={
                "kronos": {
                    "model_size": "mini",
                    "device": "mps",
                    "lookback": 1024,
                    "pred_len": 30,
                    "sample_count": 12,
                    "temperature": 0.85,
                    "top_p": 0.95,
                    "inject_into_analysis": True,
                    "hf_endpoint": "https://hf-mirror.com",
                    "local_model_dir": "/data/kronos",
                }
            },
        )
        assert put_resp.status_code == 200
        assert "sk-keep-me-secret-4321" not in put_resp.text
        updated_k = put_resp.json()["kronos"]
        assert updated_k["model_size"] == "mini"
        assert updated_k["device"] == "mps"
        assert updated_k["lookback"] == 1024
        assert updated_k["pred_len"] == 30
        assert updated_k["sample_count"] == 12
        assert updated_k["temperature"] == 0.85
        assert updated_k["top_p"] == 0.95
        assert updated_k["inject_into_analysis"] is True
        assert updated_k["hf_endpoint"] == "https://hf-mirror.com"
        assert updated_k["local_model_dir"] == "/data/kronos"

        # Verify persisted on disk via shared load_settings
        reloaded = load_settings(settings_path)
        assert reloaded.kronos.model_size == "mini"
        assert reloaded.kronos.hf_endpoint == "https://hf-mirror.com"
        assert reloaded.kronos.local_model_dir == "/data/kronos"
        assert reloaded.provider.api_key == "sk-keep-me-secret-4321"

        # 3. Invalid hf_endpoint -> 422 uniform JSON error envelope
        bad_ep = client.put(
            "/api/settings",
            json={"kronos": {"hf_endpoint": "ftp://invalid-mirror.local"}},
        )
        assert bad_ep.status_code == 422
        assert bad_ep.json()["error"]["code"] == "invalid_kronos_config"

        # 4. Control character in local_model_dir -> 422 uniform JSON error envelope
        bad_dir = client.put(
            "/api/settings",
            json={"kronos": {"local_model_dir": "/tmp/evil\x00dir"}},
        )
        assert bad_dir.status_code == 422
        assert bad_dir.json()["error"]["code"] == "invalid_kronos_config"

        # 5. Out-of-range numeric parameter -> 422 validation_error
        bad_num = client.put(
            "/api/settings",
            json={"kronos": {"sample_count": 99}},
        )
        assert bad_num.status_code == 422
        assert bad_num.json()["error"]["code"] == "validation_error"


def test_kronos_status_preload_and_unload_endpoints_lifecycle(tmp_path: Path) -> None:
    backend = _FakeWebKronosBackend(available=True, resolved_device="mps")
    app, _ = _make_app(tmp_path, kronos_service=KronosService(backend=backend))

    with TestClient(app) as client:
        # 1. Initial status: ready, unloaded
        s0 = client.get("/api/kronos/status")
        assert s0.status_code == 200
        body0 = s0.json()
        assert body0["available"] is True
        assert body0["missing_packages"] == []
        assert body0["resolved_device"] == "mps"
        assert body0["loaded"] is False
        assert body0["model_size"] == "small"

        # 2. Preload with draft override (mirror preset + mini model)
        p1 = client.post(
            "/api/kronos/preload",
            json={"model_size": "mini", "hf_endpoint": "https://hf-mirror.com"},
        )
        assert p1.status_code == 200
        p1_body = p1.json()
        assert p1_body["ok"] is True
        assert p1_body["model_size"] == "mini"
        assert p1_body["resolved_device"] == "mps"
        assert p1_body["weight_source"] == "mirror:https://hf-mirror.com"
        assert p1_body["already_loaded"] is False
        assert backend.last_preload_settings is not None
        assert backend.last_preload_settings.hf_endpoint == "https://hf-mirror.com"

        # 3. Status reflects loaded model
        s1 = client.get("/api/kronos/status")
        assert s1.status_code == 200
        assert s1.json()["loaded"] is True
        assert s1.json()["loaded_model_size"] == "mini"
        assert s1.json()["loaded_device"] == "mps"

        # 4. Unload releases weights and status returns to unloaded
        u1 = client.post("/api/kronos/unload")
        assert u1.status_code == 200
        assert u1.json()["ok"] is True
        assert u1.json()["unloaded"] is True
        assert u1.json()["previous_model_size"] == "mini"

        s2 = client.get("/api/kronos/status")
        assert s2.status_code == 200
        assert s2.json()["loaded"] is False


def test_kronos_endpoints_gracefully_report_missing_deps_and_map_errors(tmp_path: Path) -> None:
    # 1. Default app without PyTorch installed degrades cleanly with 200 on status and 503 on preload
    app_default, _ = _make_app(tmp_path)
    with TestClient(app_default) as client:
        st = client.get("/api/kronos/status")
        assert st.status_code == 200
        st_body = st.json()
        assert st_body["available"] is False
        assert set(st_body["missing_packages"]) == set(KRONOS_REQUIRED_PACKAGES)
        assert st_body["install_hint"] == KRONOS_INSTALL_HINT

        pl = client.post("/api/kronos/preload")
        assert pl.status_code == 503
        err = pl.json()["error"]
        assert err["code"] == "kronos_dependencies_missing"
        assert KRONOS_INSTALL_HINT in err["message"]
        assert set(err["detail"]["missing_packages"]) == set(KRONOS_REQUIRED_PACKAGES)

        un = client.post("/api/kronos/unload")
        assert un.status_code == 200
        assert un.json()["unloaded"] is False

    # 2. Device error -> 400 uniform envelope
    bad_dev_backend = _FakeWebKronosBackend(
        preload_error=KronosDeviceError("CUDA unavailable on this host")
    )
    app_dev, _ = _make_app(tmp_path / "dev", kronos_service=KronosService(backend=bad_dev_backend))
    with TestClient(app_dev) as client:
        r_dev = client.post("/api/kronos/preload", json={"device": "cuda"})
        assert r_dev.status_code == 400
        assert r_dev.json()["error"]["code"] == "kronos_device_unavailable"

    # 3. Model load error -> 502 uniform envelope
    bad_load_backend = _FakeWebKronosBackend(
        preload_error=KronosModelLoadError("Network timeout reaching huggingface.co")
    )
    app_load, _ = _make_app(tmp_path / "load", kronos_service=KronosService(backend=bad_load_backend))
    with TestClient(app_load) as client:
        r_load = client.post("/api/kronos/preload")
        assert r_load.status_code == 502
        assert r_load.json()["error"]["code"] == "kronos_model_load_failed"

        # 4. Invalid draft hf_endpoint on preload -> 422 uniform envelope
        r_bad = client.post("/api/kronos/preload", json={"hf_endpoint": "not-a-url"})
        assert r_bad.status_code == 422
        assert r_bad.json()["error"]["code"] == "invalid_kronos_config"


def test_kronos_routes_enforce_adaptive_auth_middleware(tmp_path: Path) -> None:
    backend = _FakeWebKronosBackend(available=True, resolved_device="cpu")
    app, _ = _make_app(
        tmp_path,
        kronos_service=KronosService(backend=backend),
        password="super-secret-web-pass",
    )

    with TestClient(app) as client:
        # Unauthenticated calls all fail with 401 unauthorized JSON envelope
        for method, path in (
            ("GET", "/api/kronos/status"),
            ("POST", "/api/kronos/preload"),
            ("POST", "/api/kronos/unload"),
        ):
            r = client.request(method, path)
            assert r.status_code == 401, f"{method} {path} should require auth"
            assert r.json()["error"]["code"] == "unauthorized"

        # After login, all Kronos endpoints succeed
        login = client.post("/api/auth/login", json={"password": "super-secret-web-pass"})
        assert login.status_code == 200

        assert client.get("/api/kronos/status").status_code == 200
        assert client.post("/api/kronos/preload").status_code == 200
        assert client.post("/api/kronos/unload").status_code == 200


def test_kronos_status_endpoint_responds_immediately_while_preload_downloads(
    tmp_path: Path,
) -> None:
    download_started = threading.Event()
    download_release = threading.Event()

    class _SlowDownloadRuntime:
        def missing_packages(self) -> tuple[str, ...]:
            return ()

        def probe_devices(self) -> tuple[bool, bool]:
            return False, False

        def snapshot_download(self, repo_id: str, *, endpoint: str | None) -> str:
            _ = (repo_id, endpoint)
            download_started.set()
            download_release.wait(timeout=5.0)
            return "/fake-cache/model"

        def load_from_local_dir(
            self, *, tokenizer_dir: str, model_dir: str, device: str
        ) -> tuple[Any, Any]:
            return (tokenizer_dir, device), (model_dir, device)

        def release_device_cache(self, device: str) -> None:
            _ = device

        def run_autoregressive_trajectories(self, **_kwargs: Any) -> Any:
            raise AssertionError("not expected")

    core_service = KronosService(backend=PyTorchKronosBackend(runtime=_SlowDownloadRuntime()))
    app, _ = _make_app(tmp_path, kronos_service=core_service)

    preload_errors: list[BaseException] = []

    def _run_preload() -> None:
        try:
            core_service.preload(KronosSettings())
        except BaseException as exc:  # pragma: no cover
            preload_errors.append(exc)

    with TestClient(app) as client:
        bg = threading.Thread(target=_run_preload, daemon=True)
        bg.start()
        try:
            assert download_started.wait(timeout=2.0)
            box: dict[str, Any] = {}

            def _hit_status() -> None:
                box["resp"] = client.get("/api/kronos/status")

            probe = threading.Thread(target=_hit_status, daemon=True)
            probe.start()
            probe.join(timeout=0.5)
            assert not probe.is_alive(), "GET /api/kronos/status blocked while preload download ran"
            assert box["resp"].status_code == 200
            assert box["resp"].json()["available"] is True
        finally:
            download_release.set()
            bg.join(timeout=2.0)
    assert not preload_errors


def test_kronos_preload_enforces_timeout_returns_504_and_signals_cancel(
    tmp_path: Path,
) -> None:
    started = threading.Event()
    release = threading.Event()
    seen_tokens: list[CancelToken | None] = []

    class _HangingPreloadBackend(_FakeWebKronosBackend):
        def preload(
            self,
            settings: KronosSettings,
            *,
            model_size: KronosModelSize | None = None,
            cancel_token: CancelToken | None = None,
        ) -> KronosPreloadResult:
            seen_tokens.append(cancel_token)
            started.set()
            release.wait(timeout=5.0)
            return super().preload(settings, model_size=model_size, cancel_token=cancel_token)

    backend = _HangingPreloadBackend(available=True, resolved_device="cpu")
    app, _ = _make_app(tmp_path / "req_timeout", kronos_service=KronosService(backend=backend))

    with TestClient(app) as client:
        # 1. Invalid timeout_s rejected cleanly with 422
        bad = client.post("/api/kronos/preload", json={"timeout_s": 0})
        assert bad.status_code == 422
        assert bad.json()["error"]["code"] == "validation_error"

        # 2. Request-level timeout_s bounds slow preload with 504 kronos_preload_timeout
        t0 = time.monotonic()
        try:
            resp = client.post("/api/kronos/preload", json={"timeout_s": 0.05})
            elapsed = time.monotonic() - t0
            assert resp.status_code == 504
            err = resp.json()["error"]
            assert err["code"] == "kronos_preload_timeout"
            assert err["detail"]["timeout_s"] == 0.05
            assert elapsed < 1.5
            assert started.is_set()
            assert seen_tokens and seen_tokens[-1] is not None
            assert seen_tokens[-1].is_set()
        finally:
            release.set()

    # 3. Service-level default preload_timeout_s bounds preload even without request override
    started2 = threading.Event()
    release2 = threading.Event()

    class _HangingPreloadBackend2(_FakeWebKronosBackend):
        def preload(
            self,
            settings: KronosSettings,
            *,
            model_size: KronosModelSize | None = None,
            cancel_token: CancelToken | None = None,
        ) -> KronosPreloadResult:
            started2.set()
            release2.wait(timeout=5.0)
            return super().preload(settings, model_size=model_size, cancel_token=cancel_token)

    settings_path2 = tmp_path / "svc_timeout" / "settings.json"
    settings_path2.parent.mkdir(parents=True, exist_ok=True)
    save_settings(Settings(), settings_path2)
    web_svc = KronosWebService(
        kronos_service=KronosService(backend=_HangingPreloadBackend2()),
        settings_service=SettingsService(settings_path=settings_path2),
        preload_timeout_s=0.05,
    )
    app2, _ = _make_app(tmp_path / "svc_timeout", kronos_service=web_svc)
    with TestClient(app2) as client2:
        try:
            resp2 = client2.post("/api/kronos/preload")
            assert resp2.status_code == 504
            assert resp2.json()["error"]["code"] == "kronos_preload_timeout"
            assert started2.is_set()
        finally:
            release2.set()
