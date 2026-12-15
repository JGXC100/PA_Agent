"""Unit tests for PyTorchKronosBackend readiness, device resolution, weight precedence, and singleton cache."""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pytest

from pa_agent.config.settings import KronosSettings
from pa_agent.data.base import KlineBar
from pa_agent.kronos import (
    KRONOS_INSTALL_HINT,
    KRONOS_REQUIRED_PACKAGES,
    KronosCancelledError,
    KronosDependencyError,
    KronosDeviceError,
    KronosError,
    KronosErrorCode,
    KronosModelLoadError,
    KronosService,
    KronosValidationError,
    PyTorchKronosBackend,
)
from pa_agent.util.threading import CancelToken


class _FakeLoadedObj:
    def __init__(self, tag: str, device: str) -> None:
        self.tag = tag
        self.device = device
        self.eval_called = False


class _FakeTorchRuntime:
    """Simulated external PyTorch/HF runtime to exercise real PyTorchKronosBackend logic without torch."""

    def __init__(
        self,
        *,
        missing_packages: tuple[str, ...] = (),
        cuda_available: bool = False,
        mps_available: bool = False,
        download_started: threading.Event | None = None,
        download_release: threading.Event | None = None,
        inference_started: threading.Event | None = None,
        inference_release: threading.Event | None = None,
    ) -> None:
        self._missing = missing_packages
        self.cuda_available = cuda_available
        self.mps_available = mps_available
        self._download_started = download_started
        self._download_release = download_release
        self._inference_started = inference_started
        self._inference_release = inference_release
        self.snapshot_downloads: list[tuple[str, str | None]] = []
        self.local_loads: list[tuple[str, str, str]] = []  # (kind, path, device)
        self.released_devices: list[str] = []
        self.inference_calls: list[dict[str, Any]] = []

    def missing_packages(self) -> tuple[str, ...]:
        return self._missing

    def probe_devices(self) -> tuple[bool, bool]:
        return self.cuda_available, self.mps_available

    def snapshot_download(self, repo_id: str, *, endpoint: str | None) -> str:
        self.snapshot_downloads.append((repo_id, endpoint))
        if self._download_started is not None:
            self._download_started.set()
        if self._download_release is not None:
            self._download_release.wait(timeout=5.0)
        return f"/fake-cache/{repo_id.replace('/', '--')}"

    def load_from_local_dir(
        self,
        *,
        tokenizer_dir: str,
        model_dir: str,
        device: str,
    ) -> tuple[Any, Any]:
        self.local_loads.append(("tokenizer", tokenizer_dir, device))
        self.local_loads.append(("model", model_dir, device))
        tok = _FakeLoadedObj(tokenizer_dir, device)
        mdl = _FakeLoadedObj(model_dir, device)
        tok.eval_called = True
        mdl.eval_called = True
        return tok, mdl

    def release_device_cache(self, device: str) -> None:
        self.released_devices.append(device)

    def run_autoregressive_trajectories(
        self,
        *,
        tokenizer: Any,
        model: Any,
        x_norm: np.ndarray,
        x_stamp: np.ndarray,
        y_stamp: np.ndarray,
        max_context: int,
        pred_len: int,
        temperature: float,
        top_p: float,
        sample_count: int,
        device: str,
        cancel_token: CancelToken | None = None,
    ) -> np.ndarray:
        if self._inference_started is not None:
            self._inference_started.set()
        if self._inference_release is not None:
            self._inference_release.wait(timeout=5.0)
        self.inference_calls.append(
            {
                "tokenizer": tokenizer,
                "model": model,
                "x_norm_shape": x_norm.shape,
                "x_stamp_shape": x_stamp.shape,
                "y_stamp_shape": y_stamp.shape,
                "max_context": max_context,
                "pred_len": pred_len,
                "sample_count": sample_count,
                "device": device,
            }
        )
        # Return zero-mean normalized predictions -> denormalized should recover x_mean
        return np.zeros((sample_count, pred_len, 6), dtype=np.float32)


def _sample_bars(n: int = 15) -> list[KlineBar]:
    base_ts = 1_772_323_200_000.0  # 2026-03-01 UTC
    bars = [
        KlineBar(
            seq=n - i,
            ts_open=base_ts + i * 86_400_000.0,
            open=100.0 + i,
            high=102.0 + i,
            low=99.0 + i,
            close=101.0 + i,
            volume=0.0,
            amount=0.0,
            closed=True,
        )
        for i in range(n)
    ]
    bars.reverse()
    return bars


def test_default_backend_degrades_gracefully_when_optional_deps_missing() -> None:
    """In default CI env (no torch), KronosService reports missing deps cleanly with zero torch import."""
    service = KronosService()
    settings = KronosSettings()

    status = service.get_status(settings)
    assert status.available is False
    assert set(status.missing_packages) == set(KRONOS_REQUIRED_PACKAGES)
    assert status.install_hint == KRONOS_INSTALL_HINT
    assert status.loaded is False
    assert "torch" not in sys.modules

    with pytest.raises(KronosDependencyError) as dep_exc:
        service.preload(settings)
    assert set(dep_exc.value.missing_packages) == set(KRONOS_REQUIRED_PACKAGES)
    assert KRONOS_INSTALL_HINT in str(dep_exc.value)

    with pytest.raises(KronosDependencyError):
        service.forecast(
            _sample_bars(),
            source="ashare",
            symbol="000001",
            timeframe="1d",
            settings=settings,
        )

    unload_res = service.unload()
    assert unload_res.ok is True
    assert unload_res.unloaded is False


def test_device_resolution_auto_precedence_and_manual_override_validation() -> None:
    # 1. auto: cuda -> mps -> cpu
    rt_cuda = _FakeTorchRuntime(cuda_available=True, mps_available=True)
    svc_cuda = KronosService(backend=PyTorchKronosBackend(runtime=rt_cuda))
    assert svc_cuda.get_status(KronosSettings(device="auto")).resolved_device == "cuda:0"

    rt_mps = _FakeTorchRuntime(cuda_available=False, mps_available=True)
    svc_mps = KronosService(backend=PyTorchKronosBackend(runtime=rt_mps))
    assert svc_mps.get_status(KronosSettings(device="auto")).resolved_device == "mps"

    rt_cpu = _FakeTorchRuntime(cuda_available=False, mps_available=False)
    svc_cpu = KronosService(backend=PyTorchKronosBackend(runtime=rt_cpu))
    assert svc_cpu.get_status(KronosSettings(device="auto")).resolved_device == "cpu"

    # 2. Manual override fails clearly when unavailable
    status_bad_cuda = svc_cpu.get_status(KronosSettings(device="cuda"))
    assert status_bad_cuda.device_error is not None
    with pytest.raises(KronosDeviceError):
        svc_cpu.preload(KronosSettings(device="cuda"))

    status_bad_mps = svc_cpu.get_status(KronosSettings(device="mps"))
    assert status_bad_mps.device_error is not None
    with pytest.raises(KronosDeviceError):
        svc_cpu.preload(KronosSettings(device="mps"))


def test_weight_loading_precedence_local_dir_mirror_env_and_default_hub(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Local offline directory (supports <dir>/<repo_name>, <dir>/NeoQuasar/<repo_name>, <dir>/NeoQuasar--<repo_name>)
    local_root = tmp_path / "offline_kronos"
    (local_root / "Kronos-small").mkdir(parents=True)
    (local_root / "Kronos-small" / "config.json").write_text("{}", encoding="utf-8")
    (local_root / "NeoQuasar--Kronos-Tokenizer-base").mkdir(parents=True)
    (local_root / "NeoQuasar--Kronos-Tokenizer-base" / "config.json").write_text("{}", encoding="utf-8")

    rt = _FakeTorchRuntime()
    svc = KronosService(backend=PyTorchKronosBackend(runtime=rt))
    monkeypatch.setenv("HF_ENDPOINT", "https://env-mirror.example.com")

    # Local dir takes precedence over hf_endpoint and HF_ENDPOINT with ZERO network downloads
    res_local = svc.preload(
        KronosSettings(
            model_size="small",
            hf_endpoint="https://hf-mirror.com",
            local_model_dir=str(local_root),
        )
    )
    assert res_local.ok is True
    assert res_local.weight_source.startswith("local:")
    assert rt.snapshot_downloads == []
    assert any(str(local_root / "Kronos-small") in p for _, p, _ in rt.local_loads)
    assert any(str(local_root / "NeoQuasar--Kronos-Tokenizer-base") in p for _, p, _ in rt.local_loads)

    # Missing config.json in local_model_dir raises clear KronosModelLoadError without hitting network
    empty_dir = tmp_path / "empty_offline"
    empty_dir.mkdir()
    with pytest.raises(KronosModelLoadError):
        svc.preload(KronosSettings(model_size="small", local_model_dir=str(empty_dir)))
    assert rt.snapshot_downloads == []

    # 2. Configured hf_endpoint takes precedence over HF_ENDPOINT env without mutating os.environ
    res_mirror = svc.preload(
        KronosSettings(model_size="small", hf_endpoint="https://hf-mirror.com")
    )
    assert res_mirror.weight_source == "mirror:https://hf-mirror.com"
    assert rt.snapshot_downloads == [
        ("NeoQuasar/Kronos-Tokenizer-base", "https://hf-mirror.com"),
        ("NeoQuasar/Kronos-small", "https://hf-mirror.com"),
    ]
    assert os.environ.get("HF_ENDPOINT") == "https://env-mirror.example.com"

    # 3. HF_ENDPOINT env used when settings.hf_endpoint is empty
    rt.snapshot_downloads.clear()
    res_env = svc.preload(KronosSettings(model_size="small", hf_endpoint=""))
    assert res_env.weight_source == "env:https://env-mirror.example.com"
    assert rt.snapshot_downloads == [
        ("NeoQuasar/Kronos-Tokenizer-base", "https://env-mirror.example.com"),
        ("NeoQuasar/Kronos-small", "https://env-mirror.example.com"),
    ]

    # 4. Default Hugging Face Hub when neither is set
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    rt.snapshot_downloads.clear()
    res_hub = svc.preload(KronosSettings(model_size="small", hf_endpoint=""))
    assert res_hub.weight_source == "huggingface:https://huggingface.co"
    assert rt.snapshot_downloads == [
        ("NeoQuasar/Kronos-Tokenizer-base", None),
        ("NeoQuasar/Kronos-small", None),
    ]


def test_singleton_model_cache_reuses_and_releases_on_switch_and_unload() -> None:
    rt = _FakeTorchRuntime(mps_available=True)
    backend = PyTorchKronosBackend(runtime=rt)
    svc = KronosService(backend=backend)

    # First preload loads small @ mps
    cfg_small_mps = KronosSettings(model_size="small", device="auto")
    r1 = svc.preload(cfg_small_mps)
    assert r1.already_loaded is False
    assert r1.resolved_device == "mps"
    assert len(rt.local_loads) == 2

    # Second identical preload hits singleton cache without reloading
    r2 = svc.preload(cfg_small_mps)
    assert r2.already_loaded is True
    assert len(rt.local_loads) == 2

    # Switching model size (small -> mini) releases previous mps cache before loading mini
    r3 = svc.preload(KronosSettings(model_size="mini", device="auto"))
    assert r3.already_loaded is False
    assert r3.model_size == "mini"
    assert rt.released_devices == ["mps"]
    assert len(rt.local_loads) == 4

    # Running forecast with mini @ mps reuses loaded singleton and denormalizes trajectories cleanly
    fc = svc.forecast(
        _sample_bars(15),
        source="tradingview",
        exchange="OANDA",
        symbol="XAUUSD",
        timeframe="1d",
        settings=KronosSettings(model_size="mini", device="auto", lookback=15, pred_len=3, sample_count=4),
    )
    assert len(rt.local_loads) == 4  # reused!
    assert len(rt.inference_calls) == 1
    assert rt.inference_calls[0]["max_context"] == 2048
    assert fc.device == "mps"
    assert len(fc.predicted_bars) == 3

    # Explicit unload releases memory and clears status
    unload_res = svc.unload()
    assert unload_res.ok is True
    assert unload_res.unloaded is True
    assert unload_res.previous_model_size == "mini"
    assert unload_res.previous_device == "mps"
    assert rt.released_devices == ["mps", "mps"]
    assert svc.get_status(cfg_small_mps).loaded is False


def test_embedded_kronos_model_retains_mit_attribution_and_eval_mode_guards() -> None:
    model_file = Path(__file__).resolve().parents[2] / "pa_agent" / "kronos" / "_model.py"
    source = model_file.read_text(encoding="utf-8")
    assert "Copyright (c) 2025 ShiYu" in source
    assert "shiyu-coder/Kronos" in source
    assert "MIT License" in source
    for required_symbol in (
        "class KronosTokenizer",
        "class Kronos(",
        "class BinarySphericalQuantizer",
        "class BSQuantizer",
        "class DependencyAwareLayer",
        "class DualHead",
        "post_quant_embed_pre",
        "n_heads: int = 4",
        ".eval()",
    ):
        assert required_symbol in source, f"Missing upstream parity element in _model.py: {required_symbol}"


def test_kronos_error_code_is_closed_literal_and_covers_all_error_subclasses() -> None:
    expected_codes = {
        "kronos_error",
        "kronos_dependencies_missing",
        "kronos_validation_error",
        "kronos_device_unavailable",
        "kronos_model_load_failed",
        "kronos_cancelled",
    }
    literal_codes = set(get_args(KronosErrorCode))
    assert literal_codes == expected_codes

    instances: tuple[KronosError, ...] = (
        KronosError("generic"),
        KronosDependencyError(("torch",)),
        KronosValidationError("bad input"),
        KronosDeviceError("no gpu"),
        KronosModelLoadError("load failed"),
        KronosCancelledError("cancelled"),
    )
    assert {exc.code for exc in instances} == expected_codes


def test_weight_source_canonicalization_matches_between_status_and_loaded_identity(
    tmp_path: Path,
) -> None:
    local_root = tmp_path / "offline_kronos"
    (local_root / "Kronos-small").mkdir(parents=True)
    (local_root / "Kronos-small" / "config.json").write_text("{}", encoding="utf-8")
    (local_root / "Kronos-Tokenizer-base").mkdir(parents=True)
    (local_root / "Kronos-Tokenizer-base" / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "nested").mkdir()

    # Relative parent segment should canonicalize identically in status and loaded backend identity
    non_canonical_dir = str(tmp_path / "nested" / ".." / "offline_kronos")
    cfg = KronosSettings(model_size="small", local_model_dir=non_canonical_dir)

    rt = _FakeTorchRuntime()
    svc = KronosService(backend=PyTorchKronosBackend(runtime=rt))

    pre_status = svc.get_status(cfg)
    preload_res = svc.preload(cfg)
    post_status = svc.get_status(cfg)

    expected_source = f"local:{local_root.resolve()}"
    assert pre_status.effective_weight_source == expected_source
    assert preload_res.weight_source == expected_source
    assert post_status.effective_weight_source == expected_source
    assert post_status.loaded_weight_source == expected_source


def test_probe_status_does_not_block_during_concurrent_download_or_inference() -> None:
    download_started = threading.Event()
    download_release = threading.Event()
    inference_started = threading.Event()
    inference_release = threading.Event()

    rt = _FakeTorchRuntime(
        mps_available=True,
        download_started=download_started,
        download_release=download_release,
        inference_started=inference_started,
        inference_release=inference_release,
    )
    svc = KronosService(backend=PyTorchKronosBackend(runtime=rt))
    cfg = KronosSettings(model_size="small", device="auto", lookback=15, pred_len=3, sample_count=2)

    def _probe_nonblocking(label: str):
        box: dict[str, Any] = {}

        def _run_probe() -> None:
            box["status"] = svc.get_status(cfg)

        probe_thread = threading.Thread(target=_run_probe, daemon=True)
        probe_thread.start()
        probe_thread.join(timeout=0.5)
        assert not probe_thread.is_alive(), f"get_status() blocked while {label} was in progress"
        return box["status"]

    # 1. Status probe responds immediately during active snapshot_download
    preload_errors: list[BaseException] = []

    def _run_preload() -> None:
        try:
            svc.preload(cfg)
        except BaseException as exc:  # pragma: no cover - surfaced below
            preload_errors.append(exc)

    preload_thread = threading.Thread(target=_run_preload, daemon=True)
    preload_thread.start()
    try:
        assert download_started.wait(timeout=2.0)
        status_during_dl = _probe_nonblocking("snapshot_download")
        assert status_during_dl.available is True
        assert status_during_dl.loaded is False
    finally:
        download_release.set()
        preload_thread.join(timeout=2.0)
    assert not preload_errors

    # 2. Status probe responds immediately during active autoregressive inference
    forecast_box: dict[str, Any] = {}
    forecast_errors: list[BaseException] = []

    def _run_forecast() -> None:
        try:
            forecast_box["result"] = svc.forecast(
                _sample_bars(15),
                source="ashare",
                symbol="000001",
                timeframe="1d",
                settings=cfg,
            )
        except BaseException as exc:  # pragma: no cover - surfaced below
            forecast_errors.append(exc)

    forecast_thread = threading.Thread(target=_run_forecast, daemon=True)
    forecast_thread.start()
    try:
        assert inference_started.wait(timeout=2.0)
        status_during_infer = _probe_nonblocking("predict_trajectories")
        assert status_during_infer.available is True
        assert status_during_infer.loaded is True
        assert status_during_infer.loaded_model_size == "small"
        assert status_during_infer.loaded_device == "mps"
    finally:
        inference_release.set()
        forecast_thread.join(timeout=2.0)
    assert not forecast_errors
    assert len(forecast_box["result"].predicted_bars) == 3
