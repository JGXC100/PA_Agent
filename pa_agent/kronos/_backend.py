"""Lazy PyTorch + HuggingFace inference backend with device selection and singleton caching."""
from __future__ import annotations

import gc
import importlib.util
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from pa_agent.config.settings import KronosDevice, KronosModelSize, KronosSettings
from pa_agent.kronos._model import get_torch_kronos_bundle
from pa_agent.kronos._types import (
    KRONOS_MODEL_PRESETS,
    KRONOS_REQUIRED_PACKAGES,
    KronosBackendPredictRequest,
    KronosBackendPredictResponse,
    KronosBackendStatus,
    KronosCancelledError,
    KronosDependencyError,
    KronosDeviceError,
    KronosModelLoadError,
    KronosPreloadResult,
    KronosUnloadResult,
)
from pa_agent.util.threading import CancelToken

logger = logging.getLogger(__name__)

_NORM_EPS = 1e-5
_NORM_CLIP = 5.0


class _TorchRuntimeProtocol(Protocol):
    def missing_packages(self) -> tuple[str, ...]: ...

    def probe_devices(self) -> tuple[bool, bool]: ...

    def snapshot_download(self, repo_id: str, *, endpoint: str | None) -> str: ...

    def load_from_local_dir(
        self,
        *,
        tokenizer_dir: str,
        model_dir: str,
        device: str,
    ) -> tuple[Any, Any]: ...

    def release_device_cache(self, device: str) -> None: ...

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
    ) -> np.ndarray: ...


class _DefaultTorchRuntime:
    """Real lazy PyTorch / Hugging Face runtime (zero top-level ML imports)."""

    def missing_packages(self) -> tuple[str, ...]:
        return tuple(
            pkg for pkg in KRONOS_REQUIRED_PACKAGES if importlib.util.find_spec(pkg) is None
        )

    def probe_devices(self) -> tuple[bool, bool]:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        mps_backend = getattr(torch.backends, "mps", None)
        mps_ok = bool(mps_backend is not None and mps_backend.is_available())
        return cuda_ok, mps_ok

    def snapshot_download(self, repo_id: str, *, endpoint: str | None) -> str:
        from huggingface_hub import snapshot_download

        kwargs: dict[str, Any] = {}
        if endpoint:
            kwargs["endpoint"] = endpoint
        return str(snapshot_download(repo_id=repo_id, **kwargs))

    def load_from_local_dir(
        self,
        *,
        tokenizer_dir: str,
        model_dir: str,
        device: str,
    ) -> tuple[Any, Any]:
        bundle = get_torch_kronos_bundle()
        tokenizer = bundle.tokenizer_cls.from_pretrained(tokenizer_dir, local_files_only=True)
        model = bundle.model_cls.from_pretrained(model_dir, local_files_only=True)
        tokenizer = tokenizer.to(device)
        model = model.to(device)
        tokenizer.eval()
        model.eval()
        return tokenizer, model

    def release_device_cache(self, device: str) -> None:
        gc.collect()
        if importlib.util.find_spec("torch") is None:
            return
        import torch

        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif device == "mps":
            mps_mod = getattr(torch, "mps", None)
            if mps_mod is not None and hasattr(mps_mod, "empty_cache"):
                mps_mod.empty_cache()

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
        bundle = get_torch_kronos_bundle()
        result: np.ndarray = bundle.run_autoregressive_trajectories(
            tokenizer=tokenizer,
            model=model,
            x_norm=x_norm,
            x_stamp=x_stamp,
            y_stamp=y_stamp,
            max_context=max_context,
            pred_len=pred_len,
            temperature=temperature,
            top_p=top_p,
            sample_count=sample_count,
            device=device,
            clip=_NORM_CLIP,
            cancel_token=cancel_token,
        )
        return result


def _resolve_device(
    requested: KronosDevice,
    *,
    cuda_available: bool,
    mps_available: bool,
) -> str:
    if requested == "auto":
        if cuda_available:
            return "cuda:0"
        if mps_available:
            return "mps"
        return "cpu"
    if requested == "cuda":
        if not cuda_available:
            raise KronosDeviceError(
                "已指定计算设备为 CUDA, 但当前环境未检测到可用 NVIDIA CUDA GPU。请改选 auto / mps / cpu。"
            )
        return "cuda:0"
    if requested == "mps":
        if not mps_available:
            raise KronosDeviceError(
                "已指定计算设备为 MPS, 但当前环境不支持 Apple Silicon MPS。请改选 auto / cpu。"
            )
        return "mps"
    return "cpu"


def _resolve_local_repo_dir(base_dir: Path, repo_id: str) -> Path:
    parts = repo_id.split("/", 1)
    repo_name = parts[-1]
    org_name = parts[0] if len(parts) == 2 else ""

    candidates: list[Path] = [base_dir / repo_name]
    if org_name:
        candidates.append(base_dir / org_name / repo_name)
        candidates.append(base_dir / f"{org_name}--{repo_name}")
    candidates.append(base_dir)

    for candidate in candidates:
        if candidate.is_dir() and (candidate / "config.json").is_file():
            return candidate

    searched = ", ".join(str(p) for p in candidates[:3])
    raise KronosModelLoadError(
        f"离线目录中未找到 {repo_id} 的权重与 config.json (已检查: {searched})。"
    )


def _describe_weight_source(hf_endpoint: str, local_model_dir: str) -> tuple[str, str | None, Path | None]:
    """Return ``(weight_source_id, resolved_hf_endpoint_or_none, resolved_local_dir_or_none)``."""
    local_raw = (local_model_dir or "").strip()
    if local_raw:
        resolved_dir = Path(local_raw).expanduser().resolve()
        return f"local:{resolved_dir}", None, resolved_dir

    configured_ep = (hf_endpoint or "").strip().rstrip("/")
    if configured_ep:
        return f"mirror:{configured_ep}", configured_ep, None

    env_ep = (os.environ.get("HF_ENDPOINT") or "").strip().rstrip("/")
    if env_ep:
        return f"env:{env_ep}", env_ep, None

    return "huggingface:https://huggingface.co", None, None


class PyTorchKronosBackend:
    """Default lazy PyTorch implementation of ``KronosInferenceBackend``."""

    def __init__(self, *, runtime: _TorchRuntimeProtocol | None = None) -> None:
        self._runtime: _TorchRuntimeProtocol = runtime or _DefaultTorchRuntime()
        self._lock = threading.RLock()
        self._loaded_key: tuple[KronosModelSize, str, str] | None = None
        self._tokenizer: Any = None
        self._model: Any = None

    def probe_status(self, settings: KronosSettings) -> KronosBackendStatus:
        missing = self._runtime.missing_packages()
        with self._lock:
            loaded_key = self._loaded_key

        if missing:
            return KronosBackendStatus(
                available=False,
                missing_packages=missing,
                resolved_device="cpu",
                device_error=None,
                cuda_available=False,
                mps_available=False,
                loaded=loaded_key is not None,
                loaded_model_size=loaded_key[0] if loaded_key else None,
                loaded_device=loaded_key[1] if loaded_key else None,
                loaded_weight_source=loaded_key[2] if loaded_key else None,
            )

        cuda_ok, mps_ok = self._runtime.probe_devices()
        device_error: str | None = None
        try:
            resolved_device = _resolve_device(
                settings.device,
                cuda_available=cuda_ok,
                mps_available=mps_ok,
            )
        except KronosDeviceError as exc:
            resolved_device = "cpu"
            device_error = str(exc)

        return KronosBackendStatus(
            available=True,
            missing_packages=(),
            resolved_device=resolved_device,
            device_error=device_error,
            cuda_available=cuda_ok,
            mps_available=mps_ok,
            loaded=loaded_key is not None,
            loaded_model_size=loaded_key[0] if loaded_key else None,
            loaded_device=loaded_key[1] if loaded_key else None,
            loaded_weight_source=loaded_key[2] if loaded_key else None,
        )

    def _unload_unlocked(self) -> tuple[bool, KronosModelSize | None, str | None]:
        prev_key = self._loaded_key
        if prev_key is None:
            self._tokenizer = None
            self._model = None
            return False, None, None
        prev_size, prev_device, _prev_src = prev_key
        self._tokenizer = None
        self._model = None
        self._loaded_key = None
        self._runtime.release_device_cache(prev_device)
        return True, prev_size, prev_device

    def unload(self) -> KronosUnloadResult:
        with self._lock:
            was_loaded, prev_size, prev_device = self._unload_unlocked()
        if was_loaded:
            return KronosUnloadResult(
                ok=True,
                unloaded=True,
                previous_model_size=prev_size,
                previous_device=prev_device,
                message=f"已释放 Kronos-{prev_size} ({prev_device}) 模型内存。",
            )
        return KronosUnloadResult(
            ok=True,
            unloaded=False,
            previous_model_size=None,
            previous_device=None,
            message="当前未加载 Kronos 模型, 无需释放内存。",
        )

    def _ensure_loaded_unlocked(
        self,
        *,
        model_size: KronosModelSize,
        device_pref: KronosDevice,
        hf_endpoint: str,
        local_model_dir: str,
        cancel_token: CancelToken | None = None,
    ) -> tuple[Any, Any, str, str, bool, int]:
        missing = self._runtime.missing_packages()
        if missing:
            raise KronosDependencyError(missing)

        if cancel_token is not None and cancel_token.is_set():
            raise KronosCancelledError("Kronos 模型加载已取消。")

        cuda_ok, mps_ok = self._runtime.probe_devices()
        resolved_device = _resolve_device(
            device_pref,
            cuda_available=cuda_ok,
            mps_available=mps_ok,
        )
        weight_source, resolved_ep, resolved_local_dir = _describe_weight_source(
            hf_endpoint, local_model_dir
        )
        target_key = (model_size, resolved_device, weight_source)

        if (
            self._loaded_key == target_key
            and self._tokenizer is not None
            and self._model is not None
        ):
            return self._tokenizer, self._model, resolved_device, weight_source, True, 0

        preset = KRONOS_MODEL_PRESETS[model_size]
        t0 = time.perf_counter()

        # Resolve directories before unloading prior weights if local path is invalid
        if resolved_local_dir is not None:
            if not resolved_local_dir.is_dir():
                raise KronosModelLoadError(
                    f"本地离线模型目录不存在: {resolved_local_dir}"
                )
            tokenizer_dir = str(_resolve_local_repo_dir(resolved_local_dir, preset.tokenizer_repo))
            model_dir = str(_resolve_local_repo_dir(resolved_local_dir, preset.model_repo))
        else:
            if cancel_token is not None and cancel_token.is_set():
                raise KronosCancelledError("Kronos 模型下载已取消。")
            try:
                tokenizer_dir = self._runtime.snapshot_download(
                    preset.tokenizer_repo, endpoint=resolved_ep
                )
                if cancel_token is not None and cancel_token.is_set():
                    raise KronosCancelledError("Kronos 模型下载已取消。")
                model_dir = self._runtime.snapshot_download(
                    preset.model_repo, endpoint=resolved_ep
                )
            except KronosCancelledError:
                raise
            except Exception as exc:
                hint = (
                    "如在国内网络环境, 请在设置中切换 Hugging Face 镜像至 https://hf-mirror.com, "
                    "或指定本地离线模型目录。"
                )
                raise KronosModelLoadError(
                    f"下载 Kronos-{model_size} 权重失败: {exc}。{hint}"
                ) from exc

        if cancel_token is not None and cancel_token.is_set():
            raise KronosCancelledError("Kronos 模型加载已取消。")

        # Release previous singleton instance before allocating new weights
        if self._loaded_key is not None and self._loaded_key != target_key:
            self._unload_unlocked()

        try:
            tokenizer, model = self._runtime.load_from_local_dir(
                tokenizer_dir=tokenizer_dir,
                model_dir=model_dir,
                device=resolved_device,
            )
        except KronosCancelledError:
            raise
        except Exception as exc:
            raise KronosModelLoadError(
                f"加载 Kronos-{model_size} (设备 {resolved_device}) 失败: {exc}"
            ) from exc

        self._tokenizer = tokenizer
        self._model = model
        self._loaded_key = target_key
        elapsed_ms = max(0, round((time.perf_counter() - t0) * 1000))
        logger.info(
            "Loaded Kronos-%s on %s from %s in %dms",
            model_size,
            resolved_device,
            weight_source,
            elapsed_ms,
        )
        return tokenizer, model, resolved_device, weight_source, False, elapsed_ms

    def preload(
        self,
        settings: KronosSettings,
        *,
        model_size: KronosModelSize | None = None,
        cancel_token: CancelToken | None = None,
    ) -> KronosPreloadResult:
        target_size = model_size or settings.model_size
        with self._lock:
            _, _, resolved_device, weight_source, already, load_ms = self._ensure_loaded_unlocked(
                model_size=target_size,
                device_pref=settings.device,
                hf_endpoint=settings.hf_endpoint,
                local_model_dir=settings.local_model_dir,
                cancel_token=cancel_token,
            )
        msg = (
            f"Kronos-{target_size} 已就绪 (复用缓存 · 设备 {resolved_device})。"
            if already
            else f"Kronos-{target_size} 加载完成 (设备 {resolved_device}, 耗时 {load_ms}ms)。"
        )
        return KronosPreloadResult(
            ok=True,
            model_size=target_size,
            resolved_device=resolved_device,
            weight_source=weight_source,
            already_loaded=already,
            load_time_ms=load_ms,
            message=msg,
        )

    def predict_trajectories(
        self,
        request: KronosBackendPredictRequest,
        *,
        cancel_token: CancelToken | None = None,
    ) -> KronosBackendPredictResponse:
        preset = KRONOS_MODEL_PRESETS[request.model_size]
        x = np.asarray(request.ohlcv_history, dtype=np.float32)
        x_mean = np.mean(x, axis=0)
        x_std = np.std(x, axis=0)
        x_norm = np.clip((x - x_mean) / (x_std + _NORM_EPS), -_NORM_CLIP, _NORM_CLIP).astype(
            np.float32
        )

        with self._lock:
            tokenizer, model, resolved_device, weight_source, _, _ = self._ensure_loaded_unlocked(
                model_size=request.model_size,
                device_pref=request.device,
                hf_endpoint=request.hf_endpoint,
                local_model_dir=request.local_model_dir,
                cancel_token=cancel_token,
            )
            raw_norm = self._runtime.run_autoregressive_trajectories(
                tokenizer=tokenizer,
                model=model,
                x_norm=x_norm,
                x_stamp=request.x_timestamps,
                y_stamp=request.y_timestamps,
                max_context=preset.max_context,
                pred_len=request.pred_len,
                temperature=request.temperature,
                top_p=request.top_p,
                sample_count=request.sample_count,
                device=resolved_device,
                cancel_token=cancel_token,
            )

        trajectories = np.asarray(raw_norm, dtype=np.float64) * (x_std.astype(np.float64) + _NORM_EPS) + x_mean.astype(np.float64)
        return KronosBackendPredictResponse(
            trajectories=trajectories,
            resolved_device=resolved_device,
            weight_source=weight_source,
        )
