"""Shared public-seam test helpers for Kronos unit and Web integration test suites."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from pa_agent.config.settings import KronosModelSize, KronosSettings
from pa_agent.kronos import (
    KRONOS_REQUIRED_PACKAGES,
    KronosBackendPredictRequest,
    KronosBackendPredictResponse,
    KronosBackendStatus,
    KronosCancelledError,
    KronosDependencyError,
    KronosPreloadResult,
    KronosUnloadResult,
)
from pa_agent.util.threading import CancelToken

MINIMAL_PROMPT_FILES: tuple[str, ...] = (
    "提示词大纲_人设与思维方式.txt",
    "市场诊断框架.txt",
    "二元决策.txt",
    "二元决策_闸门.txt",
    "文件16-K线信号识别.txt",
    "逐棒分析检查单.txt",
    "文件17-止损和止盈与仓位管理.txt",
    "文件18-突破失败与突破测试.txt",
    "文件19-H1H2-L1L2计数.txt",
    "文件20-AlwaysIn与20GB.txt",
    "文件21-铁丝网与无交易环境.txt",
    "文件22-信号失败后的磁力位.txt",
    "上涨通道分析识别.txt",
    "上涨通道交易策略.txt",
    "下跌通道分析识别.txt",
    "下跌通道交易策略.txt",
    "极速上涨分析识别.txt",
    "极速上涨交易策略.txt",
    "极速下跌分析识别.txt",
    "极速下跌交易策略.txt",
    "震荡区间分析识别.txt",
    "震荡区间交易策略.txt",
    "文件13-窄通道与宽通道策略.txt",
    "文件14-楔形形态分析交易.txt",
    "文件15-二次入场机会.txt",
    "文件23-MeasuredMove与结构目标.txt",
    "文件24-最终旗形与趋势末端.txt",
    "文件25-主要趋势反转MTR.txt",
    "文件27-三角形与收敛形态.txt",
    "文件28-双重顶底与微型结构.txt",
)


def create_minimal_prompt_dir(root: Path) -> Path:
    """Create a minimal deterministic prompt directory covering Stage 1 and Stage 2 files."""
    prompt_dir = root / "prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    for fname in MINIMAL_PROMPT_FILES:
        (prompt_dir / fname).write_text(f"[PROMPT:{fname}]", encoding="utf-8")
    return prompt_dir


def parse_sse(body: str) -> list[tuple[int, str, dict[str, Any]]]:
    """Parse an SSE response body into ``(event_id, event_name, json_data)`` frames."""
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


class FakeKronosBackend:
    """Configurable in-memory ``KronosInferenceBackend`` double for public-seam tests."""

    def __init__(
        self,
        *,
        available: bool = True,
        resolved_device: str = "cpu",
        drift_sign: float = 1.0,
        preload_error: Exception | None = None,
        trajectories_fn: Callable[[KronosBackendPredictRequest, CancelToken | None], np.ndarray]
        | None = None,
        predict_hook: Callable[[KronosBackendPredictRequest, CancelToken | None], np.ndarray]
        | None = None,
    ) -> None:
        self.available = available
        self.resolved_device = resolved_device
        self.drift_sign = drift_sign
        self.preload_error = preload_error
        self.predict_hook = predict_hook or trajectories_fn
        self.loaded_model: KronosModelSize | None = None
        self.loaded_device: str | None = None
        self.loaded_weight_source: str | None = None
        self.last_preload_settings: KronosSettings | None = None
        self.preload_calls: list[KronosModelSize] = []
        self.predict_calls: list[KronosBackendPredictRequest] = []

    def probe_status(self, settings: KronosSettings) -> KronosBackendStatus:
        _ = settings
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
        if cancel_token is not None and cancel_token.is_set():
            raise KronosCancelledError("preload cancelled")
        if self.preload_error is not None:
            raise self.preload_error
        if not self.available:
            raise KronosDependencyError(KRONOS_REQUIRED_PACKAGES)
        target = model_size or settings.model_size
        self.preload_calls.append(target)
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
            load_time_ms=0 if already else 15,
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
                step_drift = self.drift_sign * (0.005 + 0.0005 * s)
                prev = last_close
                for t in range(request.pred_len):
                    o = prev
                    c = max(0.01, o * (1.0 + step_drift))
                    h = max(o, c) * 1.005
                    lo = min(o, c) * 0.995
                    trajectories[s, t] = [o, h, lo, c, 10_000.0, c * 10_000.0]
                    prev = c
        return KronosBackendPredictResponse(
            trajectories=trajectories,
            resolved_device=self.resolved_device,
            weight_source=self.loaded_weight_source or "huggingface:https://huggingface.co",
        )
