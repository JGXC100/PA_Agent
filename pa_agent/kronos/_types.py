"""Public types, model presets, errors, and backend protocol for Kronos forecasting."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel, Field

from pa_agent.config.settings import KronosDevice, KronosModelSize, KronosSettings
from pa_agent.util.threading import CancelToken

KronosBias = Literal["bullish", "bearish", "neutral"]
KronosAlignmentStatus = Literal["aligned", "divergent", "neutral"]
MarketCalendar = Literal["ashare", "crypto", "external"]
KronosErrorCode = Literal[
    "kronos_error",
    "kronos_dependencies_missing",
    "kronos_validation_error",
    "kronos_device_unavailable",
    "kronos_model_load_failed",
    "kronos_cancelled",
]

KRONOS_REQUIRED_PACKAGES: tuple[str, ...] = (
    "torch",
    "huggingface_hub",
    "einops",
    "safetensors",
)
KRONOS_INSTALL_HINT = 'pip install -e ".[kronos]"'
KRONOS_HF_MIRROR_PRESET = "https://hf-mirror.com"
MIN_KRONOS_HISTORY_BARS = 10
DEFAULT_KRONOS_CACHE_MAX_SIZE = 32
KRONOS_DISCLAIMER = "Kronos 统计预测仅供参考, 不构成投资建议"


class KronosError(Exception):
    """Base error for Kronos forecasting and lifecycle operations."""

    code: KronosErrorCode = "kronos_error"

    def __init__(self, message: str, *, code: KronosErrorCode | None = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code


class KronosDependencyError(KronosError):
    """Raised when optional Kronos ML dependencies are missing."""

    code: KronosErrorCode = "kronos_dependencies_missing"

    def __init__(
        self,
        missing_packages: tuple[str, ...],
        *,
        install_hint: str = KRONOS_INSTALL_HINT,
    ) -> None:
        self.missing_packages = tuple(missing_packages)
        self.install_hint = install_hint
        pkg_list = ", ".join(self.missing_packages)
        super().__init__(
            f"缺少 Kronos 可选依赖 ({pkg_list})。请先执行: {install_hint}",
            code=self.code,
        )


class KronosValidationError(KronosError):
    """Raised on invalid Kronos input data, timeframe, or configuration."""

    code: KronosErrorCode = "kronos_validation_error"


class KronosDeviceError(KronosError):
    """Raised when a manually requested compute device is unavailable."""

    code: KronosErrorCode = "kronos_device_unavailable"


class KronosModelLoadError(KronosError):
    """Raised when tokenizer or model weights fail to download or load."""

    code: KronosErrorCode = "kronos_model_load_failed"


class KronosCancelledError(KronosError):
    """Raised when cooperative cancellation stops Kronos preload or inference."""

    code: KronosErrorCode = "kronos_cancelled"


@dataclass(frozen=True)
class ResolvedWeightSource:
    """Canonical resolved weight-loading source shared by service status and backend load cache."""

    source_id: str
    hf_endpoint: str | None = None
    local_dir: Path | None = None


def resolve_weight_source(hf_endpoint: str, local_model_dir: str) -> ResolvedWeightSource:
    """Resolve canonical weight source precedence: local dir > hf_endpoint > HF_ENDPOINT > default Hub."""
    local_raw = (local_model_dir or "").strip()
    if local_raw:
        resolved_dir = Path(local_raw).expanduser().resolve()
        return ResolvedWeightSource(source_id=f"local:{resolved_dir}", local_dir=resolved_dir)

    configured_ep = (hf_endpoint or "").strip().rstrip("/")
    if configured_ep:
        return ResolvedWeightSource(source_id=f"mirror:{configured_ep}", hf_endpoint=configured_ep)

    env_ep = (os.environ.get("HF_ENDPOINT") or "").strip().rstrip("/")
    if env_ep:
        return ResolvedWeightSource(source_id=f"env:{env_ep}", hf_endpoint=env_ep)

    return ResolvedWeightSource(source_id="huggingface:https://huggingface.co")


@dataclass(frozen=True)
class KronosModelPreset:
    """Official NeoQuasar Kronos model + tokenizer repository binding."""

    size: KronosModelSize
    model_repo: str
    tokenizer_repo: str
    max_context: int
    label: str
    description: str


KRONOS_MODEL_PRESETS: dict[KronosModelSize, KronosModelPreset] = {
    "mini": KronosModelPreset(
        size="mini",
        model_repo="NeoQuasar/Kronos-mini",
        tokenizer_repo="NeoQuasar/Kronos-Tokenizer-2k",
        max_context=2048,
        label="Kronos-mini (轻量 · 2048 上下文)",
        description="推理最快、内存占用最低, 支持最长 2048 根历史 K 线上下文",
    ),
    "small": KronosModelPreset(
        size="small",
        model_repo="NeoQuasar/Kronos-small",
        tokenizer_repo="NeoQuasar/Kronos-Tokenizer-base",
        max_context=512,
        label="Kronos-small (默认 · 均衡)",
        description="默认推荐: 精度与速度均衡, 支持最长 512 根历史 K 线上下文",
    ),
    "base": KronosModelPreset(
        size="base",
        model_repo="NeoQuasar/Kronos-base",
        tokenizer_repo="NeoQuasar/Kronos-Tokenizer-base",
        max_context=512,
        label="Kronos-base (高精度 · 512 上下文)",
        description="参数规模最大、表征能力最强, 建议在 CUDA/MPS 环境使用",
    ),
}


class KronosPredictedBar(BaseModel):
    """One representative predicted future K-line candle for chart overlay."""

    step: int
    time: int
    ts_open_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float


class KronosQuantilePoint(BaseModel):
    """Per-step close-price confidence band (P10 / P50 / P90)."""

    step: int
    time: int
    ts_open_ms: int
    p10: float
    p50: float
    p90: float


class KronosSummaryMetrics(BaseModel):
    """Probabilistic summary aggregated across Monte Carlo trajectories."""

    bullish_probability_pct: float
    expected_return_pct: float
    mean_return_pct: float
    p10_return_pct: float
    p90_return_pct: float
    predicted_high_p90: float
    predicted_low_p10: float
    next_bar_bullish_pct: float
    next_bar_bearish_pct: float
    next_bar_neutral_pct: float
    dispersion_pct: float
    bias: KronosBias


class KronosForecastResult(BaseModel):
    """Canonical typed Kronos multi-step probabilistic forecast result."""

    source: str
    symbol: str
    exchange: str = ""
    timeframe: str
    model_size: KronosModelSize
    device: str
    lookback_requested: int
    lookback_used: int
    pred_len: int
    sample_count: int
    temperature: float
    top_p: float
    latency_ms: int
    generated_at_ms: int
    k1_ts_open_ms: int
    last_close: float
    predicted_bars: list[KronosPredictedBar]
    quantiles: list[KronosQuantilePoint]
    summary: KronosSummaryMetrics
    disclaimer: str = KRONOS_DISCLAIMER


class KronosAlignment(BaseModel):
    """Deterministic resonance/divergence verdict between PA direction and Kronos bias."""

    status: KronosAlignmentStatus
    label: str
    pa_direction: KronosBias
    kronos_bias: KronosBias
    detail: str


class KronosStatusSnapshot(BaseModel):
    """Live environment readiness, resolved compute device, and model-cache state."""

    available: bool
    missing_packages: list[str] = Field(default_factory=list)
    install_hint: str = KRONOS_INSTALL_HINT
    configured_device: KronosDevice = "auto"
    resolved_device: str = "cpu"
    device_error: str | None = None
    cuda_available: bool = False
    mps_available: bool = False
    loaded: bool = False
    loaded_model_size: KronosModelSize | None = None
    loaded_device: str | None = None
    loaded_weight_source: str | None = None
    model_size: KronosModelSize = "small"
    lookback: int = 400
    pred_len: int = 20
    sample_count: int = 10
    temperature: float = 1.0
    top_p: float = 0.9
    inject_into_analysis: bool = False
    hf_endpoint: str = ""
    local_model_dir: str = ""
    effective_weight_source: str = "huggingface:https://huggingface.co"


class KronosPreloadResult(BaseModel):
    """Result payload returned after model download/preload completes."""

    ok: bool
    model_size: KronosModelSize
    resolved_device: str
    weight_source: str
    already_loaded: bool
    load_time_ms: int
    message: str


class KronosUnloadResult(BaseModel):
    """Result payload returned after releasing cached model weights from memory."""

    ok: bool
    unloaded: bool
    previous_model_size: KronosModelSize | None = None
    previous_device: str | None = None
    message: str


@dataclass(frozen=True)
class KronosBackendStatus:
    """Low-level backend dependency, device, and loaded-cache probe."""

    available: bool
    missing_packages: tuple[str, ...]
    resolved_device: str
    device_error: str | None = None
    cuda_available: bool = False
    mps_available: bool = False
    loaded: bool = False
    loaded_model_size: KronosModelSize | None = None
    loaded_device: str | None = None
    loaded_weight_source: str | None = None


@dataclass(frozen=True)
class KronosBackendPredictRequest:
    """Prepared model input crossing the KronosInferenceBackend seam."""

    ohlcv_history: np.ndarray
    x_timestamps: np.ndarray
    y_timestamps: np.ndarray
    pred_len: int
    sample_count: int
    temperature: float
    top_p: float
    model_size: KronosModelSize
    device: KronosDevice
    hf_endpoint: str = ""
    local_model_dir: str = ""


@dataclass(frozen=True)
class KronosBackendPredictResponse:
    """Raw denormalized multi-path trajectories returned by KronosInferenceBackend."""

    trajectories: np.ndarray
    resolved_device: str
    weight_source: str = ""


class KronosInferenceBackend(Protocol):
    """Single pluggable seam isolating PyTorch/HuggingFace execution from domain logic."""

    def probe_status(self, settings: KronosSettings) -> KronosBackendStatus: ...

    def preload(
        self,
        settings: KronosSettings,
        *,
        model_size: KronosModelSize | None = None,
        cancel_token: CancelToken | None = None,
    ) -> KronosPreloadResult: ...

    def unload(self) -> KronosUnloadResult: ...

    def predict_trajectories(
        self,
        request: KronosBackendPredictRequest,
        *,
        cancel_token: CancelToken | None = None,
    ) -> KronosBackendPredictResponse: ...
