"""Opt-in live Kronos inference smoke test (real weights + real PyTorch forward pass).

Excluded from default CI by ``pyproject.toml`` (``addopts = "-q -m 'not e2e and not live'"``).

Run locally once optional ``[kronos]`` dependencies are installed:
  pip install -e ".[web,kronos]"
  ./scripts/ci_test.sh -m live tests/integration/test_kronos_live.py -v -s

Optional environment overrides:
  KRONOS_LIVE_MODEL_SIZE   "mini" (default, fastest), "small", or "base"
  KRONOS_LIVE_DEVICE       "auto" (default), "cpu", "mps", or "cuda"
  KRONOS_LOCAL_MODEL_DIR   Offline local directory holding NeoQuasar weights
  HF_ENDPOINT              Hugging Face Hub mirror (e.g. https://hf-mirror.com)
"""
from __future__ import annotations

import math
import os
from collections.abc import Iterator
from typing import cast

import pytest

from pa_agent.config.settings import KronosDevice, KronosModelSize, KronosSettings
from pa_agent.data.base import KlineBar
from pa_agent.kronos import (
    KRONOS_MODEL_PRESETS,
    KronosService,
    PyTorchKronosBackend,
    format_kronos_prompt_summary,
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.integration,
    pytest.mark.timeout(300),
]

_VALID_DEVICES: frozenset[str] = frozenset({"auto", "cuda", "mps", "cpu"})


def _build_live_settings() -> KronosSettings:
    raw_size = os.environ.get("KRONOS_LIVE_MODEL_SIZE", "mini").strip().lower()
    if raw_size not in KRONOS_MODEL_PRESETS:
        raise ValueError(
            f"Unsupported KRONOS_LIVE_MODEL_SIZE={raw_size!r}; "
            f"expected one of {sorted(KRONOS_MODEL_PRESETS)}"
        )

    raw_device = os.environ.get("KRONOS_LIVE_DEVICE", "auto").strip().lower()
    if raw_device not in _VALID_DEVICES:
        raise ValueError(
            f"Unsupported KRONOS_LIVE_DEVICE={raw_device!r}; "
            f"expected one of {sorted(_VALID_DEVICES)}"
        )

    return KronosSettings(
        model_size=cast(KronosModelSize, raw_size),
        device=cast(KronosDevice, raw_device),
        lookback=64,
        pred_len=5,
        sample_count=3,
        temperature=1.0,
        top_p=0.9,
        local_model_dir=os.environ.get("KRONOS_LOCAL_MODEL_DIR", "").strip(),
    )


def _build_synthetic_daily_bars(count: int = 64) -> list[KlineBar]:
    """Build deterministic closed daily OHLCV bars (newest-first) for smoke inference."""
    base_ts_ms = 1_767_225_600_000.0  # 2026-01-01T00:00:00Z
    day_ms = 86_400_000.0
    bars_asc: list[KlineBar] = []
    prev_close = 100.0

    for idx in range(count):
        drift = 0.25 + 1.6 * math.sin(idx * 0.35)
        open_p = prev_close
        close_p = max(10.0, round(open_p + drift, 4))
        wick = 0.8 + 0.3 * abs(math.cos(idx * 0.5))
        high_p = round(max(open_p, close_p) + wick, 4)
        low_p = max(1.0, round(min(open_p, close_p) - wick, 4))
        volume = round(1200.0 + 250.0 * (1.0 + math.sin(idx * 0.4)), 2)
        amount = round(volume * ((open_p + close_p) / 2.0), 2)
        bars_asc.append(
            KlineBar(
                seq=count - idx,
                ts_open=base_ts_ms + idx * day_ms,
                open=open_p,
                high=high_p,
                low=low_p,
                close=close_p,
                volume=volume,
                amount=amount,
                closed=True,
            )
        )
        prev_close = close_p

    return list(reversed(bars_asc))


@pytest.fixture
def live_kronos_env() -> Iterator[tuple[KronosService, KronosSettings]]:
    """Construct a real PyTorchKronosBackend or skip cleanly when [kronos] extra is absent."""
    settings = _build_live_settings()
    service = KronosService(backend=PyTorchKronosBackend())
    status = service.get_status(settings)
    if not status.available:
        missing = ", ".join(status.missing_packages)
        pytest.skip(
            f"Optional [kronos] dependencies unavailable ({missing}); "
            f"install with: {status.install_hint}"
        )
    try:
        yield service, settings
    finally:
        service.unload()


def test_live_kronos_loads_real_weights_and_runs_multistep_forward_pass(
    live_kronos_env: tuple[KronosService, KronosSettings],
) -> None:
    """Real tokenizer/model weight load + multi-step autoregressive forecast + memory unload."""
    service, settings = live_kronos_env
    bars = _build_synthetic_daily_bars(count=64)

    preload = service.preload(settings)
    assert preload.ok is True
    assert preload.model_size == settings.model_size
    assert preload.resolved_device == "cpu" or preload.resolved_device == "mps" or (
        preload.resolved_device.startswith("cuda")
    )

    loaded_status = service.get_status(settings)
    assert loaded_status.loaded is True
    assert loaded_status.loaded_model_size == settings.model_size

    result = service.forecast(
        bars,
        source="tradingview",
        symbol="BTCUSDT",
        exchange="BINANCE",
        timeframe="1d",
        settings=settings,
        lookback=len(bars),
        pred_len=5,
        sample_count=3,
        force_refresh=True,
    )

    assert result.model_size == settings.model_size
    assert result.lookback_used == len(bars)
    assert result.pred_len == 5
    assert result.sample_count == 3
    assert len(result.predicted_bars) == 5
    assert len(result.quantiles) == 5

    prev_ts = result.k1_ts_open_ms
    for idx, (bar, q) in enumerate(zip(result.predicted_bars, result.quantiles, strict=True)):
        expected_step = idx + 1
        assert bar.step == expected_step
        assert q.step == expected_step
        assert bar.ts_open_ms > prev_ts
        assert bar.time == bar.ts_open_ms // 1000
        assert q.ts_open_ms == bar.ts_open_ms
        assert q.time == bar.time

        for val in (bar.open, bar.high, bar.low, bar.close, bar.volume, q.p10, q.p50, q.p90):
            assert math.isfinite(val), f"Non-finite value at step {expected_step}: {val}"
        assert bar.low > 0.0
        assert bar.low <= bar.open <= bar.high
        assert bar.low <= bar.close <= bar.high
        assert bar.volume >= 0.0
        assert 0.0 < q.p10 <= q.p50 <= q.p90
        prev_ts = bar.ts_open_ms

    summary = result.summary
    assert 0.0 <= summary.bullish_probability_pct <= 100.0
    assert summary.p10_return_pct <= summary.expected_return_pct <= summary.p90_return_pct
    assert summary.predicted_low_p10 <= summary.predicted_high_p90
    assert summary.dispersion_pct >= 0.0
    assert math.isclose(
        summary.next_bar_bullish_pct + summary.next_bar_bearish_pct + summary.next_bar_neutral_pct,
        100.0,
        abs_tol=1e-2,
    )
    assert summary.bias in {"bullish", "bearish", "neutral"}

    prompt_summary = format_kronos_prompt_summary(result)
    assert prompt_summary.strip()
    assert "Kronos" in prompt_summary
    assert settings.model_size in prompt_summary

    unload = service.unload()
    assert unload.ok is True
    assert unload.unloaded is True
    assert service.get_status(settings).loaded is False
