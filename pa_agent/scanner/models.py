"""Typed domain models, pricing presets, and configs for the PA market scanner."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from pa_agent.ai.provider import AIUsage

ScanMode = Literal["prefilter", "fast", "deep", "funnel"]
FastAction = Literal["deep_dive", "watch", "skip"]
PricingPreset = Literal[
    "deepseek_flash_offpeak",
    "deepseek_flash_std",
    "deepseek_pro_offpeak",
    "deepseek_pro_std",
]


@dataclass(frozen=True)
class PricingRate:
    """CNY cost per 1,000,000 tokens (hit / miss / output)."""

    hit_cny_per_1m: float
    miss_cny_per_1m: float
    out_cny_per_1m: float

    def cost_cny(self, usage: AIUsage | None) -> float:
        """Compute exact CNY spend for one ``AIUsage`` record."""
        if usage is None:
            return 0.0
        hit = max(0, int(usage.cached_prompt_tokens))
        miss = max(0, int(usage.cache_miss_tokens))
        out = max(0, int(usage.completion_tokens))
        return (
            hit * self.hit_cny_per_1m
            + miss * self.miss_cny_per_1m
            + out * self.out_cny_per_1m
        ) / 1_000_000.0


PRICING_PRESETS: dict[PricingPreset, PricingRate] = {
    "deepseek_flash_offpeak": PricingRate(0.02, 1.00, 4.00),
    "deepseek_flash_std": PricingRate(0.04, 2.00, 8.00),
    "deepseek_pro_offpeak": PricingRate(0.15, 4.50, 13.50),
    "deepseek_pro_std": PricingRate(0.30, 9.00, 27.00),
}


def resolve_pricing_rate(preset: PricingPreset = "deepseek_flash_offpeak") -> PricingRate:
    """Return the built-in ``PricingRate`` for *preset*."""
    return PRICING_PRESETS[preset]


@dataclass(frozen=True)
class PrefilterConfig:
    """Zero-token local prefilter configuration."""

    long_only: bool = True
    min_bars: int = 30
    exclude_st: bool = True
    min_avg_amount_5d: float = 0.0
    reject_extreme_chaos: bool = True
    allow_reversal_candidates: bool = True


@dataclass(frozen=True)
class PrefilterResult:
    """Deterministic zero-token screening output for one symbol."""

    symbol: str
    timeframe: str
    passed: bool
    score: int
    direction: str
    always_in: str
    zone: str
    swing_structure: str
    bar_count: int
    last_bar_ts_ms: int
    last_close: float
    avg_amount_5d: float
    reasons: tuple[str, ...] = ()
    reject_reason: str = ""
    name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FastScanConfig:
    """Single-stage fast AI scan configuration."""

    long_only: bool = True
    decision_stance: str = "balanced"
    max_bars: int = 60
    min_deep_score: int = 65
    thinking: bool | None = None
    reasoning_effort: str | None = None
    timeout_s: float = 120.0
    pricing_preset: PricingPreset = "deepseek_flash_offpeak"


@dataclass(frozen=True)
class FastScanResult:
    """Structured result from one single-stage fast AI scan."""

    symbol: str
    timeframe: str
    last_bar_ts_ms: int
    cycle_position: str
    direction: str
    action: FastAction
    score: int
    setup_type: str = "none"
    order_direction: str | None = None
    entry_hint: float | None = None
    stop_hint: float | None = None
    tp1_hint: float | None = None
    summary: str = ""
    key_signals: tuple[str, ...] = ()
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_cny: float = 0.0
    from_cache: bool = False
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FastScanResult:
        raw_action = str(data.get("action") or "skip")
        action: FastAction = (
            raw_action if raw_action in ("deep_dive", "watch", "skip") else "skip"  # type: ignore[assignment]
        )
        signals = data.get("key_signals") or ()
        return cls(
            symbol=str(data.get("symbol") or ""),
            timeframe=str(data.get("timeframe") or ""),
            last_bar_ts_ms=int(data.get("last_bar_ts_ms") or 0),
            cycle_position=str(data.get("cycle_position") or "unknown"),
            direction=str(data.get("direction") or "neutral"),
            action=action,
            score=max(0, min(100, int(data.get("score") or 0))),
            setup_type=str(data.get("setup_type") or "none"),
            order_direction=data.get("order_direction"),
            entry_hint=_opt_float(data.get("entry_hint")),
            stop_hint=_opt_float(data.get("stop_hint")),
            tp1_hint=_opt_float(data.get("tp1_hint")),
            summary=str(data.get("summary") or ""),
            key_signals=tuple(str(x) for x in signals if x),
            prompt_tokens=int(data.get("prompt_tokens") or 0),
            cached_prompt_tokens=int(data.get("cached_prompt_tokens") or 0),
            completion_tokens=int(data.get("completion_tokens") or 0),
            cost_cny=float(data.get("cost_cny") or 0.0),
            from_cache=bool(data.get("from_cache", False)),
            error=str(data.get("error") or ""),
        )


@dataclass(frozen=True)
class DeepScanResult:
    """Compact summary of a full two-stage deep analysis run."""

    symbol: str
    timeframe: str
    last_bar_ts_ms: int
    cycle_position: str
    direction: str
    order_type: str
    order_direction: str | None
    entry_price: float | None
    stop_loss_price: float | None
    take_profit_price: float | None
    take_profit_price_2: float | None
    estimated_win_rate: int | None
    trade_confidence: int | None
    reasoning: str
    record_id: str = ""
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_cny: float = 0.0
    from_cache: bool = False
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DeepScanResult:
        return cls(
            symbol=str(data.get("symbol") or ""),
            timeframe=str(data.get("timeframe") or ""),
            last_bar_ts_ms=int(data.get("last_bar_ts_ms") or 0),
            cycle_position=str(data.get("cycle_position") or "unknown"),
            direction=str(data.get("direction") or "neutral"),
            order_type=str(data.get("order_type") or "不下单"),
            order_direction=data.get("order_direction"),
            entry_price=_opt_float(data.get("entry_price")),
            stop_loss_price=_opt_float(data.get("stop_loss_price")),
            take_profit_price=_opt_float(data.get("take_profit_price")),
            take_profit_price_2=_opt_float(data.get("take_profit_price_2")),
            estimated_win_rate=_opt_int(data.get("estimated_win_rate")),
            trade_confidence=_opt_int(data.get("trade_confidence")),
            reasoning=str(data.get("reasoning") or ""),
            record_id=str(data.get("record_id") or ""),
            prompt_tokens=int(data.get("prompt_tokens") or 0),
            cached_prompt_tokens=int(data.get("cached_prompt_tokens") or 0),
            completion_tokens=int(data.get("completion_tokens") or 0),
            cost_cny=float(data.get("cost_cny") or 0.0),
            from_cache=bool(data.get("from_cache", False)),
            error=str(data.get("error") or ""),
        )


@dataclass(frozen=True)
class FunnelConfig:
    """End-to-end configuration for single-symbol or whole-market funnel scans."""

    mode: ScanMode = "funnel"
    timeframe: str = "1d"
    bars_limit: int = 100
    prefilter: PrefilterConfig = field(default_factory=PrefilterConfig)
    fast: FastScanConfig = field(default_factory=FastScanConfig)
    skip_prefilter: bool = False
    top_fast: int | None = None
    top_deep: int = 100
    min_deep_score: int = 65
    concurrency: int = 4
    max_budget_cny: float | None = None
    pricing_preset: PricingPreset = "deepseek_flash_offpeak"


@dataclass(frozen=True)
class FunnelItem:
    """Combined per-symbol outcome across prefilter, fast scan, and deep scan."""

    symbol: str
    timeframe: str
    name: str = ""
    prefilter: PrefilterResult | None = None
    fast: FastScanResult | None = None
    deep: DeepScanResult | None = None
    fetch_error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "name": self.name,
            "prefilter": self.prefilter.to_dict() if self.prefilter else None,
            "fast": self.fast.to_dict() if self.fast else None,
            "deep": self.deep.to_dict() if self.deep else None,
            "fetch_error": self.fetch_error,
        }


@dataclass(frozen=True)
class FunnelSummary:
    """Aggregate execution metrics and ranked results for a scanner run."""

    mode: ScanMode
    timeframe: str
    total_symbols: int
    fetched_count: int
    prefilter_passed: int
    fast_scanned: int
    fast_from_cache: int
    deep_analyzed: int
    deep_from_cache: int
    deep_actionable_orders: int
    budget_stopped: bool
    total_prompt_tokens: int
    total_cached_prompt_tokens: int
    total_completion_tokens: int
    total_cost_cny: float
    items: tuple[FunnelItem, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "timeframe": self.timeframe,
            "total_symbols": self.total_symbols,
            "fetched_count": self.fetched_count,
            "prefilter_passed": self.prefilter_passed,
            "fast_scanned": self.fast_scanned,
            "fast_from_cache": self.fast_from_cache,
            "deep_analyzed": self.deep_analyzed,
            "deep_from_cache": self.deep_from_cache,
            "deep_actionable_orders": self.deep_actionable_orders,
            "budget_stopped": self.budget_stopped,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_cached_prompt_tokens": self.total_cached_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_cost_cny": round(self.total_cost_cny, 6),
            "items": [item.to_dict() for item in self.items],
        }


def _opt_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out


def _opt_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return round(float(value))
    except (TypeError, ValueError):
        return None
