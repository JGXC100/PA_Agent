"""Zero-token deterministic Price Action prefilter for single or whole-market scans."""
from __future__ import annotations

import math
import re

from pa_agent.ai.decision_nodes import (
    check_preflight_data,
    judge_always_in,
    judge_direction,
    judge_market_chaos,
)
from pa_agent.ai.market_features import compute_simple_market_features
from pa_agent.data.base import KlineFrame
from pa_agent.scanner.models import PrefilterConfig, PrefilterResult

_ST_NAME_RE = re.compile(r"(?:^|\s)(?:\*?ST|S\*?ST|退市)", re.IGNORECASE)


def is_st_or_delisting(name: str) -> bool:
    """Return True if an A-share display name marks ST / *ST / delisting."""
    if not name:
        return False
    return bool(_ST_NAME_RE.search(name.strip()))


def _avg_recent_amount(frame: KlineFrame, window: int = 5) -> float:
    recent = frame.bars[:window]
    if not recent:
        return 0.0
    amounts = [float(getattr(b, "amount", 0.0) or 0.0) for b in recent]
    if all(a <= 0.0 for a in amounts):
        return 0.0
    return sum(amounts) / len(amounts)


def _extract_always_in_side(branch: str | None) -> str:
    b = (branch or "").strip().lower()
    if b in ("ail", "long", "bull", "bullish"):
        return "long"
    if b in ("ais", "short", "bear", "bearish"):
        return "short"
    return "neutral"


def evaluate_prefilter(
    frame: KlineFrame,
    config: PrefilterConfig | None = None,
    *,
    name: str = "",
) -> PrefilterResult:
    """Deterministically screen *frame* at 0 token cost and assign a priority score.

    Reuses the repo's existing ``check_preflight_data``, ``judge_direction``,
    ``judge_always_in``, ``judge_market_chaos``, and ``compute_simple_market_features``.
    """
    cfg = config or PrefilterConfig()
    bars = frame.bars
    bar_count = len(bars)
    last_ts = int(bars[0].ts_open) if bars else 0
    last_close = float(bars[0].close) if bars else 0.0
    avg_amt = _avg_recent_amount(frame, window=5)

    def _reject(
        reason: str,
        *,
        direction: str = "neutral",
        always_in: str = "neutral",
        zone: str = "unknown",
        swing_structure: str = "unknown",
    ) -> PrefilterResult:
        return PrefilterResult(
            symbol=frame.symbol,
            timeframe=frame.timeframe,
            passed=False,
            score=0,
            direction=direction,
            always_in=always_in,
            zone=zone,
            swing_structure=swing_structure,
            bar_count=bar_count,
            last_bar_ts_ms=last_ts,
            last_close=last_close,
            avg_amount_5d=avg_amt,
            reasons=(),
            reject_reason=reason,
            name=name,
        )

    if cfg.exclude_st and is_st_or_delisting(name):
        return _reject("st_or_delisting")

    if bar_count < cfg.min_bars:
        return _reject(f"insufficient_bars({bar_count}<{cfg.min_bars})")

    pf = check_preflight_data(frame)
    if not pf.ok:
        return _reject(f"preflight_failed:{pf.failed_check or pf.reason}")

    if cfg.min_avg_amount_5d > 0.0 and avg_amt > 0.0 and avg_amt < cfg.min_avg_amount_5d:
        return _reject(f"low_liquidity({avg_amt:.0f}<{cfg.min_avg_amount_5d:.0f})")

    direction, _dir_node = judge_direction(frame)
    ais_node = judge_always_in(frame)
    always_in = _extract_always_in_side(ais_node.branch)
    chaos_node = judge_market_chaos(frame)
    feats = compute_simple_market_features(frame)

    if cfg.reject_extreme_chaos and chaos_node.answer == "是":
        return _reject(
            "extreme_chaos",
            direction=direction,
            always_in=always_in,
            zone=feats.zone,
            swing_structure=feats.swing_structure,
        )

    # Long-only filter for A-share spot accounts: drop clear bearish/AIS-short
    # trends unless there is an explicit lower-third reversal/double-bottom cue.
    if cfg.long_only and direction == "bearish" and always_in == "short":
        has_reversal_cue = (
            cfg.allow_reversal_candidates
            and feats.zone == "lower_third"
            and (
                feats.breakout_quality == "failed"
                or feats.hl_count.bull_count >= 2
            )
        )
        if not has_reversal_cue:
            return _reject(
                "long_only_bearish_ais",
                direction=direction,
                always_in=always_in,
                zone=feats.zone,
                swing_structure=feats.swing_structure,
            )

    # Deterministic priority scoring (0-100) for ranking candidates into Stage 1.
    score = 50
    reasons: list[str] = []

    if cfg.long_only:
        if direction == "bullish":
            score += 20
            reasons.append("direction_bullish")
        elif direction == "bearish":
            score -= 15
            reasons.append("direction_bearish_reversal_watch")

        if always_in == "long":
            score += 15
            reasons.append("always_in_long")
        elif always_in == "short":
            score -= 10

        if feats.hl_count.bull_candidate in ("h2", "h3"):
            score += 15
            reasons.append(f"bull_pullback_{feats.hl_count.bull_candidate}")
        elif feats.hl_count.bull_candidate == "h1":
            score += 8
            reasons.append("bull_pullback_h1")

        if feats.zone == "lower_third":
            score += 12
            reasons.append("lower_third_support_zone")
        elif feats.zone == "upper_third" and direction != "bullish":
            score -= 10
            reasons.append("upper_third_chase_risk")
    else:
        if direction in ("bullish", "bearish"):
            score += 18
            reasons.append(f"direction_{direction}")
        if always_in in ("long", "short"):
            score += 12
            reasons.append(f"always_in_{always_in}")
        if feats.hl_count.bull_candidate in ("h2", "h3") or feats.hl_count.bear_candidate in (
            "l2",
            "l3",
        ):
            score += 15
            reasons.append("second_entry_pullback")
        if feats.zone in ("lower_third", "upper_third"):
            score += 10
            reasons.append(f"boundary_{feats.zone}")

    # EMA20 pullback proximity bonus (close within 0.8 ATR of EMA20)
    ema1 = frame.indicators.ema20[0] if frame.indicators.ema20 else math.nan
    atr1 = frame.indicators.atr14[0] if frame.indicators.atr14 else math.nan
    if math.isfinite(ema1) and math.isfinite(atr1) and atr1 > 0:
        dist_ema_atr = abs(last_close - ema1) / atr1
        if dist_ema_atr <= 0.8:
            score += 8
            reasons.append("near_ema20")

    if feats.breakout_quality in ("surviving", "testing", "failed"):
        score += 8
        reasons.append(f"breakout_{feats.breakout_quality}")

    if feats.barbwire_candidate:
        score -= 18
        reasons.append("barbwire_penalty")

    if feats.scale_conflict:
        score -= 8
        reasons.append("scale_conflict_penalty")

    final_score = max(0, min(100, score))
    return PrefilterResult(
        symbol=frame.symbol,
        timeframe=frame.timeframe,
        passed=True,
        score=final_score,
        direction=direction,
        always_in=always_in,
        zone=feats.zone,
        swing_structure=feats.swing_structure,
        bar_count=bar_count,
        last_bar_ts_ms=last_ts,
        last_close=last_close,
        avg_amount_5d=avg_amt,
        reasons=tuple(reasons),
        reject_reason="",
        name=name,
    )
