"""Strict look-ahead-free historical K-line slicer and invariance verifier.

Guarantees that at any evaluation index ``t``:
1. Only closed bars at indices ``<= t`` are visible.
2. Indicators (EMA20, ATR14) are freshly computed strictly on the truncated prefix
   ``bars_asc[:t+1]`` — never precomputed across the full future series.
3. ``snapshot_ts_local_ms`` is pinned to the historical bar's timestamp rather than
   wall-clock time.
4. ``verify_no_lookahead_leakage`` proves invariance by mutating all bars strictly
   after ``t`` (10x prices, 100x volume) and asserting identical downstream outputs.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

from pa_agent.data.base import IndicatorBundle, KlineBar, KlineFrame, normalize_kline_bar
from pa_agent.data.snapshot import INDICATOR_WARMUP_BARS, compute_indicators

T = TypeVar("T")


@dataclass(frozen=True)
class HistoricalSeries:
    """Chronologically ascending (oldest-first) closed OHLCV bar series."""

    symbol: str
    timeframe: str
    bars_asc: tuple[KlineBar, ...]

    @classmethod
    def from_bars(
        cls,
        symbol: str,
        timeframe: str,
        bars: Sequence[KlineBar],
        *,
        drop_unclosed: bool = True,
    ) -> HistoricalSeries:
        """Build a validated, deduplicated, strictly ascending closed series."""
        cleaned: list[KlineBar] = []
        for bar in bars:
            if drop_unclosed and not bar.closed:
                continue
            norm = normalize_kline_bar(bar)
            cleaned.append(
                KlineBar(
                    seq=0,
                    ts_open=norm.ts_open,
                    open=norm.open,
                    high=norm.high,
                    low=norm.low,
                    close=norm.close,
                    volume=norm.volume,
                    amount=norm.amount,
                    pct_chg=norm.pct_chg,
                    closed=True,
                )
            )
        cleaned.sort(key=lambda b: b.ts_open)
        deduped: list[KlineBar] = []
        last_ts: float | None = None
        for b in cleaned:
            if last_ts is not None and b.ts_open == last_ts:
                deduped[-1] = b
            else:
                deduped.append(b)
                last_ts = b.ts_open
        return cls(symbol=symbol, timeframe=timeframe, bars_asc=tuple(deduped))

    def __len__(self) -> int:
        return len(self.bars_asc)


def slice_as_of(
    series: HistoricalSeries,
    as_of_index: int,
    *,
    window_bars: int = 100,
    warmup_bars: int = INDICATOR_WARMUP_BARS,
) -> KlineFrame:
    """Return a look-ahead-free ``KlineFrame`` ending strictly at *as_of_index*.

    Raises ``IndexError`` or ``ValueError`` if *as_of_index* is out of bounds or
    there are fewer than *window_bars* bars available up to *as_of_index*.
    """
    n_total = len(series.bars_asc)
    if as_of_index < 0 or as_of_index >= n_total:
        raise IndexError(f"as_of_index={as_of_index} out of bounds for length {n_total}")
    if window_bars < 1:
        raise ValueError("window_bars must be >= 1")
    avail = as_of_index + 1
    if avail < window_bars:
        raise ValueError(
            f"insufficient history at as_of_index={as_of_index}: have {avail}, need {window_bars}"
        )

    # Strictly truncate to [start : as_of_index + 1] — future bars are NEVER read.
    prefix_len = min(avail, window_bars + max(0, warmup_bars))
    start_idx = as_of_index + 1 - prefix_len
    prefix_asc = series.bars_asc[start_idx : as_of_index + 1]

    # Convert to newest-first with rebased seq=1..prefix_len
    newest_first_all: list[KlineBar] = []
    for offset, bar in enumerate(reversed(prefix_asc), start=1):
        newest_first_all.append(
            KlineBar(
                seq=offset,
                ts_open=bar.ts_open,
                open=bar.open,
                high=bar.high,
                low=bar.low,
                close=bar.close,
                volume=bar.volume,
                amount=bar.amount,
                pct_chg=bar.pct_chg,
                closed=True,
            )
        )

    indicators_all = compute_indicators(newest_first_all)
    window_slice = tuple(newest_first_all[:window_bars])
    indicators = IndicatorBundle(
        ema20=indicators_all.ema20[:window_bars],
        atr14=indicators_all.atr14[:window_bars],
    )
    as_of_ts_ms = int(window_slice[0].ts_open)
    return KlineFrame(
        symbol=series.symbol,
        timeframe=series.timeframe,
        bars=window_slice,
        indicators=indicators,
        snapshot_ts_local_ms=as_of_ts_ms,
    )


def mutate_future_bars(
    series: HistoricalSeries,
    as_of_index: int,
    *,
    price_multiplier: float = 10.0,
    volume_multiplier: float = 100.0,
) -> HistoricalSeries:
    """Return a copy of *series* where every bar strictly AFTER *as_of_index* is mutated.

    Used by look-ahead audits to verify that downstream slicing, indicators,
    features, and prompts cannot observe future bars.
    """
    mutated: list[KlineBar] = []
    for idx, bar in enumerate(series.bars_asc):
        if idx <= as_of_index:
            mutated.append(bar)
        else:
            mutated.append(
                KlineBar(
                    seq=bar.seq,
                    ts_open=bar.ts_open,
                    open=bar.open * price_multiplier,
                    high=bar.high * price_multiplier,
                    low=bar.low * price_multiplier,
                    close=bar.close * price_multiplier,
                    volume=bar.volume * volume_multiplier,
                    amount=bar.amount * volume_multiplier,
                    pct_chg=(bar.pct_chg * 3.0 if bar.pct_chg is not None else None),
                    closed=bar.closed,
                )
            )
    return HistoricalSeries(
        symbol=series.symbol,
        timeframe=series.timeframe,
        bars_asc=tuple(mutated),
    )


def verify_no_lookahead_leakage(
    series: HistoricalSeries,
    as_of_index: int,
    inspect_fn: Callable[[KlineFrame], T],
    *,
    window_bars: int = 100,
    warmup_bars: int = INDICATOR_WARMUP_BARS,
) -> bool:
    """Return True iff *inspect_fn(slice_as_of(...))* is invariant to mutating all future bars."""
    frame_orig = slice_as_of(
        series, as_of_index, window_bars=window_bars, warmup_bars=warmup_bars
    )
    mutated = mutate_future_bars(series, as_of_index)
    frame_mut = slice_as_of(
        mutated, as_of_index, window_bars=window_bars, warmup_bars=warmup_bars
    )
    return inspect_fn(frame_orig) == inspect_fn(frame_mut)
